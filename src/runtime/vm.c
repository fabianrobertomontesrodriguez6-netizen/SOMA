#define _POSIX_C_SOURCE 200809L /* strtok_r con -std=c11 estricto */

#include "vm.h"

#include "neuron.h"
#include "synapse.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * SQLite sin paquete -dev en esta máquina: se declaran solo las funciones
 * usadas y se enlaza el soname runtime (`-l:libsqlite3.so.0` en el
 * Makefile). Con libsqlite3-dev bastaría `#include <sqlite3.h>` y `-lsqlite3`.
 */
typedef struct sqlite3 sqlite3;
typedef struct sqlite3_stmt sqlite3_stmt;
int sqlite3_open(const char *filename, sqlite3 **db);
int sqlite3_close(sqlite3 *db);
int sqlite3_exec(sqlite3 *db, const char *sql,
                 int (*callback)(void *, int, char **, char **),
                 void *arg, char **errmsg);
int sqlite3_prepare_v2(sqlite3 *db, const char *sql, int nbyte,
                       sqlite3_stmt **stmt, const char **tail);
int sqlite3_bind_text(sqlite3_stmt *stmt, int idx, const char *text, int n,
                      void *destructor);
int sqlite3_bind_double(sqlite3_stmt *stmt, int idx, double value);
int sqlite3_step(sqlite3_stmt *stmt);
int sqlite3_finalize(sqlite3_stmt *stmt);
double sqlite3_column_double(sqlite3_stmt *stmt, int col);
#define VM_SQLITE_OK 0
#define VM_SQLITE_ROW 100
#define VM_SQLITE_DONE 101
#define VM_SQLITE_TRANSIENT ((void *)-1)

#define VM_MAX_NEURONS 1024
#define VM_MAX_SYNAPSES 4096
#define VM_STACK_MAX 256
#define VM_DT_MS 0.1

struct Vm {
    double stack[VM_STACK_MAX];
    int sp;
    LIF neurons[VM_MAX_NEURONS];
    long spike_counts[VM_MAX_NEURONS];
    int n_neurons;
    ChemicalSynapse synapses[VM_MAX_SYNAPSES];
    int syn_pre[VM_MAX_SYNAPSES];
    int syn_post[VM_MAX_SYNAPSES];
    double syn_decay_g[VM_MAX_SYNAPSES];
    double syn_decay_rise[VM_MAX_SYNAPSES];
    double syn_peak[VM_MAX_SYNAPSES];
    int n_synapses;
    double i_syn[VM_MAX_NEURONS];
    unsigned char spiked[VM_MAX_NEURONS];
    double last_pre[VM_MAX_NEURONS];
    double last_post[VM_MAX_NEURONS];
    double time_ms;
    sqlite3 *db;
    char error[128];
};

static int vm_fail(Vm *vm, const char *message)
{
    snprintf(vm->error, sizeof(vm->error), "%s", message);
    return -1;
}

Vm *vm_create(const char *db_path)
{
    Vm *vm = (Vm *)calloc(1, sizeof(Vm));
    if (vm == NULL) {
        return NULL;
    }
    const char *path = (db_path != NULL) ? db_path : ":memory:";
    if (sqlite3_open(path, &vm->db) != VM_SQLITE_OK) {
        free(vm);
        return NULL;
    }
    char *err = NULL;
    int rc = sqlite3_exec(vm->db,
        "CREATE TABLE IF NOT EXISTS engrams ("
        " id INTEGER PRIMARY KEY,"
        " text TEXT NOT NULL,"
        " score REAL NOT NULL);",
        NULL, NULL, &err);
    if (rc != VM_SQLITE_OK) {
        sqlite3_close(vm->db);
        free(vm);
        return NULL;
    }
    return vm;
}

void vm_destroy(Vm *vm)
{
    if (vm == NULL) {
        return;
    }
    if (vm->db != NULL) {
        sqlite3_close(vm->db);
    }
    free(vm);
}

const char *vm_error(const Vm *vm)
{
    return (vm != NULL) ? vm->error : "vm nula";
}

static int vm_push(Vm *vm, double value)
{
    if (vm->sp >= VM_STACK_MAX) {
        return vm_fail(vm, "pila llena");
    }
    vm->stack[vm->sp++] = value;
    return 0;
}

static int vm_pop(Vm *vm, double *out)
{
    if (vm->sp <= 0) {
        return vm_fail(vm, "stack underflow");
    }
    *out = vm->stack[--vm->sp];
    return 0;
}

int vm_stack_top(const Vm *vm, double *out)
{
    if (vm == NULL || out == NULL || vm->sp <= 0) {
        return -1;
    }
    *out = vm->stack[vm->sp - 1];
    return 0;
}

static int vm_mem_store(Vm *vm, const char *text, double score)
{
    sqlite3_stmt *stmt = NULL;
    int rc = sqlite3_prepare_v2(vm->db,
        "INSERT INTO engrams(text, score) VALUES(?1, ?2);",
        -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) {
        return vm_fail(vm, "sqlite: prepare INSERT");
    }
    sqlite3_bind_text(stmt, 1, text, -1, VM_SQLITE_TRANSIENT);
    sqlite3_bind_double(stmt, 2, score);
    rc = sqlite3_step(stmt);
    sqlite3_finalize(stmt);
    if (rc != VM_SQLITE_DONE) {
        return vm_fail(vm, "sqlite: INSERT");
    }
    return 0;
}

static int vm_mem_recall(Vm *vm, const char *query, double *out)
{
    char pattern[512];
    snprintf(pattern, sizeof(pattern), "%%%s%%", query);
    sqlite3_stmt *stmt = NULL;
    int rc = sqlite3_prepare_v2(vm->db,
        "SELECT score FROM engrams WHERE text LIKE ?1 "
        "ORDER BY id DESC LIMIT 1;",
        -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) {
        return vm_fail(vm, "sqlite: prepare SELECT");
    }
    sqlite3_bind_text(stmt, 1, pattern, -1, VM_SQLITE_TRANSIENT);
    rc = sqlite3_step(stmt);
    if (rc == VM_SQLITE_ROW) {
        *out = sqlite3_column_double(stmt, 0);
    } else {
        *out = -1.0; /* sin coincidencias */
    }
    sqlite3_finalize(stmt);
    return 0;
}

/* Avanza la red de la VM `steps` ticks: decaimiento, entrega con retardo,
 * corrientes sinapticas, integracion, spikes, STDP pairwise y programacion
 * de las salientes (mismo orden que el par chemical de sim.c). */
static int vm_do_tick(Vm *vm, long steps)
{
    /* Decaimiento y pico por sinapsis: precomputados al crearla. */

    for (long s = 0; s < steps; ++s) {
        vm->time_ms += VM_DT_MS;
        double t = vm->time_ms;
        memset(vm->i_syn, 0,
               (size_t)vm->n_neurons * sizeof(double));
        for (int e = 0; e < vm->n_synapses; ++e) {
            ChemicalSynapse *syn = &vm->synapses[e];
            syn->g *= vm->syn_decay_g[e];
            syn->g_rise *= vm->syn_decay_rise[e];
            chemical_deliver(syn, t);
            vm->i_syn[vm->syn_post[e]] += chemical_current_pa_peak(
                syn, vm->neurons[vm->syn_post[e]].v, vm->syn_peak[e]);
        }
        for (int i = 0; i < vm->n_neurons; ++i) {
            lif_integrate_i(&vm->neurons[i], VM_DT_MS,
                            vm->neurons[i].i_ext + vm->i_syn[i]);
            if (lif_check_spike(&vm->neurons[i], t)) {
                vm->spiked[i] = 1;
                vm->spike_counts[i]++;
            }
        }
        for (int e = 0; e < vm->n_synapses; ++e) {
            int pre = vm->syn_pre[e];
            int post = vm->syn_post[e];
            if (vm->spiked[post] && vm->last_pre[pre] >= 0.0) {
                chemical_stdp(&vm->synapses[e], vm->last_pre[pre], t);
            }
            if (vm->spiked[pre]) {
                if (vm->last_post[post] >= 0.0) {
                    chemical_stdp(&vm->synapses[e], t, vm->last_post[post]);
                }
                chemical_schedule(&vm->synapses[e], t);
            }
        }
        for (int i = 0; i < vm->n_neurons; ++i) {
            if (vm->spiked[i]) {
                vm->last_pre[i] = t;
                vm->last_post[i] = t;
                vm->spiked[i] = 0;
            }
        }
    }
    return 0;
}

int vm_run(Vm *vm, const VmInstr *code, size_t len)
{
    if (vm == NULL || code == NULL) {
        return -1;
    }
    vm->error[0] = '\0';

    size_t pc = 0;
    while (pc < len) {
        const VmInstr *in = &code[pc];
        double a;
        double b;
        switch (in->op) {
        case VM_HALT:
            return 0;
        case VM_PUSH_CONST:
            if (vm_push(vm, in->num) != 0) return -1;
            break;
        case VM_POP:
            if (vm_pop(vm, &a) != 0) return -1;
            break;
        case VM_ADD:
        case VM_SUB:
        case VM_MUL:
        case VM_DIV:
            if (vm_pop(vm, &b) != 0 || vm_pop(vm, &a) != 0) return -1;
            if (in->op == VM_ADD) a = a + b;
            if (in->op == VM_SUB) a = a - b;
            if (in->op == VM_MUL) a = a * b;
            if (in->op == VM_DIV) {
                if (b == 0.0) return vm_fail(vm, "division por cero");
                a = a / b;
            }
            if (vm_push(vm, a) != 0) return -1;
            break;
        case VM_NEW_NEURON: {
            double i_ext;
            if (vm_pop(vm, &i_ext) != 0) return -1;
            if (vm->n_neurons >= VM_MAX_NEURONS) {
                return vm_fail(vm, "demasiadas neuronas");
            }
            LIF *n = &vm->neurons[vm->n_neurons];
            lif_init(n, 20.0, -70.0, -55.0, -75.0, 100.0);
            n->i_ext = i_ext;
            vm->spike_counts[vm->n_neurons] = 0;
            vm->last_pre[vm->n_neurons] = -1.0;
            vm->last_post[vm->n_neurons] = -1.0;
            if (vm_push(vm, (double)vm->n_neurons) != 0) return -1;
            vm->n_neurons++;
            break;
        }
        case VM_EXCITE: {
            double amount;
            double idx_d;
            if (vm_pop(vm, &amount) != 0 || vm_pop(vm, &idx_d) != 0) return -1;
            int idx = (int)idx_d;
            if (idx < 0 || idx >= vm->n_neurons) {
                return vm_fail(vm, "indice de neurona fuera de rango");
            }
            vm->neurons[idx].i_ext += amount;
            break;
        }
        case VM_TICK: {
            double steps_d;
            if (vm_pop(vm, &steps_d) != 0) return -1;
            long steps = (long)steps_d;
            if (steps < 0) return vm_fail(vm, "TICK con pasos negativos");
            if (vm_do_tick(vm, steps) != 0) return -1;
            break;
        }
        case VM_SPIKES: {
            double idx_d;
            if (vm_pop(vm, &idx_d) != 0) return -1;
            int idx = (int)idx_d;
            if (idx < 0 || idx >= vm->n_neurons) {
                return vm_fail(vm, "indice de neurona fuera de rango");
            }
            if (vm_push(vm, (double)vm->spike_counts[idx]) != 0) return -1;
            break;
        }
        case VM_MEM_STORE:
            if (in->text == NULL) return vm_fail(vm, "MEM_STORE sin texto");
            if (vm_pop(vm, &a) != 0) return -1;
            if (vm_mem_store(vm, in->text, a) != 0) return -1;
            break;
        case VM_MEM_RECALL:
            if (in->text == NULL) return vm_fail(vm, "MEM_RECALL sin texto");
            if (vm_mem_recall(vm, in->text, &a) != 0) return -1;
            if (vm_push(vm, a) != 0) return -1;
            break;
        case VM_PRINT:
            if (vm_pop(vm, &a) != 0) return -1;
            printf("%g\n", a);
            break;
        case VM_DUP:
            if (vm_stack_top(vm, &a) != 0) {
                return vm_fail(vm, "stack underflow");
            }
            if (vm_push(vm, a) != 0) return -1;
            break;
        case VM_SWAP:
            if (vm->sp < 2) return vm_fail(vm, "stack underflow");
            a = vm->stack[vm->sp - 1];
            vm->stack[vm->sp - 1] = vm->stack[vm->sp - 2];
            vm->stack[vm->sp - 2] = a;
            break;
        case VM_NEW_SYNAPSE: {
            double delay_d;
            double cond_d;
            double post_d;
            double pre_d;
            if (vm_pop(vm, &delay_d) != 0 || vm_pop(vm, &cond_d) != 0 ||
                vm_pop(vm, &post_d) != 0 || vm_pop(vm, &pre_d) != 0) {
                return -1;
            }
            int pre = (int)pre_d;
            int post = (int)post_d;
            if (pre < 0 || pre >= vm->n_neurons ||
                post < 0 || post >= vm->n_neurons) {
                return vm_fail(vm, "indice de neurona fuera de rango");
            }
            if (delay_d < 0.0 || cond_d < 0.0) {
                return vm_fail(vm, "NEW_SYNAPSE con valores negativos");
            }
            if (vm->n_synapses >= VM_MAX_SYNAPSES) {
                return vm_fail(vm, "demasiadas sinapsis");
            }
            int e = vm->n_synapses;
            chemical_init(&vm->synapses[e], delay_d, cond_d, 0.5, 5.0,
                          0.0, post);
            vm->syn_pre[e] = pre;
            vm->syn_post[e] = post;
            vm->syn_decay_g[e] = exp(-VM_DT_MS / 5.0);
            vm->syn_decay_rise[e] = exp(-VM_DT_MS / 0.5);
            vm->syn_peak[e] = chemical_normalization_peak(&vm->synapses[e]);
            vm->n_synapses++;
            break;
        }
        case VM_NEW_SYNAPSE_TAUS: {
            double decay_d;
            double rise_d;
            double delay_d;
            double cond_d;
            double post_d;
            double pre_d;
            if (vm_pop(vm, &decay_d) != 0 || vm_pop(vm, &rise_d) != 0 ||
                vm_pop(vm, &delay_d) != 0 || vm_pop(vm, &cond_d) != 0 ||
                vm_pop(vm, &post_d) != 0 || vm_pop(vm, &pre_d) != 0) {
                return -1;
            }
            int pre = (int)pre_d;
            int post = (int)post_d;
            if (pre < 0 || pre >= vm->n_neurons ||
                post < 0 || post >= vm->n_neurons) {
                return vm_fail(vm, "indice de neurona fuera de rango");
            }
            if (delay_d < 0.0 || cond_d < 0.0 || rise_d <= 0.0 ||
                decay_d <= rise_d) {
                return vm_fail(vm, "NEW_SYNAPSE_TAUS con valores invalidos");
            }
            if (vm->n_synapses >= VM_MAX_SYNAPSES) {
                return vm_fail(vm, "demasiadas sinapsis");
            }
            int e = vm->n_synapses;
            chemical_init(&vm->synapses[e], delay_d, cond_d, rise_d,
                          decay_d, 0.0, post);
            vm->syn_pre[e] = pre;
            vm->syn_post[e] = post;
            vm->syn_decay_g[e] = exp(-VM_DT_MS / decay_d);
            vm->syn_decay_rise[e] = exp(-VM_DT_MS / rise_d);
            vm->syn_peak[e] = chemical_normalization_peak(&vm->synapses[e]);
            vm->n_synapses++;
            break;
        }
        case VM_JUMP: {
            long target = (long)in->num;
            if (target < 0 || (size_t)target >= len) {
                return vm_fail(vm, "destino de salto fuera de rango");
            }
            pc = (size_t)target;
            continue;
        }
        case VM_JUMP_IF_FALSE: {
            if (vm_pop(vm, &a) != 0) return -1;
            if (a == 0.0) {
                long target = (long)in->num;
                if (target < 0 || (size_t)target >= len) {
                    return vm_fail(vm, "destino de salto fuera de rango");
                }
                pc = (size_t)target;
                continue;
            }
            break;
        }
        default:
            return vm_fail(vm, "opcode desconocido");
        }
        pc++;
    }
    return 0;
}

/* ------------------------- Ensamblador de texto ------------------------- */

static const struct { const char *name; int op; } VM_OPS[] = {
    {"HALT", VM_HALT},
    {"PUSH_CONST", VM_PUSH_CONST},
    {"POP", VM_POP},
    {"ADD", VM_ADD},
    {"SUB", VM_SUB},
    {"MUL", VM_MUL},
    {"DIV", VM_DIV},
    {"NEW_NEURON", VM_NEW_NEURON},
    {"EXCITE", VM_EXCITE},
    {"TICK", VM_TICK},
    {"SPIKES", VM_SPIKES},
    {"MEM_STORE", VM_MEM_STORE},
    {"MEM_RECALL", VM_MEM_RECALL},
    {"PRINT", VM_PRINT},
    {"DUP", VM_DUP},
    {"SWAP", VM_SWAP},
    {"NEW_SYNAPSE", VM_NEW_SYNAPSE},
    {"JUMP", VM_JUMP},
    {"JUMP_IF_FALSE", VM_JUMP_IF_FALSE},
    {"NEW_SYNAPSE_TAUS", VM_NEW_SYNAPSE_TAUS},
};

int vm_load_text(const char *text, VmInstr **out_code, size_t *out_len)
{
    if (text == NULL || out_code == NULL || out_len == NULL) {
        return -1;
    }
    *out_code = NULL;
    *out_len = 0;
    size_t cap = 0;

    char *copy = (char *)malloc(strlen(text) + 1);
    if (copy == NULL) return -1;
    strcpy(copy, text);

    char *save = NULL;
    char *line = strtok_r(copy, "\n", &save);
    int failed = 0;
    while (line != NULL && !failed) {
        /* Comentario: recortar desde '#'. */
        char *hash = strchr(line, '#');
        if (hash != NULL) *hash = '\0';
        while (isspace((unsigned char)*line)) line++;
        size_t llen = strlen(line);
        while (llen > 0 && isspace((unsigned char)line[llen - 1])) {
            line[--llen] = '\0';
        }
        if (llen > 0) {
            char opname[32];
            int op_found = -1;
            for (size_t k = 0; k < sizeof(VM_OPS) / sizeof(VM_OPS[0]); ++k) {
                size_t nl = strlen(VM_OPS[k].name);
                if (strncmp(line, VM_OPS[k].name, nl) == 0 &&
                    (line[nl] == '\0' || isspace((unsigned char)line[nl]))) {
                    op_found = VM_OPS[k].op;
                    snprintf(opname, sizeof(opname), "%s", VM_OPS[k].name);
                    break;
                }
            }
            if (op_found < 0) {
                failed = 1;
                break;
            }
            const char *arg = line + strlen(opname);
            while (isspace((unsigned char)*arg)) arg++;

            VmInstr instr;
            instr.op = op_found;
            instr.num = 0.0;
            instr.text = NULL;
            if (op_found == VM_PUSH_CONST || op_found == VM_JUMP ||
                op_found == VM_JUMP_IF_FALSE) {
                if (*arg == '\0') { failed = 1; break; }
                instr.num = strtod(arg, NULL);
            } else if (op_found == VM_MEM_STORE || op_found == VM_MEM_RECALL) {
                if (*arg != '"') { failed = 1; break; }
                const char *closeq = strchr(arg + 1, '"');
                if (closeq == NULL) { failed = 1; break; }
                size_t tlen = (size_t)(closeq - (arg + 1));
                char *t = (char *)malloc(tlen + 1);
                if (t == NULL) { failed = 1; break; }
                memcpy(t, arg + 1, tlen);
                t[tlen] = '\0';
                instr.text = t;
            }
            if (*out_len == cap) {
                size_t new_cap = (cap == 0) ? 32 : cap * 2;
                VmInstr *new_code = (VmInstr *)realloc(*out_code,
                                      new_cap * sizeof(VmInstr));
                if (new_code == NULL) {
                    free((void *)instr.text);
                    failed = 1;
                    break;
                }
                *out_code = new_code;
                cap = new_cap;
            }
            (*out_code)[(*out_len)++] = instr;
        }
        line = strtok_r(NULL, "\n", &save);
    }
    free(copy);
    if (failed) {
        vm_free_program(*out_code, *out_len);
        *out_code = NULL;
        *out_len = 0;
        return -1;
    }
    return 0;
}

void vm_free_program(VmInstr *code, size_t len)
{
    if (code == NULL) return;
    for (size_t i = 0; i < len; ++i) {
        free((void *)code[i].text);
    }
    free(code);
}
