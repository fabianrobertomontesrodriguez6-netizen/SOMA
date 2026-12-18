#define _POSIX_C_SOURCE 200809L /* mkstemp con -std=c11 estricto */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include "vm.h"

static int failures = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            fprintf(stderr, "FALLO %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            failures++;                                                      \
        }                                                                    \
    } while (0)

#define CHECK_NEAR(actual, expected, tol)                                       \
    do {                                                                        \
        double _a = (actual);                                                   \
        double _e = (expected);                                                 \
        if (fabs(_a - _e) > (tol)) {                                            \
            fprintf(stderr, "FALLO %s:%d: %s = %.12g, esperado %.12g\n",        \
                    __FILE__, __LINE__, #actual, _a, _e);                       \
            failures++;                                                         \
        }                                                                       \
    } while (0)

/* Declaraciones minimas de SQLite para consultas directas de esquema
 * en los tests de registro (mismo soname runtime que vm.c). */
typedef struct sqlite3 sqlite3;
typedef struct sqlite3_stmt sqlite3_stmt;
int sqlite3_open(const char *filename, sqlite3 **db);
int sqlite3_close(sqlite3 *db);
int sqlite3_prepare_v2(sqlite3 *db, const char *sql, int nbyte,
                       sqlite3_stmt **stmt, const char **tail);
long long sqlite3_column_int64(sqlite3_stmt *stmt, int col);
int sqlite3_step(sqlite3_stmt *stmt);
int sqlite3_exec(sqlite3 *db, const char *sql,
                 int (*callback)(void *, int, char **, char **),
                 void *arg, char **errmsg);
int sqlite3_finalize(sqlite3_stmt *stmt);

static long query_count(const char *db_path, const char *sql)
{
    sqlite3 *db = NULL;
    CHECK(sqlite3_open(db_path, &db) == 0);
    if (db == NULL) return -1;
    sqlite3_stmt *stmt = NULL;
    CHECK(sqlite3_prepare_v2(db, sql, -1, &stmt, NULL) == 0);
    if (stmt == NULL) {
        sqlite3_close(db);
        return -1;
    }
    long out = -1;
    if (sqlite3_step(stmt) == 100) {
        out = (long)sqlite3_column_int64(stmt, 0);
    }
    sqlite3_finalize(stmt);
    sqlite3_close(db);
    return out;
}

/* Como query_count pero sin registrar fallo si la consulta no aplica
 * (p. ej. la extension vec0 no cargo en este entorno). */
static long query_count_soft(const char *db_path, const char *sql)
{
    sqlite3 *db = NULL;
    if (sqlite3_open(db_path, &db) != 0 || db == NULL) return -1;
    sqlite3_stmt *stmt = NULL;
    if (sqlite3_prepare_v2(db, sql, -1, &stmt, NULL) != 0 || stmt == NULL) {
        sqlite3_close(db);
        return -1;
    }
    long out = -1;
    if (sqlite3_step(stmt) == 100) {
        out = (long)sqlite3_column_int64(stmt, 0);
    }
    sqlite3_finalize(stmt);
    sqlite3_close(db);
    return out;
}

static int run_text(Vm *vm, const char *text)
{
    VmInstr *code = NULL;
    size_t len = 0;
    if (vm_load_text(text, &code, &len) != 0) {
        return -2;
    }
    int rc = vm_run(vm, code, len);
    vm_free_program(code, len);
    return rc;
}

static void test_arithmetic(void)
{
    Vm *vm = vm_create(NULL);
    CHECK(vm != NULL);
    if (vm == NULL) return;

    /* 2 + 3*4 = 14 */
    CHECK(run_text(vm,
        "PUSH_CONST 2\n"
        "PUSH_CONST 3\n"
        "PUSH_CONST 4\n"
        "MUL\n"
        "ADD\n"
        "HALT\n") == 0);
    double top = 0.0;
    CHECK(vm_stack_top(vm, &top) == 0);
    CHECK_NEAR(top, 14.0, 1e-12);

    /* Division por cero y underflow son errores, no crashes. */
    Vm *vm2 = vm_create(NULL);
    CHECK(vm2 != NULL);
    if (vm2 != NULL) {
        CHECK(run_text(vm2, "PUSH_CONST 1\nPUSH_CONST 0\nDIV\n") == -1);
        vm_destroy(vm2);
    }
    Vm *vm3 = vm_create(NULL);
    CHECK(vm3 != NULL);
    if (vm3 != NULL) {
        CHECK(run_text(vm3, "ADD\n") == -1);
        vm_destroy(vm3);
    }
    vm_destroy(vm);
}

static void test_neuron_tick(void)
{
    Vm *vm = vm_create(NULL);
    CHECK(vm != NULL);
    if (vm == NULL) return;

    /* Neurona con 250 pA durante 1000 pasos de 0.1 ms: 4 spikes
     * (a 18.3, 40.3, 62.3 y 84.3 ms, como el LIF de la CLI). */
    CHECK(run_text(vm,
        "PUSH_CONST 250\n"
        "NEW_NEURON\n"
        "PUSH_CONST 1000\n"
        "TICK\n"
        "SPIKES\n"
        "HALT\n") == 0);
    double top = -1.0;
    CHECK(vm_stack_top(vm, &top) == 0);
    CHECK_NEAR(top, 4.0, 1e-12);
    vm_destroy(vm);
}

static void test_memory_persists(void)
{
    char tmpl[] = "/tmp/soma_vm_test_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0);
    if (fd < 0) return;
    close(fd);
    unlink(tmpl); /* sqlite lo crea con el esquema */

    Vm *vm = vm_create(tmpl);
    CHECK(vm != NULL);
    if (vm == NULL) return;
    CHECK(run_text(vm,
        "PUSH_CONST 0.9\n"
        "MEM_STORE \"gato negro\"\n"
        "HALT\n") == 0);
    vm_destroy(vm);

    /* Reabrir la misma DB en otra VM: el engrama sigue ahi. */
    Vm *vm2 = vm_create(tmpl);
    CHECK(vm2 != NULL);
    if (vm2 == NULL) {
        unlink(tmpl);
        return;
    }
    double top = 0.0;
    CHECK(run_text(vm2,
        "MEM_RECALL \"gato\"\n"
        "HALT\n") == 0);
    CHECK(vm_stack_top(vm2, &top) == 0);
    CHECK_NEAR(top, 0.9, 1e-12);

    CHECK(run_text(vm2,
        "MEM_RECALL \"pez\"\n"
        "HALT\n") == 0);
    CHECK(vm_stack_top(vm2, &top) == 0);
    CHECK_NEAR(top, -1.0, 1e-12);
    vm_destroy(vm2);
    unlink(tmpl);
}

static void test_forget_consolidate_and_scripts(void)
{
    char tmpl[] = "/tmp/soma_vm_m3_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0);
    if (fd < 0) return;
    close(fd);
    unlink(tmpl);

    Vm *vm = vm_create(tmpl);
    CHECK(vm != NULL);
    if (vm == NULL) return;

    double top = 0.0;
    CHECK(run_text(vm, "PUSH_CONST 0.9\nMEM_STORE \"gato negro\"\nHALT\n") == 0);
    CHECK(run_text(vm, "PUSH_CONST 0.2\nMEM_STORE \"pez rojo\"\nHALT\n") == 0);
    CHECK(run_text(vm, "PUSH_CONST 0.5\nMEM_STORE \"gato negro\"\nHALT\n") == 0);

    /* Olvido: umbral 0.5 borra solo el de 0.2. */
    CHECK(run_text(vm, "PUSH_CONST 0.5\nMEM_FORGET\nHALT\n") == 0);
    CHECK(vm_stack_top(vm, &top) == 0);
    CHECK_NEAR(top, 1.0, 1e-12);
    CHECK(run_text(vm, "MEM_RECALL \"pez\"\nHALT\n") == 0);
    CHECK(vm_stack_top(vm, &top) == 0);
    CHECK_NEAR(top, -1.0, 1e-12);

    /* Consolidacion: tres filas "gato negro" se fusionan en la mas
     * reciente (0.7): se eliminan 2 duplicados. */
    CHECK(run_text(vm, "PUSH_CONST 0.7\nMEM_STORE \"gato negro\"\nHALT\n") == 0);
    CHECK(run_text(vm, "MEM_CONSOLIDATE\nHALT\n") == 0);
    CHECK(vm_stack_top(vm, &top) == 0);
    CHECK_NEAR(top, 2.0, 1e-12);
    CHECK(run_text(vm, "MEM_RECALL \"gato\"\nHALT\n") == 0);
    CHECK(vm_stack_top(vm, &top) == 0);
    CHECK_NEAR(top, 0.7, 1e-12);

    /* Scripts en BD + sandbox por proceso. */
    CHECK(vm_script_save(vm, "saludo",
        "PUSH_CONST 40\nPUSH_CONST 2\nADD\nPRINT\nHALT\n") == 0);
    CHECK(vm_script_save(vm, "escribe",
        "PUSH_CONST 0.5\nMEM_STORE \"x\"\nHALT\n") == 0);
    CHECK(vm_script_save(vm, "bucle", "JUMP 0\n") == 0);
    vm_destroy(vm);

    char buf[4096];
    CHECK(vm_run_script_sandboxed(tmpl, "saludo", 5.0,
                                  buf, sizeof(buf)) == 0);
    CHECK(strstr(buf, "42") != NULL);
    /* El hijo abre la BD en solo lectura: MEM_STORE debe fallar. */
    CHECK(vm_run_script_sandboxed(tmpl, "escribe", 5.0,
                                  buf, sizeof(buf)) != 0);
    /* Bucle infinito: el timeout lo mata (rc=1) sin colgar el test. */
    CHECK(vm_run_script_sandboxed(tmpl, "bucle", 1.0,
                                  buf, sizeof(buf)) == 1);
    /* Nombre inexistente. */
    CHECK(vm_run_script_sandboxed(tmpl, "no-existe", 5.0,
                                  buf, sizeof(buf)) == -1);
    unlink(tmpl);
}

/* Textos como valores: pila, locales, globales, recolector y limites. */
static void test_vm_texts(void)
{
    Vm *vm = vm_create(NULL);
    CHECK(vm != NULL);
    if (vm == NULL) return;
    double top = 0.0;
    const char *text;

    CHECK(run_text(vm,
        "PUSH_TEXT \"a \\\"b\\\" # \\n\\t\\\\\" # comentario\nHALT\n") == 0);
    text = vm_stack_top_text(vm);
    CHECK(text != NULL && strcmp(text, "a \"b\" # \n\t\\") == 0);
    CHECK(vm_stack_top(vm, &top) == -1); /* no es un numero */

    /* DUP, SWAP, locales y globales conservan el texto. */
    CHECK(run_text(vm,
        "PUSH_TEXT \"x\"\nSTORE 3\nPUSH_TEXT \"y\"\nSTORE_GLOBAL \"g\"\n"
        "LOAD 3\nLOAD_GLOBAL \"g\"\nSWAP\nADD\nDUP\nADD\nHALT\n") == 0);
    text = vm_stack_top_text(vm);
    CHECK(text != NULL && strcmp(text, "yxyx") == 0);
    CHECK(run_text(vm, "PUSH_CONST 1\nHALT\n") == 0);
    CHECK(vm_stack_top_text(vm) == NULL);

    /* Una operacion numerica rechaza un texto. */
    CHECK(run_text(vm, "PUSH_TEXT \"1\"\nTICK\nHALT\n") == -1);
    CHECK(strstr(vm_error(vm), "se esperaba un numero") != NULL);
    CHECK(run_text(vm, "PUSH_TEXT \"1\"\nBUILD_VECTOR 1\nHALT\n") == 0);
    CHECK(run_text(vm, "PUSH_TEXT \"1\"\nLOOP 0\nHALT\n") == -1);

    /* Un NaN con la etiqueta de los textos no se convierte en uno. */
    CHECK(run_text(vm,
        "PUSH_CONST nan(0x4000000000000)\nPRINT\nHALT\n") == 0);
    CHECK(run_text(vm, "PUSH_CONST nan(0x4000000000000)\nHALT\n") == 0);
    CHECK(vm_stack_top_text(vm) == NULL);

    /* Recolector: 200000 textos temporales; el vivo no cambia. */
    CHECK(run_text(vm,
        "PUSH_TEXT \"vivo\"\n"                    /* 0 */
        "PUSH_CONST 200000\n"                     /* 1 */
        "PUSH_TEXT \"temporal de relleno\"\nPOP\n" /* 2 */
        "LOOP 2\nHALT\n") == 0);
    text = vm_stack_top_text(vm);
    CHECK(text != NULL && strcmp(text, "vivo") == 0);

    /* Memoria con el texto en la pila; sin el, pila vacia o numero. */
    CHECK(run_text(vm,
        "PUSH_CONST 0.5\nPUSH_TEXT \"k=v\"\nMEM_STORE 1\n"
        "PUSH_TEXT \"k=\"\nMEM_RECALL_TEXT\nHALT\n") == 0);
    text = vm_stack_top_text(vm);
    CHECK(text != NULL && strcmp(text, "k=v") == 0);
    CHECK(run_text(vm, "PUSH_CONST 1\nMEM_RECALL\nHALT\n") == -1);
    vm_destroy(vm);

    /* dividir con separador en 200 trozos: crearlos mueve vm->texts, donde
     * esta el separador (ASan lo veia como uso tras liberar). */
    vm = vm_create(NULL);
    CHECK(vm != NULL);
    if (vm != NULL) {
        char prog[1024], expected[512];
        size_t n = 0, m = 0;
        n += (size_t)snprintf(prog, sizeof(prog), "PUSH_TEXT \"");
        for (int i = 0; i < 200; ++i) {
            prog[n++] = 'a';
            expected[m++] = 'a';
            if (i < 199) {
                prog[n++] = ',';
                expected[m++] = '-';
            }
        }
        expected[m] = '\0';
        snprintf(prog + n, sizeof(prog) - n,
                 "\"\nPUSH_TEXT \",\"\nNATIVE_CALL 19 2\n"
                 "PUSH_TEXT \"-\"\nNATIVE_CALL 18 2\nHALT\n");
        CHECK(run_text(vm, prog) == 0);
        text = vm_stack_top_text(vm);
        CHECK(text != NULL && strcmp(text, expected) == 0);
        vm_destroy(vm);
    }

    VmInstr *code = NULL;
    size_t len = 0;
    const char *bad[] = {
        "PUSH_TEXT\n", "PUSH_TEXT hola\n", "PUSH_TEXT \"a\n",
        "PUSH_TEXT \"a\\q\"\n", "PUSH_TEXT \"a\\\n", "PUSH_TEXT \"a\" b\n",
        "MEM_STORE gato\n", "MEM_LIST x\n",
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); ++i) {
        CHECK(vm_load_text(bad[i], &code, &len) == -1);
    }
}

/* Colecciones como valores: referencias, recolector y errores. */
static void test_vm_collections_values(void)
{
    Vm *vm = vm_create(NULL);
    CHECK(vm != NULL);
    if (vm == NULL) return;
    double top = 0.0;

    /* Lista con un texto y otra lista; el tope no es un numero. */
    CHECK(run_text(vm,
        "PUSH_TEXT \"a\"\nPUSH_CONST 1\nBUILD_VECTOR 1\nBUILD_VECTOR 2\n"
        "STORE_GLOBAL \"l\"\nLOAD_GLOBAL \"l\"\nHALT\n") == 0);
    CHECK(vm_stack_top(vm, &top) == -1);
    CHECK(vm_stack_top_text(vm) == NULL);
    CHECK(run_text(vm, "PUSH_CONST 0\nINDEX\nHALT\n") == 0);
    const char *text = vm_stack_top_text(vm);
    CHECK(text != NULL && strcmp(text, "a") == 0);

    /* Muchas mas de 64 (el antiguo limite): 100000 listas temporales. */
    CHECK(run_text(vm,
        "POP\nPUSH_CONST 100000\nPUSH_CONST 1\nBUILD_VECTOR 1\nPOP\n"
        "LOOP 2\nLOAD_GLOBAL \"l\"\nPUSH_CONST -1\nINDEX\n"
        "PUSH_CONST 0\nINDEX\nHALT\n") == 0);
    CHECK(vm_stack_top(vm, &top) == 0);
    CHECK_NEAR(top, 1.0, 1e-12);

    /* Un numero ya no sirve como referencia, ni un NaN con su etiqueta. */
    CHECK(run_text(vm, "PUSH_CONST 0\nCOLLECTION_LEN\nHALT\n") == -1);
    CHECK(run_text(vm,
        "PUSH_CONST nan(0x5000000000000)\nCOLLECTION_LEN\nHALT\n") == -1);
    CHECK(run_text(vm, "PUSH_CONST 1\nBUILD_VECTOR 1\nTICK\nHALT\n") == -1);
    CHECK(run_text(vm, "BUILD_VECTOR 9999\nHALT\n") == -1);
    CHECK(run_text(vm, "BUILD_DICT 9999\nHALT\n") == -1);
    CHECK(run_text(vm, "BUILD_VECTOR 0\nLOOP 0\nHALT\n") == -1);
    CHECK(run_text(vm, "BUILD_VECTOR 0\nNATIVE_CALL 14 1\nHALT\n") == -1);
    CHECK(run_text(vm, "BUILD_VECTOR 0\nNATIVE_CALL 24 1\nHALT\n") == -1);
    vm_destroy(vm);
}

static void test_bad_program(void)
{
    VmInstr *code = NULL;
    size_t len = 0;
    CHECK(vm_load_text("FOO 1\n", &code, &len) == -1);
    CHECK(code == NULL);
}

static void test_flow_control(void)
{
    Vm *vm = vm_create(NULL);
    CHECK(vm != NULL);
    if (vm == NULL) return;
    /* Cuenta atras con DUP/JUMP_IF_FALSE/JUMP hasta imprimir 0. */
    CHECK(run_text(vm,
        "PUSH_CONST 3\n"      /* 0 */
        "DUP\n"               /* 1 */
        "JUMP_IF_FALSE 6\n"   /* 2 */
        "PUSH_CONST 1\n"      /* 3 */
        "SUB\n"               /* 4 */
        "JUMP 1\n"            /* 5 */
        "PRINT\n"             /* 6 */
        "HALT\n") == 0);
    double top = 0.0;
    CHECK(vm_stack_top(vm, &top) == -1); /* PRINT consumio el 0 */
    vm_destroy(vm);
}

static void test_vm_synapse(void)
{
    Vm *vm = vm_create(NULL);
    CHECK(vm != NULL);
    if (vm == NULL) return;
    /* Pre con 250 pA -> sinapsis chemical (50 nS, retardo 5) -> post en 0:
     * en 100 ms el post dispara (como el par chemical de sim.c). */
    CHECK(run_text(vm,
        "PUSH_CONST 250\n"
        "NEW_NEURON\n"
        "PUSH_CONST 0\n"
        "NEW_NEURON\n"
        "PUSH_CONST 50\n"
        "PUSH_CONST 5\n"
        "NEW_SYNAPSE\n"
        "PUSH_CONST 1000\n"
        "TICK\n"
        "PUSH_CONST 1\n"
        "SPIKES\n"
        "HALT\n") == 0);
    double top = 0.0;
    CHECK(vm_stack_top(vm, &top) == 0);
    CHECK(top > 0.0);
    vm_destroy(vm);
}

/* Snapshot con el numero de cada sinapsis: una pareja puede tener una
 * basica y una quimica (antes `guardar` fallaba: la clave era la pareja) y
 * cargar conserva los numeros (antes se reordenaban por (pre, post)). */
static void test_snapshot_keeps_synapse_numbers(void)
{
    char tmpl[] = "/tmp/soma_vm_synidx_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0);
    if (fd < 0) return;
    close(fd);
    unlink(tmpl);

    Vm *vm = vm_create(tmpl);
    CHECK(vm != NULL);
    if (vm == NULL) return;
    CHECK(run_text(vm,
        "PUSH_CONST 0\nNEW_NEURON\nPOP\n"
        "PUSH_CONST 0\nNEW_NEURON\nPOP\n"
        /* 0: 1->0 quimica; 1: 0->1 quimica; 2: 0->1 basica */
        "PUSH_CONST 1\nPUSH_CONST 0\nPUSH_CONST 5\nPUSH_CONST 1\n"
        "NEW_SYNAPSE\n"
        "PUSH_CONST 0\nPUSH_CONST 1\nPUSH_CONST 7\nPUSH_CONST 1\n"
        "NEW_SYNAPSE\n"
        "PUSH_CONST 0\nPUSH_CONST 1\nPUSH_CONST 3\nPUSH_CONST 2\n"
        "NEW_SYNAPSE_BASIC\n"
        "SNAPSHOT_SAVE \"num\"\n"
        "HALT\n") == 0);
    vm_destroy(vm);
    CHECK(query_count(tmpl,
        "SELECT COUNT(*) FROM snapshot_synapses WHERE brain='num';") == 3);

    /* Cargar y volver a guardar con otro nombre: mismos numeros. */
    vm = vm_create(tmpl);
    CHECK(vm != NULL);
    if (vm == NULL) return;
    CHECK(run_text(vm, "SNAPSHOT_LOAD \"num\"\nSNAPSHOT_SAVE \"num2\"\n"
                       "HALT\n") == 0);
    vm_destroy(vm);
    CHECK(query_count(tmpl,
        "SELECT pre_idx FROM snapshot_synapses"
        " WHERE brain='num2' AND syn_idx=0;") == 1);
    CHECK(query_count(tmpl,
        "SELECT CAST(conductance AS INTEGER) FROM snapshot_synapses"
        " WHERE brain='num2' AND syn_idx=1;") == 7);
    CHECK(query_count(tmpl,
        "SELECT is_basic FROM snapshot_synapses"
        " WHERE brain='num2' AND syn_idx=2;") == 1);
    unlink(tmpl);
}

static void test_snapshot_session_tx_list(void)
{
    char tmpl[] = "/tmp/soma_vm_m3b_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0);
    if (fd < 0) return;
    close(fd);
    unlink(tmpl);

    /* Guardar snapshot de una neurona tras 1000 ticks (4 spikes). */
    Vm *vm1 = vm_create(tmpl);
    CHECK(vm1 != NULL);
    if (vm1 == NULL) return;
    CHECK(run_text(vm1,
        "PUSH_CONST 250\n"
        "NEW_NEURON\n"
        "POP\n"
        "PUSH_CONST 1000\n"
        "TICK\n"
        "SNAPSHOT_SAVE \"c1\"\n"
        "HALT\n") == 0);
    vm_destroy(vm1);

    /* Cargar en otra VM: el conteo de spikes persiste. */
    Vm *vm = vm_create(tmpl);
    CHECK(vm != NULL);
    if (vm == NULL) {
        unlink(tmpl);
        return;
    }
    double top = 0.0;
    CHECK(run_text(vm, "SNAPSHOT_LOAD \"c1\"\nPUSH_CONST 0\nSPIKES\nHALT\n") == 0);
    CHECK(vm_stack_top(vm, &top) == 0);
    CHECK_NEAR(top, 4.0, 1e-12);
    CHECK(run_text(vm, "POP\nHALT\n") == 0);

    /* Snapshot inexistente -> error, no crash. */
    CHECK(run_text(vm, "SNAPSHOT_LOAD \"nope\"\nHALT\n") == -1);

    /* Sesion + transaccion con rollback: lo guardado dentro se pierde. */
    CHECK(run_text(vm, "SESSION_OPEN \"c1\"\nHALT\n") == 0);
    CHECK(run_text(vm, "TX_BEGIN\nHALT\n") == 0);
    CHECK(run_text(vm, "PUSH_CONST 0.5\nMEM_STORE \"temporal\"\nHALT\n") == 0);
    CHECK(run_text(vm, "TX_ROLLBACK\nHALT\n") == 0);
    CHECK(run_text(vm, "MEM_RECALL \"temporal\"\nHALT\n") == 0);
    CHECK(vm_stack_top(vm, &top) == 0);
    CHECK_NEAR(top, -1.0, 1e-12);
    CHECK(run_text(vm, "POP\nHALT\n") == 0);

    /* Commit: ahora si persiste. */
    CHECK(run_text(vm, "TX_BEGIN\nHALT\n") == 0);
    CHECK(run_text(vm, "PUSH_CONST 0.6\nMEM_STORE \"temporal\"\nHALT\n") == 0);
    CHECK(run_text(vm, "TX_COMMIT\nHALT\n") == 0);
    CHECK(run_text(vm, "MEM_RECALL \"temporal\"\nHALT\n") == 0);
    CHECK(vm_stack_top(vm, &top) == 0);
    CHECK_NEAR(top, 0.6, 1e-12);
    CHECK(run_text(vm, "POP\nHALT\n") == 0);

    /* MEM_LIST imprime y empuja el conteo; FORGET_ID borra por id. */
    CHECK(run_text(vm, "PUSH_CONST 0.9\nMEM_STORE \"gato\"\nHALT\n") == 0);
    CHECK(run_text(vm, "PUSH_CONST 0.5\nMEM_STORE \"gato\"\nHALT\n") == 0);
    CHECK(run_text(vm, "MEM_LIST \"gato\" 5\nHALT\n") == 0);
    CHECK(vm_stack_top(vm, &top) == 0);
    CHECK_NEAR(top, 2.0, 1e-12);
    CHECK(run_text(vm, "POP\nHALT\n") == 0);
    /* ids en esta DB: temporal=1, gato(0.9)=2, gato(0.5)=3 */
    CHECK(run_text(vm, "PUSH_CONST 2\nMEM_FORGET_ID\nHALT\n") == 0);
    CHECK(vm_stack_top(vm, &top) == 0);
    CHECK_NEAR(top, 1.0, 1e-12);
    CHECK(run_text(vm, "POP\nHALT\n") == 0);
    CHECK(run_text(vm, "MEM_RECALL \"gato\"\nHALT\n") == 0);
    CHECK(vm_stack_top(vm, &top) == 0);
    CHECK_NEAR(top, 0.5, 1e-12);

    CHECK(run_text(vm, "SESSION_CLOSE\nHALT\n") == 0);
    vm_destroy(vm);
    unlink(tmpl);
}

static void test_vm_v2_ops(void)
{
    double top = 0.0;

    /* NEW_NEURON_PARAMS: tau_m=5 carga mas rapido que el defecto (20):
     * en 100 ms dispara mas de las 4 veces del caso por defecto. */
    {
        Vm *vm = vm_create(NULL);
        CHECK(vm != NULL);
        if (vm == NULL) return;
        CHECK(run_text(vm,
            "PUSH_CONST 250\n"
            "PUSH_CONST 5\n"
            "PUSH_CONST -70\n"
            "PUSH_CONST -55\n"
            "PUSH_CONST -75\n"
            "PUSH_CONST 100\n"
            "NEW_NEURON_PARAMS\n"
            "POP\n"
            "PUSH_CONST 1000\n"
            "TICK\n"
            "PUSH_CONST 0\n"
            "SPIKES\n"
            "HALT\n") == 0);
        CHECK(vm_stack_top(vm, &top) == 0);
        CHECK(top > 4.0);
        vm_destroy(vm);
    }

    /* NEW_NEURON_IZH: 200 ms con I=10 -> 5 spikes (igual que la CLI izh). */
    {
        Vm *vm = vm_create(NULL);
        CHECK(vm != NULL);
        if (vm == NULL) return;
        CHECK(run_text(vm,
            "PUSH_CONST -70\n"
            "PUSH_CONST 0.02\n"
            "PUSH_CONST 0.2\n"
            "PUSH_CONST -65\n"
            "PUSH_CONST 8\n"
            "PUSH_CONST 10\n"
            "NEW_NEURON_IZH\n"
            "POP\n"
            "PUSH_CONST 2000\n"
            "TICK\n"
            "PUSH_CONST 0\n"
            "SPIKES\n"
            "HALT\n") == 0);
        CHECK(vm_stack_top(vm, &top) == 0);
        CHECK_NEAR(top, 5.0, 1e-12);
        vm_destroy(vm);
    }

    /* NEW_SYNAPSE_BASIC: par 1000 nS/5 ms -> post dispara 4 veces. */
    {
        Vm *vm = vm_create(NULL);
        CHECK(vm != NULL);
        if (vm == NULL) return;
        CHECK(run_text(vm,
            "PUSH_CONST 250\n"
            "NEW_NEURON\n"
            "PUSH_CONST 0\n"
            "NEW_NEURON\n"
            "PUSH_CONST 1000\n"
            "PUSH_CONST 5\n"
            "NEW_SYNAPSE_BASIC\n"
            "PUSH_CONST 1000\n"
            "TICK\n"
            "PUSH_CONST 1\n"
            "SPIKES\n"
            "HALT\n") == 0);
        CHECK(vm_stack_top(vm, &top) == 0);
        CHECK_NEAR(top, 4.0, 1e-12);
        vm_destroy(vm);
    }

    /* Snapshot con Izhikevich + MEM_LINK + RUN_SCRIPT en la misma DB. */
    {
        char tmpl[] = "/tmp/soma_vm_v2_XXXXXX";
        int fd = mkstemp(tmpl);
        CHECK(fd >= 0);
        if (fd < 0) return;
        close(fd);
        unlink(tmpl);

        Vm *vm = vm_create(tmpl);
        CHECK(vm != NULL);
        if (vm == NULL) return;
        CHECK(run_text(vm,
            "PUSH_CONST -70\nPUSH_CONST 0.02\nPUSH_CONST 0.2\n"
            "PUSH_CONST -65\nPUSH_CONST 8\nPUSH_CONST 10\n"
            "NEW_NEURON_IZH\nPOP\n"
            "PUSH_CONST 2000\nTICK\n"
            "SNAPSHOT_SAVE \"iz1\"\n"
            "HALT\n") == 0);
        CHECK(vm_script_save(vm, "eco",
            "PUSH_CONST 40\nPUSH_CONST 2\nADD\nPRINT\nHALT\n") == 0);
        vm_destroy(vm);

        Vm *vm2 = vm_create(tmpl);
        CHECK(vm2 != NULL);
        if (vm2 == NULL) {
            unlink(tmpl);
            return;
        }
        CHECK(run_text(vm2,
            "SNAPSHOT_LOAD \"iz1\"\nPUSH_CONST 0\nSPIKES\nHALT\n") == 0);
        CHECK(vm_stack_top(vm2, &top) == 0);
        CHECK_NEAR(top, 5.0, 1e-12);
        CHECK(run_text(vm2, "POP\nHALT\n") == 0);

        CHECK(run_text(vm2, "PUSH_CONST 0.5\nMEM_STORE \"a\"\nHALT\n") == 0);
        CHECK(run_text(vm2, "PUSH_CONST 0.6\nMEM_STORE \"b\"\nHALT\n") == 0);
        CHECK(run_text(vm2, "PUSH_CONST 1\nPUSH_CONST 2\n"
                            "PUSH_CONST 0.25\nMEM_LINK\nHALT\n") == 0);
        CHECK(vm_stack_top(vm2, &top) == 0);
        CHECK_NEAR(top, 1.0, 1e-12);
        CHECK(run_text(vm2, "POP\nHALT\n") == 0);

        /* RUN_SCRIPT imprime 42 (hijo sandbox) y empuja rc=0. */
        CHECK(run_text(vm2, "RUN_SCRIPT \"eco\"\nHALT\n") == 0);
        CHECK(vm_stack_top(vm2, &top) == 0);
        CHECK_NEAR(top, 0.0, 1e-12);
        vm_destroy(vm2);
        unlink(tmpl);
    }
}

static void test_hybrid_replay_optimistic(void)
{
    char tmpl[] = "/tmp/soma_vm_hyb_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0);
    if (fd < 0) return;
    close(fd);
    unlink(tmpl);

    Vm *vm = vm_create(tmpl);
    CHECK(vm != NULL);
    if (vm == NULL) return;
    double top = 0.0;

    CHECK(run_text(vm, "PUSH_CONST 0.8\nMEM_STORE \"gato negro\"\nHALT\n") == 0);
    CHECK(run_text(vm, "PUSH_CONST 0.8\nMEM_STORE \"perro blanco\"\nHALT\n") == 0);

    /* Hibrida indexada (FTS primero): solo el candidato textual
     * ("gato negro") entra a reordenamiento; empuja el conteo 1. */
    CHECK(run_text(vm, "MEM_RECALL_HYBRID \"gato\" 2\nHALT\n") == 0);
    CHECK(vm_stack_top(vm, &top) == 0);
    CHECK_NEAR(top, 1.0, 1e-12);
    CHECK(run_text(vm, "POP\nHALT\n") == 0);

    /* Replay: una recuperacion logueada (arriba) refuerza +0.05. */
    CHECK(run_text(vm, "MEM_REPLAY\nHALT\n") == 0);
    CHECK(vm_stack_top(vm, &top) == 0);
    CHECK(top >= 1.0);
    CHECK(run_text(vm, "POP\nHALT\nHALT\n") == 0);
    CHECK(run_text(vm, "MEM_RECALL \"gato\"\nHALT\n") == 0);
    CHECK(vm_stack_top(vm, &top) == 0);
    CHECK(top > 0.8);
    CHECK(run_text(vm, "POP\nHALT\n") == 0);
    vm_destroy(vm);

    /* Sesiones: B no puede abrir el mismo cuerpo mientras A la tiene
     * abierta (conflicto al abrir). A commitea (optimista), cierra, y
     * entonces B abre sobre la version nueva y tambien commitea. */
    Vm *va = vm_create(tmpl);
    Vm *vb = vm_create(tmpl);
    CHECK(va != NULL && vb != NULL);
    if (va == NULL || vb == NULL) {
        if (va != NULL) vm_destroy(va);
        if (vb != NULL) vm_destroy(vb);
        unlink(tmpl);
        return;
    }
    CHECK(run_text(va, "SESSION_OPEN \"shared\"\nHALT\n") == 0);
    CHECK(run_text(vb, "SESSION_OPEN \"shared\"\nHALT\n") == -1);
    CHECK(strstr(vm_error(vb), "conflicto") != NULL);
    CHECK(run_text(va, "TX_BEGIN\nHALT\n") == 0);
    CHECK(run_text(va, "PUSH_CONST 0.5\nMEM_STORE \"deA\"\nHALT\n") == 0);
    CHECK(run_text(va, "TX_COMMIT\nHALT\n") == 0);
    CHECK(run_text(va, "SESSION_CLOSE\nHALT\n") == 0);
    CHECK(run_text(vb, "SESSION_OPEN \"shared\"\nHALT\n") == 0);
    CHECK(run_text(vb, "TX_BEGIN\nHALT\n") == 0);
    CHECK(run_text(vb, "PUSH_CONST 0.5\nMEM_STORE \"deB\"\nHALT\n") == 0);
    CHECK(run_text(vb, "TX_COMMIT\nHALT\n") == 0);
    CHECK(run_text(vb, "SESSION_CLOSE\nHALT\n") == 0);
    vm_destroy(va);
    vm_destroy(vb);
    unlink(tmpl);
}

/* Ejecuta SQL suelto sobre la BD de un test. */
static void exec_sql(const char *db_path, const char *sql)
{
    sqlite3 *db = NULL;
    CHECK(sqlite3_open(db_path, &db) == 0);
    if (db == NULL) return;
    char *err = NULL;
    int rc = sqlite3_exec(db, sql, NULL, NULL, &err);
    if (rc != 0) fprintf(stderr, "exec_sql: %s\n", err != NULL ? err : "?");
    CHECK(rc == 0);
    sqlite3_close(db);
}

/* Una sesion que no se cierra no bloquea el cuerpo para siempre: se aborta
 * al terminar el programa, y al abrir se aborta la de un proceso de esta
 * maquina que ya no existe (kill -9). La de un proceso vivo si bloquea. */
static void test_vm_sessions_dont_block(void)
{
    char tmpl[] = "/tmp/soma_vm_ses_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0);
    if (fd < 0) return;
    close(fd);
    unlink(tmpl);

    Vm *vm = vm_create(tmpl);
    CHECK(vm != NULL);
    if (vm == NULL) return;
    CHECK(run_text(vm, "SESSION_OPEN \"c\"\nHALT\n") == 0);
    vm_destroy(vm); /* sin SESSION_CLOSE */
    CHECK(query_count(tmpl, "SELECT COUNT(*) FROM sessions"
                            " WHERE estado='abortada';") == 1);

    /* Proceso muerto de esta maquina con la sesion abierta. */
    pid_t child = fork();
    if (child == 0) _exit(0);
    CHECK(child > 0);
    waitpid(child, NULL, 0);
    char host[256];
    CHECK(gethostname(host, sizeof(host)) == 0);
    host[sizeof(host) - 1] = '\0';
    char sql[512];
    snprintf(sql, sizeof(sql),
             "INSERT INTO sessions(id, brain_id, inicio, estado,"
             " version_inicio, pid, host) VALUES('muerta', 'c', 'x', 'abierta',"
             " 0, %ld, '%s');", (long)child, host);
    exec_sql(tmpl, sql);
    vm = vm_create(tmpl);
    CHECK(vm != NULL);
    if (vm == NULL) return;
    CHECK(run_text(vm, "SESSION_OPEN \"c\"\nSESSION_CLOSE\nHALT\n") == 0);
    CHECK(query_count(tmpl, "SELECT COUNT(*) FROM sessions WHERE id='muerta'"
                            " AND estado='abortada';") == 1);

    /* Proceso vivo (este) con la sesion abierta: conflicto. */
    snprintf(sql, sizeof(sql),
             "INSERT INTO sessions(id, brain_id, inicio, estado,"
             " version_inicio, pid, host) VALUES('viva', 'c', 'x', 'abierta',"
             " 0, %ld, '%s');", (long)getpid(), host);
    exec_sql(tmpl, sql);
    CHECK(run_text(vm, "SESSION_OPEN \"c\"\nHALT\n") == -1);
    CHECK(strstr(vm_error(vm), "conflicto al abrir") != NULL);
    vm_destroy(vm);

    /* Olvidar por saliencia solo borra en el cuerpo actual. */
    vm = vm_create(tmpl);
    CHECK(vm != NULL);
    if (vm == NULL) return;
    CHECK(run_text(vm, "PUSH_CONST 0.1\nMEM_STORE \"debil default\"\n"
                       "SESSION_OPEN \"c2\"\n"
                       "PUSH_CONST 0.1\nMEM_STORE \"debil c2\"\n"
                       "PUSH_CONST 0.5\nMEM_FORGET\nSESSION_CLOSE\nHALT\n")
          == 0);
    vm_destroy(vm);
    CHECK(query_count(tmpl, "SELECT COUNT(*) FROM engrams"
                            " WHERE contenido='debil default';") == 1);
    CHECK(query_count(tmpl, "SELECT COUNT(*) FROM engrams"
                            " WHERE contenido='debil c2';") == 0);

    /* Las fechas son reales (UTC, ISO 8601), no el tiempo simulado. */
    CHECK(query_count(tmpl, "SELECT COUNT(*) FROM sessions WHERE id='1'"
        " AND inicio GLOB '20[0-9][0-9]-[01][0-9]-[0-3][0-9]T*Z'"
        " AND abs(julianday('now') - julianday(inicio)) < 1;") == 1);
    unlink(tmpl);
}

/* Triplet: una sinapsis quieta sigue haciendo decaer sus trazas. La post
 * dispara (sube r_post) y calla 1 s; un spike pre ya no debe deprimir. Antes
 * la traza se quedaba congelada en 1 y el peso bajaba de 0.5 a 0.488. */
static void test_vm_triplet_quiet_traces_decay(void)
{
    Vm *vm = vm_create(NULL);
    CHECK(vm != NULL);
    if (vm == NULL) return;
    CHECK(run_text(vm,
        "PUSH_CONST 1\nSET_PLASTICITY\n"
        "PUSH_CONST 0\nNEW_NEURON\nPOP\n"
        "PUSH_CONST 400\nNEW_NEURON\nPOP\n"
        "PUSH_CONST 0\nPUSH_CONST 1\nPUSH_CONST 1\nPUSH_CONST 1\nNEW_SYNAPSE\n"
        "PUSH_CONST 2000\nTICK\n"
        "PUSH_CONST 1\nPUSH_CONST 0\nACT\nPOP\n"
        "PUSH_CONST 10000\nTICK\n"
        "PUSH_CONST 0\nNATIVE_CALL 28 1\n"
        "PUSH_CONST 0\nPUSH_CONST 5000\nACT\nPOP\n"
        "PUSH_CONST 15\nTICK\n"
        "PUSH_CONST 0\nPUSH_CONST 0\nACT\nPOP\n"
        "PUSH_CONST 100\nTICK\n"
        "PUSH_CONST 0\nNATIVE_CALL 28 1\nSUB\nHALT\n") == 0);
    double drop = 1.0;
    CHECK(vm_stack_top(vm, &drop) == 0);
    CHECK_NEAR(drop, 0.0, 1e-9);
    vm_destroy(vm);
}

static double vm_pair_post_spikes(const char *prefix)
{
    Vm *vm = vm_create(NULL);
    CHECK(vm != NULL);
    if (vm == NULL) return -1.0;
    char prog[512];
    snprintf(prog, sizeof(prog),
        "%s"
        "PUSH_CONST 250\nNEW_NEURON\n"
        "PUSH_CONST 0\nNEW_NEURON\n"
        "PUSH_CONST 50\nPUSH_CONST 5\nNEW_SYNAPSE\n"
        "PUSH_CONST 5000\nTICK\n"
        "PUSH_CONST 1\nSPIKES\nHALT\n", prefix);
    CHECK(run_text(vm, prog) == 0);
    double top = -1.0;
    CHECK(vm_stack_top(vm, &top) == 0);
    vm_destroy(vm);
    return top;
}

static void test_vm_new_models_and_dt(void)
{
    /* AdEx (250 pA, defaults del ejemplo): 2 spikes en 100 ms, como la C. */
    {
        Vm *vm = vm_create(NULL);
        CHECK(vm != NULL);
        if (vm == NULL) return;
        CHECK(run_text(vm,
            "PUSH_CONST 250\nPUSH_CONST 20\nPUSH_CONST -70\n"
            "PUSH_CONST -50\nPUSH_CONST -60\nPUSH_CONST 100\n"
            "PUSH_CONST 2\nPUSH_CONST 30\nPUSH_CONST 2\nPUSH_CONST 60\n"
            "NEW_NEURON_ADEX\nPOP\n"
            "PUSH_CONST 1000\nTICK\nPUSH_CONST 0\nSPIKES\nHALT\n") == 0);
        double top = 0.0;
        CHECK(vm_stack_top(vm, &top) == 0);
        CHECK_NEAR(top, 2.0, 1e-12);
        vm_destroy(vm);
    }
    /* Hodgkin-Huxley: i_ext=10 uA/cm2 -> 14 spikes en 200 ms (~70 Hz, igual
     * con cualquier dt; antes solo se veia el cruce del ultimo subpaso y con
     * dt 0.1 salian 4). */
    {
        Vm *vm = vm_create(NULL);
        CHECK(vm != NULL);
        if (vm == NULL) return;
        CHECK(run_text(vm,
            "PUSH_CONST 10\nNEW_NEURON_HH\nPOP\n"
            "PUSH_CONST 2000\nTICK\nPUSH_CONST 0\nSPIKES\nHALT\n") == 0);
        double top = 0.0;
        CHECK(vm_stack_top(vm, &top) == 0);
        CHECK_NEAR(top, 14.0, 1e-12);
        vm_destroy(vm);
    }
    /* Multi2: entrada somatica 250 pA -> 2 spikes en 100 ms. */
    {
        Vm *vm = vm_create(NULL);
        CHECK(vm != NULL);
        if (vm == NULL) return;
        CHECK(run_text(vm,
            "PUSH_CONST 250\nPUSH_CONST 0\nPUSH_CONST 20\n"
            "PUSH_CONST -70\nPUSH_CONST -55\nPUSH_CONST -75\n"
            "PUSH_CONST 100\nPUSH_CONST 20\nPUSH_CONST -70\n"
            "PUSH_CONST 100\nPUSH_CONST 10\n"
            "NEW_NEURON_MULTI2\nPOP\n"
            "PUSH_CONST 1000\nTICK\nPUSH_CONST 0\nSPIKES\nHALT\n") == 0);
        double top = 0.0;
        CHECK(vm_stack_top(vm, &top) == 0);
        CHECK_NEAR(top, 2.0, 1e-12);
        vm_destroy(vm);
    }
    /* SET_DT: con dt=0.05, 2000 pasos = 100 ms -> los mismos 4 spikes. */
    {
        Vm *vm = vm_create(NULL);
        CHECK(vm != NULL);
        if (vm == NULL) return;
        CHECK(run_text(vm,
            "PUSH_CONST 0.05\nSET_DT\n"
            "PUSH_CONST 250\nNEW_NEURON\nPOP\n"
            "PUSH_CONST 2000\nTICK\nPUSH_CONST 0\nSPIKES\nHALT\n") == 0);
        double top = 0.0;
        CHECK(vm_stack_top(vm, &top) == 0);
        CHECK_NEAR(top, 4.0, 1e-12);
        vm_destroy(vm);

        Vm *bad = vm_create(NULL);
        CHECK(bad != NULL);
        if (bad != NULL) {
            CHECK(run_text(bad, "PUSH_CONST 0\nSET_DT\nHALT\n") == -1);
            vm_destroy(bad);
        }
    }
}

static void test_vm_plasticity_homeo_pruning(void)
{
    double pairwise = vm_pair_post_spikes("");
    double triplet = vm_pair_post_spikes("PUSH_CONST 1\nSET_PLASTICITY\n");
    double bcm = vm_pair_post_spikes("PUSH_CONST 2\nSET_PLASTICITY\n");
    CHECK(pairwise > 0.0);
    CHECK(triplet > pairwise);
    CHECK(bcm < pairwise);

    /* Poda con umbral 0.6 > w inicial (0.5): en el paso 100 se poda la
     * unica sinapsis antes del primer spike pre (18.3 ms) -> post = 0. */
    double pruned = vm_pair_post_spikes(
        "PUSH_CONST 100\nPUSH_CONST 0.6\nSET_PRUNING\n");
    CHECK_NEAR(pruned, 0.0, 1e-12);

    /* Homeostasis: misma neurona sola 2000 ms, con y sin objetivo 10 Hz. */
    double plain = 0.0;
    double homeo = 0.0;
    {
        Vm *vm = vm_create(NULL);
        CHECK(vm != NULL);
        if (vm == NULL) return;
        CHECK(run_text(vm,
            "PUSH_CONST 250\nNEW_NEURON\nPOP\n"
            "PUSH_CONST 20000\nTICK\nPUSH_CONST 0\nSPIKES\nHALT\n") == 0);
        CHECK(vm_stack_top(vm, &plain) == 0);
        vm_destroy(vm);
    }
    {
        Vm *vm = vm_create(NULL);
        CHECK(vm != NULL);
        if (vm == NULL) return;
        CHECK(run_text(vm,
            "PUSH_CONST 10\nPUSH_CONST 0.5\nPUSH_CONST 1000\n"
            "SET_HOMEOSTASIS\n"
            "PUSH_CONST 250\nNEW_NEURON\nPOP\n"
            "PUSH_CONST 20000\nTICK\nPUSH_CONST 0\nSPIKES\nHALT\n") == 0);
        CHECK(vm_stack_top(vm, &homeo) == 0);
        vm_destroy(vm);
    }
    CHECK(plain > 0.0);
    CHECK(homeo > 0.0);
    CHECK(homeo < plain);
}

static void test_vm_sampled_replay_provenance_snapshot(void)
{
    char tmpl[] = "/tmp/soma_vm_wave_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0);
    if (fd < 0) return;
    close(fd);
    unlink(tmpl);

    Vm *vm = vm_create(tmpl);
    CHECK(vm != NULL);
    if (vm == NULL) return;
    char prog[256];
    for (int i = 0; i < 20; ++i) {
        snprintf(prog, sizeof(prog),
                 "PUSH_CONST 0.5\nMEM_STORE \"item%02d\"\nHALT\n", i);
        CHECK(run_text(vm, prog) == 0);
        snprintf(prog, sizeof(prog), "MEM_RECALL \"item%02d\"\nHALT\n", i);
        CHECK(run_text(vm, prog) == 0);
        CHECK(run_text(vm, "POP\nHALT\n") == 0);
    }
    /* Muestra de 3: exactamente 3 engramas reforzados a 0.55. */
    CHECK(run_text(vm, "MEM_REPLAY 3\nHALT\n") == 0);
    double top = 0.0;
    CHECK(vm_stack_top(vm, &top) == 0);
    CHECK_NEAR(top, 3.0, 1e-12);
    CHECK(run_text(vm, "POP\nHALT\n") == 0);
    int reinforced = 0;
    for (int i = 0; i < 20; ++i) {
        snprintf(prog, sizeof(prog), "MEM_RECALL \"item%02d\"\nHALT\n", i);
        CHECK(run_text(vm, prog) == 0);
        double score = 0.0;
        CHECK(vm_stack_top(vm, &score) == 0);
        CHECK(run_text(vm, "POP\nHALT\n") == 0);
        if (score > 0.5) {
            reinforced++;
            CHECK_NEAR(score, 0.55, 1e-12);
        } else {
            CHECK_NEAR(score, 0.5, 1e-12);
        }
    }
    CHECK(reinforced == 3);

    /* Procedencia: v1 alice (sin padre), v2 bob (padre = hash v1),
     * v3 con padre explicito. */
    char hash[64];
    char parent[64];
    char author[128];
    int version = 0;
    CHECK(vm_script_save_ex(vm, "prov", "body-v1", "alice", NULL) == 0);
    CHECK(vm_script_info(vm, "prov", &version, hash, sizeof(hash),
                         parent, sizeof(parent), author, sizeof(author)) == 0);
    CHECK(version == 1);
    CHECK(strcmp(author, "alice") == 0);
    CHECK(parent[0] == '\0');
    char hash_v1[64];
    snprintf(hash_v1, sizeof(hash_v1), "%s", hash);
    CHECK(vm_script_save_ex(vm, "prov", "body-v2", "bob", NULL) == 0);
    CHECK(vm_script_info(vm, "prov", &version, hash, sizeof(hash),
                         parent, sizeof(parent), author, sizeof(author)) == 0);
    CHECK(version == 2);
    CHECK(strcmp(author, "bob") == 0);
    CHECK(strcmp(parent, hash_v1) == 0);
    CHECK(strcmp(hash, hash_v1) != 0);
    CHECK(vm_script_save_ex(vm, "prov", "body-v3", "carol", "deadbeef") == 0);
    CHECK(vm_script_info(vm, "prov", &version, hash, sizeof(hash),
                         parent, sizeof(parent), author, sizeof(author)) == 0);
    CHECK(version == 3);
    CHECK(strcmp(parent, "deadbeef") == 0);

    /* Snapshot de AdEx: el conteo persiste tras recargar en otra VM. */
    CHECK(run_text(vm,
        "PUSH_CONST 250\nPUSH_CONST 20\nPUSH_CONST -70\n"
        "PUSH_CONST -50\nPUSH_CONST -60\nPUSH_CONST 100\n"
        "PUSH_CONST 2\nPUSH_CONST 30\nPUSH_CONST 2\nPUSH_CONST 60\n"
        "NEW_NEURON_ADEX\nPOP\n"
        "PUSH_CONST 1000\nTICK\n"
        "SNAPSHOT_SAVE \"adex1\"\nHALT\n") == 0);
    vm_destroy(vm);

    Vm *vm2 = vm_create(tmpl);
    CHECK(vm2 != NULL);
    if (vm2 == NULL) {
        unlink(tmpl);
        return;
    }
    CHECK(run_text(vm2,
        "SNAPSHOT_LOAD \"adex1\"\nPUSH_CONST 0\nSPIKES\nHALT\n") == 0);
    CHECK(vm_stack_top(vm2, &top) == 0);
    CHECK_NEAR(top, 2.0, 1e-12);
    vm_destroy(vm2);
    unlink(tmpl);
}

static void test_vm_registry_and_indexed_hybrid(void)
{
    char tmpl[] = "/tmp/soma_vm_registry_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0);
    if (fd < 0) return;
    close(fd);
    unlink(tmpl);

    Vm *vm = vm_create(tmpl);
    CHECK(vm != NULL);
    if (vm == NULL) return;

    /* Indice FTS5 poblado por triggers al almacenar. */
    CHECK(run_text(vm, "PUSH_CONST 0.9\nMEM_STORE \"gato negro\"\nHALT\n") == 0);
    CHECK(run_text(vm, "PUSH_CONST 0.8\nMEM_STORE \"gatos negros\"\nHALT\n") == 0);
    CHECK(run_text(vm, "PUSH_CONST 0.7\nMEM_STORE \"perro blanco\"\nHALT\n") == 0);
    CHECK(run_text(vm, "PUSH_CONST 0.6\nMEM_STORE \"pez rojo\"\nHALT\n") == 0);
    CHECK(query_count(tmpl, "SELECT COUNT(*) FROM engrams_fts;") == 4);
    CHECK(query_count(tmpl, "SELECT COUNT(*) FROM engram_dims;") > 0);

    /* Hibrida indexada: "gato" con prefijo encuentra gato y gatos. */
    CHECK(run_text(vm, "MEM_RECALL_HYBRID \"gato\" 2\nHALT\n") == 0);
    double top = 0.0;
    CHECK(vm_stack_top(vm, &top) == 0);
    CHECK(top >= 2.0);
    CHECK(run_text(vm, "POP\nHALT\n") == 0);

    /* El trigger de borrado mantiene el indice (pez rojo = id 4). */
    CHECK(run_text(vm, "PUSH_CONST 4\nMEM_FORGET_ID\nHALT\n") == 0);
    CHECK(run_text(vm, "POP\nHALT\n") == 0);
    CHECK(query_count(tmpl, "SELECT COUNT(*) FROM engrams_fts;") == 3);
    /* vec0 (si la extension cargo): 4 almacenados - 1 olvidado = 3. */
    {
        long vc = query_count_soft(tmpl,
                                   "SELECT COUNT(*) FROM engram_vec;");
        if (vc >= 0) CHECK(vc == 3);
    }

    /* Snapshot NMDA: registro del Apendice B poblado en la misma tx. */
    CHECK(run_text(vm,
        "PUSH_CONST 250\nNEW_NEURON\nPOP\n"
        "PUSH_CONST 0\nNEW_NEURON\nPOP\n"
        "PUSH_CONST 0\nPUSH_CONST 1\nPUSH_CONST 50\nPUSH_CONST 5\n"
        "PUSH_CONST 50\nPUSH_CONST 100\nPUSH_CONST 0\n"
        "NEW_SYNAPSE_NMDA_REV\n"
        "PUSH_CONST 1000\nTICK\n"
        "PUSH_CONST 1\nSPIKES\nHALT\n") == 0);
    double persisted_post = 0.0;
    CHECK(vm_stack_top(vm, &persisted_post) == 0);
    CHECK(persisted_post > 0.0);
    CHECK(run_text(vm, "POP\nSNAPSHOT_SAVE \"pair1\"\nHALT\n") == 0);

    VmRegistryInfo info;
    CHECK(vm_registry_info(vm, "pair1", &info) == 0);
    CHECK(info.bodies == 1);
    CHECK(info.layers == 1);
    CHECK(info.neurons == 2);
    CHECK(info.synapses == 1);
    CHECK(info.joined_synapses == 1);
    CHECK(info.plasticity_rules == 1);
    CHECK(info.metrics >= 3);
    long audit_before = info.audit_log;
    CHECK(audit_before >= 1);

    /* El flag NMDA persiste en el snapshot (consulta directa). */
    CHECK(query_count(tmpl,
        "SELECT nmda FROM snapshot_synapses WHERE brain='pair1';") == 1);

    /* Guardar un script audita (append-only). */
    CHECK(vm_script_save_ex(vm, "aud1", "PUSH_CONST 1\nHALT\n",
                            "alice", NULL) == 0);
    CHECK(vm_registry_info(vm, "pair1", &info) == 0);
    CHECK(info.audit_log == audit_before + 1);

    vm_destroy(vm);

    /* El registro persiste al reabrir; cargar y seguir piensa. */
    Vm *vm2 = vm_create(tmpl);
    CHECK(vm2 != NULL);
    if (vm2 == NULL) {
        unlink(tmpl);
        return;
    }
    CHECK(vm_registry_info(vm2, "pair1", &info) == 0);
    CHECK(info.neurons == 2);
    CHECK(info.joined_synapses == 1);
    CHECK(run_text(vm2,
        "SNAPSHOT_LOAD \"pair1\"\nPUSH_CONST 1\nSPIKES\nHALT\n") == 0);
    CHECK(vm_stack_top(vm2, &top) == 0);
    CHECK_NEAR(top, persisted_post, 1e-12);
    CHECK(run_text(vm2,
        "POP\nPUSH_CONST 1000\nTICK\nPUSH_CONST 1\nSPIKES\nHALT\n") == 0);
    CHECK(vm_stack_top(vm2, &top) == 0);
    CHECK(top > persisted_post);
    vm_destroy(vm2);
    unlink(tmpl);
}

static void test_vm_collections_globals_ops(void)
{
    /* Aritmetica ampliada y comparaciones/logica. */
    {
        Vm *vm = vm_create(NULL);
        CHECK(vm != NULL);
        if (vm == NULL) return;
        double top = 0.0;
        CHECK(run_text(vm, "PUSH_CONST 7\nPUSH_CONST 3\nMOD\nHALT\n") == 0);
        CHECK(vm_stack_top(vm, &top) == 0);
        CHECK_NEAR(top, 1.0, 1e-12);
        CHECK(run_text(vm, "POP\nPUSH_CONST 5\nNEG\nHALT\n") == 0);
        CHECK(vm_stack_top(vm, &top) == 0);
        CHECK_NEAR(top, -5.0, 1e-12);
        CHECK(run_text(vm, "POP\nPUSH_CONST 2\nPUSH_CONST 10\nPOW\nHALT\n") == 0);
        CHECK(vm_stack_top(vm, &top) == 0);
        CHECK_NEAR(top, 1024.0, 1e-9);
        CHECK(run_text(vm, "POP\nPUSH_CONST 2\nPUSH_CONST 3\nLT\nHALT\n") == 0);
        CHECK(vm_stack_top(vm, &top) == 0);
        CHECK_NEAR(top, 1.0, 1e-12);
        CHECK(run_text(vm,
            "POP\nPUSH_CONST 3\nPUSH_CONST 3\nGE\nPUSH_CONST 1\nNOT\nAND\n"
            "HALT\n") == 0);
        CHECK(vm_stack_top(vm, &top) == 0);
        CHECK_NEAR(top, 0.0, 1e-12);
        CHECK(run_text(vm, "POP\nPUSH_CONST 4\nPUSH_CONST 4\nNE\nHALT\n") == 0);
        CHECK(vm_stack_top(vm, &top) == 0);
        CHECK_NEAR(top, 0.0, 1e-12);
        vm_destroy(vm);

        Vm *bad = vm_create(NULL);
        CHECK(bad != NULL);
        if (bad != NULL) {
            CHECK(run_text(bad, "PUSH_CONST 1\nPUSH_CONST 0\nMOD\nHALT\n") == -1);
            vm_destroy(bad);
        }
    }

    /* Vector: construir, indexar, mutar, longitud; dict: idem con claves. */
    {
        Vm *vm = vm_create(NULL);
        CHECK(vm != NULL);
        if (vm == NULL) return;
        double top = 0.0;
        CHECK(run_text(vm,
            "PUSH_CONST 10\nPUSH_CONST 20\nPUSH_CONST 30\nPUSH_CONST 40\n"
            "BUILD_VECTOR 4\nSTORE_GLOBAL \"v\"\n"
            "LOAD_GLOBAL \"v\"\nPUSH_CONST 2\nINDEX\nHALT\n") == 0);
        CHECK(vm_stack_top(vm, &top) == 0);
        CHECK_NEAR(top, 30.0, 1e-12);
        CHECK(run_text(vm,
            "POP\nLOAD_GLOBAL \"v\"\nPUSH_CONST 1\nPUSH_CONST 99\n"
            "SET_INDEX\nPOP\n"
            "LOAD_GLOBAL \"v\"\nPUSH_CONST 1\nINDEX\nHALT\n") == 0);
        CHECK(vm_stack_top(vm, &top) == 0);
        CHECK_NEAR(top, 99.0, 1e-12);
        CHECK(run_text(vm,
            "POP\nLOAD_GLOBAL \"v\"\nCOLLECTION_LEN\nHALT\n") == 0);
        CHECK(vm_stack_top(vm, &top) == 0);
        CHECK_NEAR(top, 4.0, 1e-12);
        /* SET_INDEX en idx == len anade. */
        CHECK(run_text(vm,
            "POP\nLOAD_GLOBAL \"v\"\nPUSH_CONST 4\nPUSH_CONST 50\n"
            "SET_INDEX\nPOP\nLOAD_GLOBAL \"v\"\nCOLLECTION_LEN\nHALT\n") == 0);
        CHECK(vm_stack_top(vm, &top) == 0);
        CHECK_NEAR(top, 5.0, 1e-12);

        CHECK(run_text(vm,
            "POP\nPUSH_CONST 1\nPUSH_CONST 100\nPUSH_CONST 2\n"
            "PUSH_CONST 200\nBUILD_DICT 2\nSTORE_GLOBAL \"d\"\n"
            "LOAD_GLOBAL \"d\"\nPUSH_CONST 2\nINDEX\nHALT\n") == 0);
        CHECK(vm_stack_top(vm, &top) == 0);
        CHECK_NEAR(top, 200.0, 1e-12);
        CHECK(run_text(vm,
            "POP\nLOAD_GLOBAL \"d\"\nPUSH_CONST 2\nPUSH_CONST 250\n"
            "SET_INDEX\nPOP\n"
            "LOAD_GLOBAL \"d\"\nPUSH_CONST 3\nPUSH_CONST 300\n"
            "SET_INDEX\nPOP\n"
            "LOAD_GLOBAL \"d\"\nPUSH_CONST 2\nINDEX\nHALT\n") == 0);
        CHECK(vm_stack_top(vm, &top) == 0);
        CHECK_NEAR(top, 250.0, 1e-12);
        CHECK(run_text(vm,
            "POP\nLOAD_GLOBAL \"d\"\nCOLLECTION_LEN\nHALT\n") == 0);
        CHECK(vm_stack_top(vm, &top) == 0);
        CHECK_NEAR(top, 3.0, 1e-12);
        vm_destroy(vm);

        /* Errores: indice fuera de rango, clave ausente, global ausente. */
        Vm *bad = vm_create(NULL);
        CHECK(bad != NULL);
        if (bad != NULL) {
            CHECK(run_text(bad,
                "PUSH_CONST 1\nBUILD_VECTOR 1\nPUSH_CONST 5\nINDEX\n"
                "HALT\n") == -1);
            vm_destroy(bad);
        }
        bad = vm_create(NULL);
        CHECK(bad != NULL);
        if (bad != NULL) {
            CHECK(run_text(bad,
                "PUSH_CONST 1\nPUSH_CONST 10\nBUILD_DICT 1\n"
                "PUSH_CONST 9\nINDEX\nHALT\n") == -1);
            vm_destroy(bad);
        }
        bad = vm_create(NULL);
        CHECK(bad != NULL);
        if (bad != NULL) {
            CHECK(run_text(bad, "LOAD_GLOBAL \"nada\"\nHALT\n") == -1);
            vm_destroy(bad);
        }
    }
}

static void test_vm_voltage_record_tick(void)
{
    Vm *vm = vm_create(NULL);
    CHECK(vm != NULL);
    if (vm == NULL) return;
    /* RECORD_TICK imprime la traza (1000 pasos); SPIKES sigue contando. */
    CHECK(run_text(vm,
        "PUSH_CONST 250\nNEW_NEURON\nPOP\n"
        "PUSH_CONST 1000\nPUSH_CONST 0\nRECORD_TICK\n"
        "PUSH_CONST 0\nSPIKES\nHALT\n") == 0);
    double top = 0.0;
    CHECK(vm_stack_top(vm, &top) == 0);
    CHECK_NEAR(top, 4.0, 1e-12);
    /* VOLTAGE tras el tick: cargando hacia el umbral desde el reset. */
    CHECK(run_text(vm, "POP\nPUSH_CONST 0\nVOLTAGE\nHALT\n") == 0);
    CHECK(vm_stack_top(vm, &top) == 0);
    CHECK(top > -70.0 && top < -55.0);
    vm_destroy(vm);

    Vm *bad = vm_create(NULL);
    CHECK(bad != NULL);
    if (bad != NULL) {
        CHECK(run_text(bad, "PUSH_CONST 5\nVOLTAGE\nHALT\n") == -1);
        vm_destroy(bad);
    }
}

static void test_vm_call_locals_builtins(void)
{
    /* CALL/RETURN + locales por frame: la subrutina anidada escribe su
     * slot 0 sin tocar el del llamante (42 sobrevive). */
    {
        Vm *vm = vm_create(NULL);
        CHECK(vm != NULL);
        if (vm == NULL) return;
        CHECK(run_text(vm,
            "PUSH_CONST 42\n"   /* 0 */
            "STORE 0\n"         /* 1 */
            "CALL 5\n"          /* 2 */
            "LOAD 0\n"          /* 3 */
            "HALT\n"            /* 4 */
            "CALL 7\n"          /* 5 */
            "RETURN\n"          /* 6 */
            "PUSH_CONST 7\n"    /* 7 */
            "STORE 0\n"         /* 8 */
            "RETURN\n") == 0);  /* 9 */
        double top = 0.0;
        CHECK(vm_stack_top(vm, &top) == 0);
        CHECK_NEAR(top, 42.0, 1e-12);
        vm_destroy(vm);

        Vm *bad = vm_create(NULL);
        CHECK(bad != NULL);
        if (bad != NULL) {
            CHECK(run_text(bad, "RETURN\nHALT\n") == -1);
            vm_destroy(bad);
        }
        bad = vm_create(NULL);
        CHECK(bad != NULL);
        if (bad != NULL) {
            /* Recursión sin condición: la profundidad 64 frena. */
            CHECK(run_text(bad, "CALL 0\nHALT\n") == -1);
            vm_destroy(bad);
        }
        /* Profundidad máxima exacta, con locales en todos los marcos
         * (el último caía fuera de vm->locals; lo delata UBSan). Cada
         * nivel suma su local 31 tras volver: 64+63+...+1 = 2080. */
        Vm *deep = vm_create(NULL);
        CHECK(deep != NULL);
        if (deep != NULL) {
            CHECK(run_text(deep,
                "PUSH_CONST 64\n"      /* 0 */
                "CALL 3\n"             /* 1 */
                "HALT\n"               /* 2 */
                "STORE 31\n"           /* 3: f(n) */
                "LOAD 31\n"            /* 4 */
                "PUSH_CONST 1\n"       /* 5 */
                "SUB\n"                /* 6 */
                "DUP\n"                /* 7 */
                "JUMP_IF_FALSE 10\n"   /* 8 */
                "CALL 3\n"             /* 9 */
                "LOAD 31\n"            /* 10 */
                "ADD\n"                /* 11 */
                "RETURN\n") == 0);     /* 12 */
            double sum = 0.0;
            CHECK(vm_stack_top(deep, &sum) == 0);
            CHECK_NEAR(sum, 2080.0, 1e-12);
            vm_destroy(deep);
        }
    }

    /* Marca #@linea:columna: situa el error; sin ella (o con un
     * comentario normal) la posicion es desconocida. */
    {
        Vm *vm = vm_create(NULL);
        CHECK(vm != NULL);
        if (vm == NULL) return;
        int line = 0;
        int column = 0;
        CHECK(run_text(vm,
            "PUSH_CONST 1 #@3:5\nPUSH_CONST 0\nDIV #@7:12\nHALT\n") == -1);
        CHECK(vm_error_position(vm, &line, &column) == 1);
        CHECK(line == 7 && column == 12);
        CHECK(run_text(vm,
            "PUSH_CONST 1 #@3:5\nPUSH_CONST 0\nDIV # @7:12\nHALT\n") == -1);
        CHECK(vm_error_position(vm, &line, &column) == 0);
        vm_destroy(vm);
    }

    /* LOOP: el cuerpo corre exactamente `contador` veces y lo consume. */
    {
        Vm *vm = vm_create(NULL);
        CHECK(vm != NULL);
        if (vm == NULL) return;
        CHECK(run_text(vm,
            "PUSH_CONST 3\n"
            "PUSH_CONST 42\nPRINT\n"
            "LOOP 1\n"
            "HALT\n") == 0);
        double top = 0.0;
        CHECK(vm_stack_top(vm, &top) == -1); /* contador consumido */
        vm_destroy(vm);
    }

    /* READ_LAYER = tamano de la capa del modelo; SET_PARAM/ACT fijan
     * entradas y umbral en vivo. */
    {
        Vm *vm = vm_create(NULL);
        CHECK(vm != NULL);
        if (vm == NULL) return;
        double top = 0.0;
        CHECK(run_text(vm,
            "PUSH_CONST 250\nNEW_NEURON\nPOP\n"
            "PUSH_CONST 250\nNEW_NEURON\nPOP\n"
            "PUSH_CONST -70\nPUSH_CONST 0.02\nPUSH_CONST 0.2\n"
            "PUSH_CONST -65\nPUSH_CONST 8\nPUSH_CONST 10\n"
            "NEW_NEURON_IZH\nPOP\n"
            "PUSH_CONST 0\nREAD_LAYER\nHALT\n") == 0);
        CHECK(vm_stack_top(vm, &top) == 0);
        CHECK_NEAR(top, 2.0, 1e-12); /* capa LIF = 2 (la Izh va sola) */
        /* Apagar la neurona 0 con SET_PARAM i_ext=0: 0 spikes en 100 ms. */
        CHECK(run_text(vm,
            "POP\nPUSH_CONST 0\nPUSH_CONST 0\nPUSH_CONST 0\nSET_PARAM\nPOP\n"
            "PUSH_CONST 1000\nTICK\nPUSH_CONST 0\nSPIKES\nHALT\n") == 0);
        CHECK(vm_stack_top(vm, &top) == 0);
        CHECK_NEAR(top, 0.0, 1e-12);
        /* ACT fija (no suma): actuar sobre la 1 con 0 la apaga; su
         * conteo queda en los 4 spikes del tick anterior (acumulativo). */
        CHECK(run_text(vm,
            "POP\nPUSH_CONST 1\nPUSH_CONST 0\nACT\nPOP\n"
            "PUSH_CONST 1000\nTICK\nPUSH_CONST 0\nSPIKES\n"
            "PUSH_CONST 1\nSPIKES\nHALT\n") == 0);
        CHECK(vm_stack_top(vm, &top) == 0);
        CHECK_NEAR(top, 4.0, 1e-12);
        /* SET_PARAM no soportado: tau_m en Izhikevich (idx 2). */
        CHECK(run_text(vm,
            "POP\nPUSH_CONST 2\nPUSH_CONST 2\nPUSH_CONST 20\nSET_PARAM\n"
            "HALT\n") == -1);
        vm_destroy(vm);
    }

    /* NATIVE_CALL: registro 0..7 (sqrt/min/max aqui; desconocida falla). */
    {
        Vm *vm = vm_create(NULL);
        CHECK(vm != NULL);
        if (vm == NULL) return;
        double top = 0.0;
        CHECK(run_text(vm,
            "PUSH_CONST 9\nNATIVE_CALL 2 1\nHALT\n") == 0);
        CHECK(vm_stack_top(vm, &top) == 0);
        CHECK_NEAR(top, 3.0, 1e-12);
        CHECK(run_text(vm,
            "POP\nPUSH_CONST 3\nPUSH_CONST 7\nNATIVE_CALL 6 2\nHALT\n") == 0);
        CHECK(vm_stack_top(vm, &top) == 0);
        CHECK_NEAR(top, 3.0, 1e-12);
        CHECK(run_text(vm,
            "POP\nPUSH_CONST 3\nPUSH_CONST 7\nNATIVE_CALL 7 2\nHALT\n") == 0);
        CHECK(vm_stack_top(vm, &top) == 0);
        CHECK_NEAR(top, 7.0, 1e-12);
        vm_destroy(vm);

        Vm *bad = vm_create(NULL);
        CHECK(bad != NULL);
        if (bad != NULL) {
            CHECK(run_text(bad,
                "PUSH_CONST 1\nNATIVE_CALL 99 1\nHALT\n") == -1);
            vm_destroy(bad);
        }
    }

    /* TRACE no detiene; BREAK detiene con exito sin ejecutar el resto. */
    {
        Vm *vm = vm_create(NULL);
        CHECK(vm != NULL);
        if (vm == NULL) return;
        CHECK(run_text(vm,
            "TRACE 1\nPUSH_CONST 1\nPOP\nTRACE 0\nHALT\n") == 0);
        CHECK(run_text(vm,
            "PUSH_CONST 1\nPRINT\nBREAK\nPUSH_CONST 2\nPRINT\nHALT\n") == 0);
        double top = 0.0;
        CHECK(vm_stack_top(vm, &top) == -1); /* el 2 nunca se imprimio */
        vm_destroy(vm);
    }
}

static void test_vm_engram_metadata(void)
{
    char tmpl[] = "/tmp/soma_vm_meta_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0);
    if (fd < 0) return;
    close(fd);
    unlink(tmpl);

    Vm *vm = vm_create(tmpl);
    CHECK(vm != NULL);
    if (vm == NULL) return;

    /* Con sesion abierta: brain_id/procedencia del cuerpo, tipo dado. */
    CHECK(run_text(vm, "SESSION_OPEN \"cuerpo1\"\nHALT\n") == 0);
    CHECK(run_text(vm,
        "PUSH_CONST 0.9\nMEM_STORE \"uno\" 2\nHALT\n") == 0);
    CHECK(run_text(vm, "SESSION_CLOSE\nHALT\n") == 0);
    /* Sin sesion: defecto episodica/default, sin procedencia. */
    CHECK(run_text(vm,
        "PUSH_CONST 0.5\nMEM_STORE \"dos\"\nHALT\n") == 0);
    CHECK(query_count(tmpl,
        "SELECT COUNT(*) FROM engrams WHERE tipo='procedimental'"
        " AND brain_id='cuerpo1';") == 1);
    CHECK(query_count(tmpl,
        "SELECT COUNT(*) FROM engrams WHERE tipo='episodica'"
        " AND brain_id='default' AND procedencia IS NULL;") == 1);
    CHECK(query_count(tmpl,
        "SELECT COUNT(*) FROM engrams WHERE procedencia LIKE 'session:%';")
        == 1);

    /* Tipo fuera de rango: error, no crash. */
    CHECK(run_text(vm,
        "PUSH_CONST 0.5\nMEM_STORE \"mal\" 9\nHALT\n") == -1);

    /* Cada cuerpo solo ve sus recuerdos: sin sesion (cuerpo default) no
     * encuentra "uno", que es de cuerpo1. */
    {
        double top = 0.0;
        CHECK(run_text(vm, "MEM_RECALL \"uno\"\nHALT\n") == 0);
        CHECK(vm_stack_top(vm, &top) == 0);
        CHECK_NEAR(top, -1.0, 1e-12);
        CHECK(run_text(vm, "POP\nHALT\n") == 0);
    }
    /* Cada recuperacion incrementa veces_acceso. */
    CHECK(run_text(vm, "SESSION_OPEN \"cuerpo1\"\nHALT\n") == 0);
    CHECK(run_text(vm, "MEM_RECALL \"uno\"\nHALT\n") == 0);
    CHECK(run_text(vm, "POP\nMEM_RECALL \"uno\"\nHALT\n") == 0);
    CHECK(run_text(vm, "POP\nSESSION_CLOSE\nHALT\n") == 0);
    CHECK(query_count(tmpl,
        "SELECT COUNT(*) FROM engrams WHERE contenido='uno'"
        " AND veces_acceso>=2;") == 1);
    /* Alias literales del Apendice B (columnas generadas). */
    CHECK(query_count(tmpl,
        "SELECT COUNT(*) FROM engrams WHERE contenido='uno';") == 1);
    CHECK(query_count(tmpl,
        "SELECT COUNT(*) FROM engrams WHERE saliencia>0.8;") == 1);
    CHECK(query_count(tmpl,
        "SELECT COUNT(*) FROM sessions WHERE brain_id='cuerpo1'"
        " AND estado='cerrada';") == 2);
    CHECK(query_count(tmpl,
        "SELECT COUNT(*) FROM sessions WHERE id='1';") == 1);
    vm_destroy(vm);
    unlink(tmpl);
}

static void test_vm_literal_migration(void)
{
    char tmpl[] = "/tmp/soma_vm_literal_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0);
    if (fd < 0) return;
    close(fd);
    unlink(tmpl);

    /* BD del corte anterior: brains(name)/sessions(brain,closed)/
     * engrams(text,score), sin tablas hijas del registro. */
    sqlite3 *db = NULL;
    CHECK(sqlite3_open(tmpl, &db) == 0);
    if (db == NULL) return;
    char *err = NULL;
    int rc = sqlite3_exec(db,
        "CREATE TABLE brains(name TEXT PRIMARY KEY,"
        " created_ms REAL NOT NULL, version INTEGER DEFAULT 0);"
        "INSERT INTO brains VALUES('viejo', 123.0, 3);"
        "CREATE TABLE sessions(id INTEGER PRIMARY KEY,"
        " brain TEXT NOT NULL, version INTEGER NOT NULL,"
        " opened_ms REAL NOT NULL,"
        " closed INTEGER NOT NULL DEFAULT 0);"
        "INSERT INTO sessions VALUES(7, 'viejo', 3, 100.0, 0);"
        "CREATE TABLE engrams(id INTEGER PRIMARY KEY,"
        " text TEXT NOT NULL, score REAL NOT NULL);"
        "INSERT INTO engrams VALUES(1, 'hola viejo', 0.8);",
        NULL, NULL, &err);
    CHECK(rc == 0);
    sqlite3_close(db);

    /* Al abrir, la VM migra a la forma fisica literal. */
    Vm *vm = vm_create(tmpl);
    CHECK(vm != NULL);
    if (vm == NULL) {
        unlink(tmpl);
        return;
    }
    CHECK(query_count(tmpl,
        "SELECT COUNT(*) FROM brains WHERE id='viejo' AND version=3"
        " AND dim_embedding=64;") == 1);
    CHECK(query_count(tmpl,
        "SELECT COUNT(*) FROM sessions WHERE id='7'"
        " AND brain_id='viejo' AND estado='abierta'"
        " AND version_inicio=3;") == 1);
    CHECK(query_count(tmpl,
        "SELECT COUNT(*) FROM engrams WHERE contenido='hola viejo'"
        " AND saliencia>0.7;") == 1);
    /* La sesion migrada sigue abierta: reabrir el cuerpo conflicta. */
    CHECK(run_text(vm, "SESSION_OPEN \"viejo\"\nHALT\n") == -1);
    /* El engrama migrado es recuperable (vector de backfill). */
    CHECK(run_text(vm, "MEM_RECALL \"hola\"\nHALT\n") == 0);
    double top = 0.0;
    CHECK(vm_stack_top(vm, &top) == 0);
    CHECK_NEAR(top, 0.8, 1e-12);
    vm_destroy(vm);
    unlink(tmpl);
}

static void test_vm_prototype_tables_migration(void)
{
    char tmpl[] = "/tmp/soma_vm_prototype_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0);
    if (fd < 0) return;
    close(fd);
    unlink(tmpl);

    /* BD con las tablas del prototipo (scripts/recalls viejos y ts
     * REAL en metrics/audit_log/consolidations). */
    sqlite3 *db = NULL;
    CHECK(sqlite3_open(tmpl, &db) == 0);
    if (db == NULL) return;
    char *err = NULL;
    int rc = sqlite3_exec(db,
        "CREATE TABLE engrams(id INTEGER PRIMARY KEY,"
        " text TEXT NOT NULL, score REAL NOT NULL);"
        "INSERT INTO engrams VALUES(1, 'hola viejo', 0.8);"
        "CREATE TABLE scripts(id INTEGER PRIMARY KEY,"
        " name TEXT NOT NULL UNIQUE, body TEXT NOT NULL,"
        " created_ms REAL NOT NULL, hash TEXT,"
        " version INTEGER DEFAULT 1, parent_hash TEXT, author TEXT);"
        "INSERT INTO scripts VALUES(1,'demo1','PUSH_CONST 42',100.0,"
        " 'abc',1,'par','alice');"
        "CREATE TABLE script_versions(id INTEGER PRIMARY KEY,"
        " name TEXT NOT NULL, version INTEGER NOT NULL,"
        " body TEXT NOT NULL, hash TEXT NOT NULL,"
        " created_ms REAL NOT NULL, parent_hash TEXT, author TEXT);"
        "INSERT INTO script_versions VALUES(1,'demo1',1,"
        "'PUSH_CONST 42','abc',100.0,'par','alice');"
        "CREATE TABLE recalls(id INTEGER PRIMARY KEY,"
        " engram_id INTEGER, query TEXT NOT NULL,"
        " score REAL NOT NULL, at_ms REAL NOT NULL);"
        "INSERT INTO recalls VALUES(1,1,'hola',0.9,50.0);"
        "CREATE TABLE consolidations(id INTEGER PRIMARY KEY,"
        " ran_at_ms REAL NOT NULL, merged INTEGER NOT NULL,"
        " forgotten INTEGER NOT NULL, replayed INTEGER);"
        "INSERT INTO consolidations VALUES(1,10.0,2,1,0);"
        "CREATE TABLE metrics(id INTEGER PRIMARY KEY,"
        " session_id INTEGER, nombre TEXT NOT NULL,"
        " valor REAL NOT NULL, unidad TEXT, ts REAL NOT NULL);"
        "INSERT INTO metrics VALUES(1,NULL,'x',1.0,'u',10.0);"
        "CREATE TABLE audit_log(id INTEGER PRIMARY KEY,"
        " ts REAL NOT NULL, session_id INTEGER,"
        " actor TEXT NOT NULL, accion TEXT NOT NULL,"
        " objeto TEXT, detalle_json TEXT NOT NULL DEFAULT '{}');"
        "INSERT INTO audit_log VALUES(1,10.0,NULL,'vm','old',NULL,'{}');",
        NULL, NULL, &err);
    CHECK(rc == 0);
    sqlite3_close(db);

    Vm *vm = vm_create(tmpl);
    CHECK(vm != NULL);
    if (vm == NULL) {
        unlink(tmpl);
        return;
    }
    CHECK(query_count(tmpl,
        "SELECT COUNT(*) FROM scripts WHERE nombre='demo1'"
        " AND brain_id='default';") == 1);
    CHECK(query_count(tmpl,
        "SELECT COUNT(*) FROM script_versions WHERE procedencia='alice'"
        " AND fuente LIKE '%42%' AND typeof(creado_en)='text';") == 1);
    CHECK(query_count(tmpl,
        "SELECT COUNT(*) FROM recalls WHERE consulta='hola'"
        " AND elegidos_json='[1]' AND typeof(ts)='text';") == 1);
    CHECK(query_count(tmpl,
        "SELECT COUNT(*) FROM consolidations"
        " WHERE typeof(ts)='text' AND fusiones=2;") == 1);
    CHECK(query_count(tmpl,
        "SELECT COUNT(*) FROM metrics WHERE typeof(ts)='text';") == 1);
    CHECK(query_count(tmpl,
        "SELECT COUNT(*) FROM audit_log WHERE typeof(ts)='text';") >= 1);
    /* El script migrado sigue ejecutable por nombre. */
    {
        char buf[4096];
        CHECK(vm_run_script_sandboxed(tmpl, "demo1", 5.0,
                                      buf, sizeof(buf)) == 0);
    }
    /* Y una recuperacion nueva escribe recalls literal. */
    CHECK(run_text(vm, "MEM_RECALL \"hola\"\nHALT\n") == 0);
    double top = 0.0;
    CHECK(vm_stack_top(vm, &top) == 0);
    CHECK_NEAR(top, 0.8, 1e-12);
    CHECK(query_count(tmpl,
        "SELECT COUNT(*) FROM recalls WHERE consulta='hola'"
        " AND elegidos_json='[1]';") == 2);
    vm_destroy(vm);
    unlink(tmpl);
}

int main(void)
{
    test_arithmetic();
    test_flow_control();
    test_vm_synapse();
    test_neuron_tick();
    test_memory_persists();
    test_forget_consolidate_and_scripts();
    test_snapshot_session_tx_list();
    test_snapshot_keeps_synapse_numbers();
    test_vm_v2_ops();
    test_hybrid_replay_optimistic();
    test_vm_new_models_and_dt();
    test_vm_plasticity_homeo_pruning();
    test_vm_sampled_replay_provenance_snapshot();
    test_vm_registry_and_indexed_hybrid();
    test_vm_collections_globals_ops();
    test_vm_voltage_record_tick();
    test_vm_call_locals_builtins();
    test_vm_engram_metadata();
    test_vm_literal_migration();
    test_vm_prototype_tables_migration();
    test_vm_texts();
    test_vm_collections_values();
    test_bad_program();

    test_vm_triplet_quiet_traces_decay();
    test_vm_sessions_dont_block();
    if (failures != 0) {
        fprintf(stderr, "%d test(s) fallaron\n", failures);
        return 1;
    }
    printf("test_vm: todos los tests pasaron\n");
    return 0;
}
