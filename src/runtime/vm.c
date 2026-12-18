#define _POSIX_C_SOURCE 200809L /* strtok_r con -std=c11 estricto */

#include "vm.h"
#include "lexicon.h"
#include "voz.h"

#include "neuron.h"
#include "synapse.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

/*
 * SQLite sin paquete -dev en esta máquina: se declaran solo las funciones
 * usadas y se enlaza el soname runtime (`-l:libsqlite3.so.0` en el
 * Makefile). Con libsqlite3-dev bastaría `#include <sqlite3.h>` y `-lsqlite3`.
 */
typedef struct sqlite3 sqlite3;
typedef struct sqlite3_stmt sqlite3_stmt;
int sqlite3_open(const char *filename, sqlite3 **db);
int sqlite3_open_v2(const char *filename, sqlite3 **db, int flags,
                    const char *zVfs);
void sqlite3_free(void *p);
int sqlite3_changes(sqlite3 *db);
long long sqlite3_last_insert_rowid(sqlite3 *db);
long long sqlite3_column_int64(sqlite3_stmt *stmt, int col);
const char *sqlite3_column_text(sqlite3_stmt *stmt, int col);
#define VM_SQLITE_OPEN_READONLY 0x00000001
int sqlite3_close(sqlite3 *db);
int sqlite3_exec(sqlite3 *db, const char *sql,
                 int (*callback)(void *, int, char **, char **),
                 void *arg, char **errmsg);
int sqlite3_prepare_v2(sqlite3 *db, const char *sql, int nbyte,
                       sqlite3_stmt **stmt, const char **tail);
int sqlite3_bind_text(sqlite3_stmt *stmt, int idx, const char *text, int n,
                      void *destructor);
int sqlite3_bind_double(sqlite3_stmt *stmt, int idx, double value);
int sqlite3_bind_int64(sqlite3_stmt *stmt, int idx, long long value);
int sqlite3_bind_null(sqlite3_stmt *stmt, int idx);
int sqlite3_bind_blob(sqlite3_stmt *stmt, int idx, const void *data, int n,
                      void *destructor);
const void *sqlite3_column_blob(sqlite3_stmt *stmt, int col);
int sqlite3_column_bytes(sqlite3_stmt *stmt, int col);
int sqlite3_step(sqlite3_stmt *stmt);
int sqlite3_get_autocommit(sqlite3 *db);
int sqlite3_load_extension(sqlite3 *db, const char *zFile,
                           const char *zProc, char **pzErrMsg);
int sqlite3_finalize(sqlite3_stmt *stmt);
int sqlite3_reset(sqlite3_stmt *stmt);
double sqlite3_column_double(sqlite3_stmt *stmt, int col);
#define VM_SQLITE_OK 0
#define VM_SQLITE_ROW 100
#define VM_SQLITE_DONE 101
#define VM_SQLITE_TRANSIENT ((void *)-1)

/* Los arrays de neuronas y sinapsis crecen segun se crean; esto es solo el
 * tope (cada paso recorre todas). */
#define VM_MAX_NEURONS 100000
#define VM_MAX_SYNAPSES 1000000
#define VM_STACK_MAX 256
#define VM_PLASTICITY_REWARD 3
#define VM_ACTIVITY_TAU_MS 100.0
#define VM_SPROUT_MIN_ACTIVITY 0.01 /* unos 0.5 s sin disparar */
#define VM_INHIBITORY_REVERSAL -80.0 /* mV, como GABA-A */
#define VM_DT_MS 0.1
#define VM_MAX_NESTING 100 /* colecciones dentro de colecciones */
#define VM_MAX_GLOBALS 128
/* Limite por texto, y total vivo de textos y colecciones. */
#define VM_MAX_TEXT_LEN ((size_t)1 << 20)
#define VM_MAX_HEAP_BYTES ((size_t)64 << 20)
#define VM_HEAP_GC_MIN ((size_t)1 << 20)
#define VM_CALL_MAX_DEPTH 64
#define VM_LOCALS_PER_FRAME 32
/* +1: el marco principal (profundidad 0) tambien tiene locales. */
#define VM_MAX_LOCALS ((VM_CALL_MAX_DEPTH + 1) * VM_LOCALS_PER_FRAME)

/* Lista o diccionario (§4.7). En un diccionario, keys[i] -> vals[i] en orden
 * de insercion. */
typedef struct {
    int live;        /* 0 = hueco libre */
    int is_dict;
    int marked;
    long next_free;
    long next_marked;
    double *keys;    /* solo en diccionarios */
    double *vals;
    size_t len;
    size_t cap;
    unsigned *slots; /* indice hash, NULL si hay pocas claves */
    size_t n_slots;
} VmCollection;

typedef struct {
    long return_pc;
} VmFrame;

typedef struct {
    char *data;      /* NULL = hueco libre */
    size_t len;
    long next_free;
    int marked;
} VmText;

struct Vm {
    double stack[VM_STACK_MAX];
    int sp;
    LIF *neurons;
    Izhikevich *izh_neurons;
    AdEx *adex_neurons;
    HodgkinHuxley *hh_neurons;
    Multi2 *multi_neurons;
    int *neuron_kind;
    /* 0 = LIF, 1 = Izhikevich, 2 = AdEx, 3 = Hodgkin-Huxley, 4 = Multi2 */
    double *base_ext; /* i_ext propia (sin sinapsis) */
    double *base_dend_ext; /* i_dend propia (solo Multi2) */
    double *base_thresh; /* v_thresh base (homeostasis) */
    double *rate_est;    /* estimador EMA de tasa (Hz) */
    double *thresh_off;  /* offset homeostatico (mV) */
    double *post_act;    /* actividad post filtrada (BCM) */
    double *theta_arr;   /* umbral deslizante (BCM) */
    long *spike_counts;
    int n_neurons;
    size_t cap_neurons;
    ChemicalSynapse *synapses;
    Synapse *basics;
    int *syn_is_basic;
    int *syn_pre;
    int *syn_post;
    double *syn_decay_g;
    double *syn_decay_rise;
    double *syn_peak;
    unsigned char *syn_active; /* 0 = podada */
    int n_synapses;
    size_t cap_synapses;
    int n_dead;          /* sinapsis podadas, con el hueco reutilizable */
    double *i_syn;
    unsigned char *spiked;
    double *last_pre;
    double *last_post;
    double *last_isi;    /* ms entre los dos ultimos spikes; 0 = no hay */
    double *activity;    /* traza de spikes en el ultimo spike (brotar) */
    long session_id;
    int session_version;
    char *session_brain;
    /* Fuente de lo que se recuerda (fuente(), nativa 46): cada recordar
     * la guarda en engrams.quien. NULL = ninguna. */
    char *fuente;
    char *db_path;
    double dopamine;
    double dt_ms;
    int plasticity_mode; /* 0 pairwise, 1 triplet, 2 BCM, 3 recompensa */
    double *syn_rigid; /* 0 = aprende del todo, 1 = fija */
    double *syn_elig; /* trazas de elegibilidad (modo 3) */
    /* Modo 3, via rapida (vm_tick_reward): la traza se decae al usarla
     * (syn_elig vale en el paso syn_elig_tick), y solo se calculan las
     * sinapsis vivas (live) y las de las neuronas que disparan (adj_*). */
    long *syn_elig_tick;
    int *syn_live;       /* 1 si esta en live */
    int *live;
    int n_live;
    int *adj_out_start, *adj_out, *adj_in_start, *adj_in;
    long topo_gen;       /* sube al conectar, desconectar o cargar */
    long adj_gen;        /* topo_gen con el que se hicieron adj_* y live */
    int adj_n_syn, adj_n_neu; /* tamanos con los que se hicieron */
    int adj_fast;        /* 1 si la red admite la via rapida */
    int sin_atajo;       /* SOMA_VM_SIN_ATAJO: nunca la via rapida */
    double elig_tau_ms;
    unsigned long long user_rng; /* azar() del programa */
    double homeo_target_hz;
    double homeo_eta;
    double homeo_tau_ms;
    long prune_period_steps;
    double prune_w_threshold;
    long tick_count; /* pasos desde la creacion (para la poda) */
    unsigned long long replay_rng;
    VmCollection **colls;
    size_t n_colls;
    size_t cap_colls;
    long free_coll;      /* primer hueco libre, -1 si no hay */
    char *global_names[VM_MAX_GLOBALS];
    double global_values[VM_MAX_GLOBALS];
    int n_globals;
    int readonly;        /* BD en solo lectura: el hijo del sandbox */
    int vec0_loaded;
    Lexicon *lexicon;    /* se carga al primer MEM_RECALL_SIMILAR */
    /* Textos vivos; un valor los referencia por indice (vm_text_value). */
    VmText *texts;
    size_t n_texts;
    size_t cap_texts;
    long free_text;      /* primer hueco libre, -1 si no hay */
    size_t heap_bytes;
    size_t heap_gc_at;   /* al pasar de aqui se recolecta */
    VmFrame call_stack[VM_CALL_MAX_DEPTH];
    int call_depth;
    double locals[VM_MAX_LOCALS];
    int trace_enabled;
    int in_tx;
    double time_ms;
    sqlite3 *db;
    char error[128];
    int error_line; /* posicion .soma de la instruccion en curso */
    int error_column;
    const char *error_file; /* su modulo (apunta al programa) o NULL */
};

static int vm_fail(Vm *vm, const char *message)
{
    snprintf(vm->error, sizeof(vm->error), "%s", message);
    return -1;
}

/* Arrays con un elemento por neurona y por sinapsis. Uno nuevo debe estar
 * aqui ademas de en struct Vm. */
#define VM_NEURON_ARRAYS(X) \
    X(neurons) \
    X(izh_neurons) \
    X(adex_neurons) \
    X(hh_neurons) \
    X(multi_neurons) \
    X(neuron_kind) \
    X(base_ext) \
    X(base_dend_ext) \
    X(base_thresh) \
    X(rate_est) \
    X(thresh_off) \
    X(post_act) \
    X(theta_arr) \
    X(spike_counts) \
    X(i_syn) \
    X(spiked) \
    X(last_pre) \
    X(last_post) \
    X(activity) \
    X(last_isi)

#define VM_SYNAPSE_ARRAYS(X) \
    X(synapses) \
    X(basics) \
    X(syn_is_basic) \
    X(syn_pre) \
    X(syn_post) \
    X(syn_decay_g) \
    X(syn_decay_rise) \
    X(syn_peak) \
    X(syn_active) \
    X(syn_elig) \
    X(syn_elig_tick) \
    X(syn_live) \
    X(syn_rigid)

/* Amplia un array a `cap` elementos; los nuevos quedan a cero. */
static int vm_grow_array(void **array, size_t size, size_t old, size_t cap)
{
    char *grown = (char *)realloc(*array, cap * size);
    if (grown == NULL) return -1;
    memset(grown + old * size, 0, (cap - old) * size);
    *array = grown;
    return 0;
}

/* Sitio para `needed` neuronas. Puede mover los arrays: no conserves
 * punteros a sus elementos. */
static int vm_reserve_neurons(Vm *vm, size_t needed)
{
    size_t old = vm->cap_neurons;
    if (needed <= old) return 0;
    if (needed > VM_MAX_NEURONS) return vm_fail(vm, "demasiadas neuronas");
    size_t cap = (old == 0) ? 16 : old * 2;
    if (cap < needed) cap = needed;
#define X(field) \
    if (vm_grow_array((void **)&vm->field, sizeof(*vm->field), old, cap)) { \
        return vm_fail(vm, "sin memoria para neuronas"); \
    }
    VM_NEURON_ARRAYS(X)
#undef X
    vm->cap_neurons = cap;
    return 0;
}

static int vm_reserve_synapses(Vm *vm, size_t needed)
{
    size_t old = vm->cap_synapses;
    if (needed <= old) return 0;
    if (needed > VM_MAX_SYNAPSES) return vm_fail(vm, "demasiadas sinapsis");
    size_t cap = (old == 0) ? 32 : old * 2;
    if (cap < needed) cap = needed;
#define X(field) \
    if (vm_grow_array((void **)&vm->field, sizeof(*vm->field), old, cap)) { \
        return vm_fail(vm, "sin memoria para sinapsis"); \
    }
    VM_SYNAPSE_ARRAYS(X)
#undef X
    vm->cap_synapses = cap;
    return 0;
}

static void vm_free_network(Vm *vm)
{
#define X(field) free(vm->field);
    VM_NEURON_ARRAYS(X)
    VM_SYNAPSE_ARRAYS(X)
#undef X
    free(vm->live);
    free(vm->adj_out_start);
    free(vm->adj_out);
    free(vm->adj_in_start);
    free(vm->adj_in);
}

/* Voltaje actual de cualquier neurona (segun su modelo). */
static double vm_neuron_v(const Vm *vm, int idx)
{
    switch (vm->neuron_kind[idx]) {
    case 1: return vm->izh_neurons[idx].v;
    case 2: return vm->adex_neurons[idx].v;
    case 3: return vm->hh_neurons[idx].v;
    case 4: return vm->multi_neurons[idx].v_s;
    default: return vm->neurons[idx].v;
    }
}

/* xorshift64* propio (muestreo del replay): estado en la VM, sin libc rand. */
static double vm_random(unsigned long long *state)
{
    unsigned long long x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return (double)((x * 0x2545F4914F6CDD1DULL) >> 11) *
           (1.0 / 9007199254740992.0);
}

static double vm_rng_uniform(Vm *vm)
{
    return vm_random(&vm->replay_rng);
}

/* Estado a partir de un numero cualquiera (splitmix64; nunca 0). */
static void vm_seed(unsigned long long *state, double seed)
{
    unsigned long long x;
    seed += 0.0; /* -0 y 0 son la misma semilla */
    memcpy(&x, &seed, sizeof(x));
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x ^= x >> 31;
    *state = (x != 0) ? x : 1;
}

/* Deja el slot de neurona idx listo para un modelo nuevo: contadores,
 * dinamica (homeostasis/BCM) y corrientes base a cero. */
static void vm_reset_neuron_slot(Vm *vm, int idx, int kind,
                                 double i_ext, double i_dend, double v_thresh)
{
    vm->neuron_kind[idx] = kind;
    vm->base_ext[idx] = i_ext;
    vm->base_dend_ext[idx] = i_dend;
    vm->base_thresh[idx] = v_thresh;
    vm->rate_est[idx] = 0.0;
    vm->thresh_off[idx] = 0.0;
    vm->post_act[idx] = 0.0;
    vm->theta_arr[idx] = 0.0;
    vm->spike_counts[idx] = 0;
    vm->spiked[idx] = 0;
    vm->last_pre[idx] = -1.0;
    vm->last_post[idx] = -1.0;
    vm->activity[idx] = 0.0;
    vm->last_isi[idx] = 0.0;
}

static int vm_find_global(Vm *vm, const char *name)
{
    for (int i = 0; i < vm->n_globals; ++i) {
        if (strcmp(vm->global_names[i], name) == 0) return i;
    }
    return -1;
}

static int vm_set_global(Vm *vm, const char *name, double value)
{
    int idx = vm_find_global(vm, name);
    if (idx >= 0) {
        vm->global_values[idx] = value;
        return 0;
    }
    if (vm->n_globals >= VM_MAX_GLOBALS) return -1;
    char *copy = (char *)malloc(strlen(name) + 1);
    if (copy == NULL) return -1;
    strcpy(copy, name);
    idx = vm->n_globals++;
    vm->global_names[idx] = copy;
    vm->global_values[idx] = value;
    return 0;
}

/* Embedding determinista por hashing (v3): cada palabra normalizada (ver
 * lex_normalize; la v2 las partia en las letras con tilde) suma +/-1 en un
 * bucket de 64 dims segun FNV-1a, y cada trigrama de caracteres del
 * token suma +/-0.5 (robustez morfologica: gato~gatos). Sin dependencias
 * externas; sigue sin ser semantica de lenguaje natural — es el
 * vectorizador local del prototipo, detras de la misma interfaz que un
 * Embedder externo futuro (§5.3). Las dimensiones no nulas se persisten
 * en engram_dims como indice invertido para la recuperacion en dos
 * etapas (§5.5): candidatos por indice, reordenamiento por score. */
#define VM_EMB_DIM 64
#define VM_EMB_ALGO_VERSION "3"

/* Fecha y hora reales en UTC, ISO 8601 con milisegundos
 * ("2026-12-17T15:04:05.123Z"): se ordena como texto y la entienden las
 * funciones de fecha de SQLite (date(creado_en, 'localtime')...). Las filas
 * escritas antes de diciembre de 2026 guardan el tiempo simulado en ms. */
static void vm_now_text(char *buf, size_t size)
{
    struct timespec now;
    struct tm parts;
    char base[32];
    if (clock_gettime(CLOCK_REALTIME, &now) != 0 ||
        gmtime_r(&now.tv_sec, &parts) == NULL ||
        strftime(base, sizeof(base), "%Y-%m-%dT%H:%M:%S", &parts) == 0) {
        snprintf(buf, size, "1970-01-01T00:00:00.000Z");
        return;
    }
    snprintf(buf, size, "%s.%03ldZ", base, now.tv_nsec / 1000000L);
}

/* Copia sin distincion de mayusculas (ver lex_lowercase), o NULL. */
static char *vm_fold_case(const char *text)
{
    size_t len = strlen(text);
    char *copy = (char *)malloc(len + 1);
    if (copy == NULL) return NULL;
    memcpy(copy, text, len + 1);
    lex_lowercase(copy);
    return copy;
}

/* 1 si `text` contiene `folded` (ya pasado por vm_fold_case) sin distinguir
 * mayusculas, 0 si no, -1 sin memoria. */
static int vm_contains_folded(const char *text, const char *folded)
{
    char *copy = vm_fold_case(text);
    if (copy == NULL) return -1;
    int found = strstr(copy, folded) != NULL;
    free(copy);
    return found;
}

static unsigned long long vm_fnv1a_str(const char *text)
{
    unsigned long long h = 1469598103934665603ULL;
    for (const unsigned char *p = (const unsigned char *)text; *p; ++p) {
        h ^= (unsigned long long)*p;
        h *= 1099511628211ULL;
    }
    return h;
}

/* Embedder externo opcional (§5.3, interfaz Embedder): si la variable
 * de entorno SOMA_EMBED_CMD apunta a un comando del operador, se le
 * pasa el texto por stdin y debe devolver VM_EMB_DIM floats separados
 * por espacios en stdout. Cualquier fallo (comando ausente, salida
 * invalida) cae al hashing interno. Es configuracion de confianza del
 * operador (se ejecuta via /bin/sh -c); un script recuperado no la
 * controla. Coste: un fork+exec por vector (aceptable en prototipo;
 * el backfill de una BD grande con embedder externo es lento). */
static int vm_embed_external(const char *text, float out[VM_EMB_DIM])
{
    const char *cmd = getenv("SOMA_EMBED_CMD");
    if (cmd == NULL || *cmd == '\0') return -1;
    int inpipe[2];
    int outpipe[2];
    if (pipe(inpipe) != 0 || pipe(outpipe) != 0) return -1;
    pid_t pid = fork();
    if (pid == 0) {
        dup2(inpipe[0], STDIN_FILENO);
        dup2(outpipe[1], STDOUT_FILENO);
        close(inpipe[0]);
        close(inpipe[1]);
        close(outpipe[0]);
        close(outpipe[1]);
        execlp("/bin/sh", "/bin/sh", "-c", cmd, (char *)NULL);
        _exit(127);
    }
    if (pid < 0) {
        close(inpipe[0]);
        close(inpipe[1]);
        close(outpipe[0]);
        close(outpipe[1]);
        return -1;
    }
    close(inpipe[0]);
    close(outpipe[1]);
    signal(SIGPIPE, SIG_IGN);
    size_t len = strlen(text);
    size_t off = 0;
    while (off < len) {
        ssize_t w = write(inpipe[1], text + off, len - off);
        if (w <= 0) break;
        off += (size_t)w;
    }
    close(inpipe[1]);
    char buf[8192];
    size_t total = 0;
    ssize_t r;
    while (total < sizeof(buf) - 1 &&
           (r = read(outpipe[0], buf + total, sizeof(buf) - 1 - total)) > 0) {
        total += (size_t)r;
    }
    close(outpipe[0]);
    buf[total] = '\0';
    int status = 0;
    if (waitpid(pid, &status, 0) < 0 || !WIFEXITED(status) ||
        WEXITSTATUS(status) != 0) {
        return -1;
    }
    char *p = buf;
    double vals[VM_EMB_DIM];
    for (int i = 0; i < VM_EMB_DIM; ++i) {
        char *end = NULL;
        vals[i] = strtod(p, &end);
        if (end == p) return -1;
        p = end;
    }
    double norm = 0.0;
    for (int i = 0; i < VM_EMB_DIM; ++i) norm += vals[i] * vals[i];
    norm = sqrt(norm);
    if (norm <= 0.0) return -1;
    for (int i = 0; i < VM_EMB_DIM; ++i) {
        out[i] = (float)(vals[i] / norm);
    }
    return 0;
}

/* Devuelve 1 si el vector es del embedder externo, 0 si es del hashing. */
static int vm_embed_text(const char *text, float out[VM_EMB_DIM])
{
    memset(out, 0, sizeof(float) * VM_EMB_DIM);
    if (vm_embed_external(text, out) == 0) return 1;
    memset(out, 0, sizeof(float) * VM_EMB_DIM);
    char *words = lex_normalize(text);
    if (words == NULL) return 0;
    unsigned long long h = 1469598103934665603ULL;
    int in_token = 0;
    int tok_len = 0;
    unsigned char prev1 = 0;
    unsigned char prev2 = 0;
    for (const unsigned char *p = (const unsigned char *)words; ; ++p) {
        if (lex_is_word_byte(*p)) {
            if (in_token && tok_len >= 2) {
                char tri[4];
                tri[0] = (char)prev2;
                tri[1] = (char)prev1;
                tri[2] = (char)*p;
                tri[3] = '\0';
                unsigned long long th = vm_fnv1a_str(tri);
                size_t tidx = (size_t)(th % VM_EMB_DIM);
                out[tidx] += (((th >> 32) & 1ULL) ? -0.5f : 0.5f);
            }
            h ^= (unsigned long long)*p;
            h *= 1099511628211ULL;
            prev2 = prev1;
            prev1 = *p;
            tok_len++;
            in_token = 1;
        } else if (in_token) {
            size_t idx = (size_t)(h % VM_EMB_DIM);
            out[idx] += ((h >> 32) & 1ULL) ? -1.0f : 1.0f;
            h = 1469598103934665603ULL;
            in_token = 0;
            tok_len = 0;
            prev1 = 0;
            prev2 = 0;
        }
        if (*p == '\0') break;
    }
    free(words);
    double norm = 0.0;
    for (int i = 0; i < VM_EMB_DIM; ++i) norm += (double)out[i] * out[i];
    norm = sqrt(norm);
    if (norm > 0.0) {
        for (int i = 0; i < VM_EMB_DIM; ++i) out[i] = (float)(out[i] / norm);
    }
    return 0;
}

static int vm_store_dims(sqlite3 *db, long long engram_id,
                         const float vec[VM_EMB_DIM])
{
    sqlite3_stmt *stmt = NULL;
    int rc = sqlite3_prepare_v2(db,
        "DELETE FROM engram_dims WHERE engram_id=?1;", -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) return -1;
    sqlite3_bind_double(stmt, 1, (double)engram_id);
    rc = sqlite3_step(stmt);
    sqlite3_finalize(stmt);
    if (rc != VM_SQLITE_DONE) return -1;

    rc = sqlite3_prepare_v2(db,
        "INSERT INTO engram_dims(engram_id, dim, weight) "
        "VALUES(?1, ?2, ?3);", -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) return -1;
    for (int i = 0; i < VM_EMB_DIM; ++i) {
        if (vec[i] == 0.0f) continue;
        sqlite3_bind_double(stmt, 1, (double)engram_id);
        sqlite3_bind_double(stmt, 2, (double)i);
        sqlite3_bind_double(stmt, 3, (double)vec[i]);
        rc = sqlite3_step(stmt);
        sqlite3_reset(stmt);
        if (rc != VM_SQLITE_DONE) {
            sqlite3_finalize(stmt);
            return -1;
        }
    }
    sqlite3_finalize(stmt);
    return 0;
}

static void vm_exec_quiet(sqlite3 *db, const char *sql)
{
    char *err = NULL;
    sqlite3_exec(db, sql, NULL, NULL, &err);
    if (err != NULL) sqlite3_free(err);
}

static int vm_store_vector(sqlite3 *db, long long engram_id, const char *text)
{
    float vec[VM_EMB_DIM];
    vm_embed_text(text, vec);
    /* Vector + dimensiones en una sola transaccion si el llamante no
     * trae una abierta (backfills): sin esto son ~17 autocommits con
     * fsync por engrama. */
    int own_tx = sqlite3_get_autocommit(db) != 0;
    if (own_tx) vm_exec_quiet(db, "BEGIN;");
    sqlite3_stmt *stmt = NULL;
    int rc = sqlite3_prepare_v2(db,
        "INSERT OR REPLACE INTO engram_vectors(engram_id, dim, vec) "
        "VALUES(?1, ?2, ?3);",
        -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) {
        if (own_tx) vm_exec_quiet(db, "ROLLBACK;");
        return -1;
    }
    sqlite3_bind_double(stmt, 1, (double)engram_id);
    sqlite3_bind_double(stmt, 2, (double)VM_EMB_DIM);
    sqlite3_bind_blob(stmt, 3, vec, (int)sizeof(vec), VM_SQLITE_TRANSIENT);
    rc = sqlite3_step(stmt);
    sqlite3_finalize(stmt);
    if (rc != VM_SQLITE_DONE) {
        if (own_tx) vm_exec_quiet(db, "ROLLBACK;");
        return -1;
    }
    if (vm_store_dims(db, engram_id, vec) != 0) {
        if (own_tx) vm_exec_quiet(db, "ROLLBACK;");
        return -1;
    }
    /* Indice vec0 (best-effort): si la tabla virtual no esta creada
     * en esta conexion, se omite sin fallar el almacenamiento. */
    {
        sqlite3_stmt *vstmt = NULL;
        if (sqlite3_prepare_v2(db,
                "INSERT OR REPLACE INTO engram_vec(rowid, embedding)"
                " VALUES(?1, ?2);", -1, &vstmt, NULL) == VM_SQLITE_OK &&
            vstmt != NULL) {
            sqlite3_bind_int64(vstmt, 1, engram_id);
            sqlite3_bind_blob(vstmt, 2, vec, (int)sizeof(vec),
                              VM_SQLITE_TRANSIENT);
            sqlite3_step(vstmt);
            sqlite3_finalize(vstmt);
        }
    }
    if (own_tx) vm_exec_quiet(db, "COMMIT;");
    return 0;
}

/* Rellena vectores de engramas antiguos sin vector (DBs previas al corte). */
static void vm_backfill_vectors(sqlite3 *db)
{
    sqlite3_stmt *stmt = NULL;
    if (sqlite3_prepare_v2(db,
            "SELECT e.id, e.contenido FROM engrams e "
            "LEFT JOIN engram_vectors v ON v.engram_id=e.id "
            "WHERE v.engram_id IS NULL;",
            -1, &stmt, NULL) != VM_SQLITE_OK || stmt == NULL) {
        return;
    }
    long long *ids = NULL;
    char **texts = NULL;
    size_t n = 0;
    size_t cap = 0;
    int rc = sqlite3_step(stmt);
    while (rc == VM_SQLITE_ROW) {
        if (n == cap) {
            cap = (cap == 0) ? 16 : cap * 2;
            ids = (long long *)realloc(ids, cap * sizeof(long long));
            texts = (char **)realloc(texts, cap * sizeof(char *));
            if (ids == NULL || texts == NULL) break;
        }
        const char *t = (const char *)sqlite3_column_text(stmt, 1);
        ids[n] = sqlite3_column_int64(stmt, 0);
        texts[n] = (char *)malloc(strlen(t != NULL ? t : "") + 1);
        if (texts[n] != NULL) strcpy(texts[n], t != NULL ? t : "");
        n++;
        rc = sqlite3_step(stmt);
    }
    sqlite3_finalize(stmt);
    vm_exec_quiet(db, "BEGIN;");
    for (size_t i = 0; i < n; ++i) {
        if (texts[i] != NULL) {
            vm_store_vector(db, ids[i], texts[i]);
            free(texts[i]);
        }
    }
    vm_exec_quiet(db, "COMMIT;");
    free(ids);
    free(texts);

    /* Dimensiones de vectores ya almacenados (DBs de la v1). */
    stmt = NULL;
    if (sqlite3_prepare_v2(db,
            "SELECT v.engram_id, v.vec FROM engram_vectors v "
            "LEFT JOIN engram_dims d ON d.engram_id=v.engram_id "
            "WHERE d.engram_id IS NULL;",
            -1, &stmt, NULL) != VM_SQLITE_OK || stmt == NULL) {
        return;
    }
    long long *dids = NULL;
    float *dvecs = NULL;
    size_t dn = 0;
    size_t dcap = 0;
    rc = sqlite3_step(stmt);
    while (rc == VM_SQLITE_ROW) {
        const void *blob = sqlite3_column_blob(stmt, 1);
        int nbytes = sqlite3_column_bytes(stmt, 1);
        if (blob == NULL || nbytes != (int)sizeof(float) * VM_EMB_DIM) {
            rc = sqlite3_step(stmt);
            continue;
        }
        if (dn == dcap) {
            dcap = (dcap == 0) ? 16 : dcap * 2;
            dids = (long long *)realloc(dids, dcap * sizeof(long long));
            dvecs = (float *)realloc(dvecs, dcap * sizeof(float) * VM_EMB_DIM);
            if (dids == NULL || dvecs == NULL) break;
        }
        dids[dn] = sqlite3_column_int64(stmt, 0);
        memcpy(dvecs + dn * VM_EMB_DIM, blob, sizeof(float) * VM_EMB_DIM);
        dn++;
        rc = sqlite3_step(stmt);
    }
    sqlite3_finalize(stmt);
    vm_exec_quiet(db, "BEGIN;");
    for (size_t i = 0; i < dn; ++i) {
        vm_store_dims(db, dids[i], dvecs + i * VM_EMB_DIM);
    }
    vm_exec_quiet(db, "COMMIT;");
    free(dids);
    free(dvecs);
}

/* 1 si la clave de embed_meta guarda la version vigente del algoritmo. */
static int vm_embed_is_current(sqlite3 *db, const char *key)
{
    sqlite3_stmt *stmt = NULL;
    int current = 0;
    if (sqlite3_prepare_v2(db, "SELECT value FROM embed_meta WHERE key=?1;",
                           -1, &stmt, NULL) == VM_SQLITE_OK && stmt != NULL) {
        sqlite3_bind_text(stmt, 1, key, -1, VM_SQLITE_TRANSIENT);
        if (sqlite3_step(stmt) == VM_SQLITE_ROW) {
            const char *v = sqlite3_column_text(stmt, 0);
            current = (v != NULL && strcmp(v, VM_EMB_ALGO_VERSION) == 0);
        }
        sqlite3_finalize(stmt);
    }
    return current;
}

static void vm_embed_mark_current(sqlite3 *db, const char *key)
{
    sqlite3_stmt *stmt = NULL;
    if (sqlite3_prepare_v2(db,
            "INSERT OR REPLACE INTO embed_meta(key, value) "
            "VALUES(?1, ?2);", -1, &stmt, NULL) == VM_SQLITE_OK &&
        stmt != NULL) {
        sqlite3_bind_text(stmt, 1, key, -1, VM_SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 2, VM_EMB_ALGO_VERSION, -1,
                          VM_SQLITE_TRANSIENT);
        sqlite3_step(stmt);
        sqlite3_finalize(stmt);
    }
}

/* Si el algoritmo de embedding cambio (embed_meta), recomputa todos los
 * vectores e indices de dimensiones con el vigente. Idempotente. El indice
 * vec0 se rehace aparte (clave vec0_version) al crearlo en la conexion. */
static void vm_embed_ensure_current(sqlite3 *db)
{
    if (vm_embed_is_current(db, "algo_version")) return;

    sqlite3_stmt *stmt = NULL;
    if (sqlite3_prepare_v2(db, "SELECT id, contenido FROM engrams;",
                           -1, &stmt, NULL) != VM_SQLITE_OK || stmt == NULL) {
        return;
    }
    long long *ids = NULL;
    char **texts = NULL;
    size_t n = 0;
    size_t cap = 0;
    int rc = sqlite3_step(stmt);
    while (rc == VM_SQLITE_ROW) {
        if (n == cap) {
            cap = (cap == 0) ? 16 : cap * 2;
            ids = (long long *)realloc(ids, cap * sizeof(long long));
            texts = (char **)realloc(texts, cap * sizeof(char *));
            if (ids == NULL || texts == NULL) break;
        }
        const char *t = sqlite3_column_text(stmt, 1);
        ids[n] = sqlite3_column_int64(stmt, 0);
        texts[n] = (char *)malloc(strlen(t != NULL ? t : "") + 1);
        if (texts[n] != NULL) strcpy(texts[n], t != NULL ? t : "");
        n++;
        rc = sqlite3_step(stmt);
    }
    sqlite3_finalize(stmt);

    char *err = NULL;
    sqlite3_exec(db, "DELETE FROM engram_vectors;", NULL, NULL, &err);
    if (err != NULL) sqlite3_free(err);
    err = NULL;
    sqlite3_exec(db, "DELETE FROM engram_dims;", NULL, NULL, &err);
    if (err != NULL) sqlite3_free(err);
    vm_exec_quiet(db, "BEGIN;");
    for (size_t i = 0; i < n; ++i) {
        if (texts[i] != NULL) {
            vm_store_vector(db, ids[i], texts[i]);
            free(texts[i]);
        }
    }
    vm_exec_quiet(db, "COMMIT;");
    free(ids);
    free(texts);
    vm_embed_mark_current(db, "algo_version");
}

/* --- Migraciones a la forma fisica literal del Apendice B ----------
 * Se ejecutan al abrir una BD escribible, antes del CREATE del esquema
 * vigente. Idempotentes: si la tabla ya es literal no hacen nada.
 * hidden de table_xinfo: 0 normal, 2 = columna generada VIRTUAL. */
static int vm_table_column(sqlite3 *db, const char *table, const char *col,
                           int *hidden_out)
{
    char sql[128];
    snprintf(sql, sizeof(sql), "PRAGMA table_xinfo(%s);", table);
    sqlite3_stmt *stmt = NULL;
    if (sqlite3_prepare_v2(db, sql, -1, &stmt, NULL) != VM_SQLITE_OK ||
        stmt == NULL) {
        return 0;
    }
    int found = 0;
    int rc = sqlite3_step(stmt);
    while (rc == VM_SQLITE_ROW) {
        const char *name = sqlite3_column_text(stmt, 1);
        if (name != NULL && strcmp(name, col) == 0) {
            if (hidden_out != NULL) {
                *hidden_out = (int)sqlite3_column_int64(stmt, 6);
            }
            found = 1;
            break;
        }
        rc = sqlite3_step(stmt);
    }
    sqlite3_finalize(stmt);
    return found;
}

/* engrams: text/score (prototipo) -> contenido/saliencia (fisicos). */
static int vm_migrate_engrams_literal(sqlite3 *db)
{
    int hidden = 0;
    int has_text = vm_table_column(db, "engrams", "text", NULL);
    if (!has_text) return 0;
    if (vm_table_column(db, "engrams", "contenido", &hidden) && hidden == 2) {
        vm_exec_quiet(db, "ALTER TABLE engrams DROP COLUMN contenido;");
    }
    if (vm_table_column(db, "engrams", "saliencia", &hidden) && hidden == 2) {
        vm_exec_quiet(db, "ALTER TABLE engrams DROP COLUMN saliencia;");
    }
    vm_exec_quiet(db,
                  "ALTER TABLE engrams RENAME COLUMN text TO contenido;");
    vm_exec_quiet(db,
                  "ALTER TABLE engrams RENAME COLUMN score TO saliencia;");
    return vm_table_column(db, "engrams", "contenido", NULL) ? 0 : -1;
}

/* brains/sessions (y sus hijos del registro) a la forma literal:
 * brains(id,nombre,version,dim_embedding,creado_en,actualizado_en) y
 * sessions(id TEXT,brain_id,inicio,fin,estado,version_inicio,pid,host),
 * con FK de bodies/layers/synapses/plasticity_rules a brains(id) y
 * metrics.session_id TEXT a sessions(id). Rebuild transaccional con
 * FK apagadas durante el movimiento (copiahasta las filas). */
static int vm_migrate_core_literal(sqlite3 *db)
{
    if (!vm_table_column(db, "brains", "name", NULL)) return 0;
    static const char script[] =
        "BEGIN;"
        "CREATE TABLE brains_new("
        " id TEXT PRIMARY KEY, nombre TEXT NOT NULL,"
        " version INTEGER NOT NULL DEFAULT 1,"
        " dim_embedding INTEGER NOT NULL DEFAULT 64"
        "  CHECK (dim_embedding BETWEEN 8 AND 4096),"
        " creado_en TEXT NOT NULL, actualizado_en TEXT NOT NULL);"
        "INSERT INTO brains_new(id, nombre, version, dim_embedding,"
        " creado_en, actualizado_en)"
        " SELECT name, name, COALESCE(version,0), 64,"
        " CAST(created_ms AS TEXT), CAST(created_ms AS TEXT) FROM brains;"
        "DROP TABLE brains;"
        "ALTER TABLE brains_new RENAME TO brains;"
        "CREATE TABLE sessions_new("
        " id TEXT PRIMARY KEY,"
        " brain_id TEXT NOT NULL REFERENCES brains(id),"
        " inicio TEXT NOT NULL, fin TEXT,"
        " estado TEXT NOT NULL DEFAULT 'abierta'"
        "  CHECK (estado IN ('abierta','cerrada','abortada')),"
        " version_inicio INTEGER NOT NULL, pid INTEGER, host TEXT);"
        "INSERT INTO sessions_new(id, brain_id, inicio, fin, estado,"
        " version_inicio, pid, host)"
        " SELECT CAST(id AS TEXT), brain, CAST(opened_ms AS TEXT),"
        " CASE WHEN closed=1 THEN CAST(opened_ms AS TEXT) END,"
        " CASE WHEN closed=1 THEN 'cerrada' ELSE 'abierta' END,"
        " version, NULL, NULL FROM sessions;"
        "DROP TABLE sessions;"
        "ALTER TABLE sessions_new RENAME TO sessions;"
        "CREATE TABLE bodies_new("
        " id TEXT PRIMARY KEY,"
        " brain_id TEXT NOT NULL REFERENCES brains(id),"
        " nombre TEXT NOT NULL, programa TEXT NOT NULL,"
        " hash_programa TEXT NOT NULL,"
        " activo INTEGER NOT NULL DEFAULT 1 CHECK (activo IN (0,1)),"
        " UNIQUE (brain_id, nombre));"
        "INSERT INTO bodies_new(id, brain_id, nombre, programa,"
        " hash_programa, activo)"
        " SELECT id, brain_id, nombre, programa, hash_programa, activo"
        " FROM bodies;"
        "DROP TABLE bodies;"
        "ALTER TABLE bodies_new RENAME TO bodies;"
        "CREATE TABLE layers_new("
        " id INTEGER PRIMARY KEY,"
        " brain_id TEXT NOT NULL REFERENCES brains(id)"
        "  ON DELETE CASCADE,"
        " nombre TEXT NOT NULL,"
        " n_neuronas INTEGER NOT NULL CHECK (n_neuronas > 0),"
        " modelo TEXT NOT NULL DEFAULT 'LIF',"
        " params_json TEXT NOT NULL DEFAULT '{}',"
        " UNIQUE (brain_id, nombre));"
        "INSERT INTO layers_new(id, brain_id, nombre, n_neuronas, modelo,"
        " params_json)"
        " SELECT id, brain_id, nombre, n_neuronas, modelo, params_json"
        " FROM layers;"
        "DROP TABLE layers;"
        "ALTER TABLE layers_new RENAME TO layers;"
        "CREATE TABLE plasticity_rules_new("
        " id INTEGER PRIMARY KEY,"
        " brain_id TEXT NOT NULL REFERENCES brains(id)"
        "  ON DELETE CASCADE,"
        " nombre TEXT NOT NULL,"
        " params_json TEXT NOT NULL DEFAULT '{}',"
        " UNIQUE (brain_id, nombre));"
        "INSERT INTO plasticity_rules_new(id, brain_id, nombre,"
        " params_json)"
        " SELECT id, brain_id, nombre, params_json FROM plasticity_rules;"
        "DROP TABLE plasticity_rules;"
        "ALTER TABLE plasticity_rules_new RENAME TO plasticity_rules;"
        "CREATE TABLE synapses_new("
        " id INTEGER PRIMARY KEY,"
        " brain_id TEXT NOT NULL REFERENCES brains(id)"
        "  ON DELETE CASCADE,"
        " pre INTEGER NOT NULL REFERENCES neurons(id)"
        "  ON DELETE CASCADE,"
        " post INTEGER NOT NULL REFERENCES neurons(id)"
        "  ON DELETE CASCADE,"
        " peso REAL NOT NULL DEFAULT 0.0,"
        " retardo_ms REAL NOT NULL DEFAULT 1.0"
        "  CHECK (retardo_ms >= 0),"
        " regla TEXT NOT NULL DEFAULT 'STDP',"
        " params_json TEXT NOT NULL DEFAULT '{}',"
        " UNIQUE (pre, post));"
        "INSERT INTO synapses_new(id, brain_id, pre, post, peso,"
        " retardo_ms, regla, params_json)"
        " SELECT id, brain_id, pre, post, peso, retardo_ms, regla,"
        " params_json FROM synapses;"
        "DROP TABLE synapses;"
        "ALTER TABLE synapses_new RENAME TO synapses;"
        "CREATE TABLE metrics_new("
        " id INTEGER PRIMARY KEY,"
        " session_id TEXT REFERENCES sessions(id),"
        " nombre TEXT NOT NULL, valor REAL NOT NULL,"
        " unidad TEXT, ts TEXT NOT NULL);"
        "INSERT INTO metrics_new(id, session_id, nombre, valor, unidad,"
        " ts)"
        " SELECT id, CAST(session_id AS TEXT), nombre, valor, unidad, ts"
        " FROM metrics;"
        "DROP TABLE metrics;"
        "ALTER TABLE metrics_new RENAME TO metrics;"
        "COMMIT;";
    /* DBs muy viejas pueden no tener las tablas hijas del registro:
     * se crean vacias con la forma vieja para que el rebuild copie
     * cero filas sin fallar. */
    vm_exec_quiet(db,
        "CREATE TABLE IF NOT EXISTS sessions("
        " id INTEGER PRIMARY KEY, brain TEXT NOT NULL,"
        " version INTEGER NOT NULL, opened_ms REAL NOT NULL,"
        " closed INTEGER NOT NULL DEFAULT 0);"
        "CREATE TABLE IF NOT EXISTS bodies("
        " id TEXT PRIMARY KEY,"
        " brain_id TEXT NOT NULL REFERENCES brains(name),"
        " nombre TEXT NOT NULL, programa TEXT NOT NULL,"
        " hash_programa TEXT NOT NULL,"
        " activo INTEGER NOT NULL DEFAULT 1,"
        " UNIQUE (brain_id, nombre));"
        "CREATE TABLE IF NOT EXISTS layers("
        " id INTEGER PRIMARY KEY,"
        " brain_id TEXT NOT NULL REFERENCES brains(name),"
        " nombre TEXT NOT NULL, n_neuronas INTEGER NOT NULL,"
        " modelo TEXT NOT NULL DEFAULT 'LIF',"
        " params_json TEXT NOT NULL DEFAULT '{}',"
        " UNIQUE (brain_id, nombre));"
        "CREATE TABLE IF NOT EXISTS plasticity_rules("
        " id INTEGER PRIMARY KEY,"
        " brain_id TEXT NOT NULL REFERENCES brains(name),"
        " nombre TEXT NOT NULL,"
        " params_json TEXT NOT NULL DEFAULT '{}',"
        " UNIQUE (brain_id, nombre));"
        "CREATE TABLE IF NOT EXISTS synapses("
        " id INTEGER PRIMARY KEY,"
        " brain_id TEXT NOT NULL REFERENCES brains(name),"
        " pre INTEGER NOT NULL, post INTEGER NOT NULL,"
        " peso REAL NOT NULL DEFAULT 0.0,"
        " retardo_ms REAL NOT NULL DEFAULT 1.0,"
        " regla TEXT NOT NULL DEFAULT 'STDP',"
        " params_json TEXT NOT NULL DEFAULT '{}',"
        " UNIQUE (pre, post));"
        "CREATE TABLE IF NOT EXISTS metrics("
        " id INTEGER PRIMARY KEY, session_id INTEGER,"
        " nombre TEXT NOT NULL, valor REAL NOT NULL,"
        " unidad TEXT, ts TEXT NOT NULL);");
    vm_exec_quiet(db, "PRAGMA foreign_keys=OFF;");
    char *err = NULL;
    int rc = sqlite3_exec(db, script, NULL, NULL, &err);
    if (err != NULL) sqlite3_free(err);
    if (rc != VM_SQLITE_OK) {
        vm_exec_quiet(db, "ROLLBACK;");
        vm_exec_quiet(db, "PRAGMA foreign_keys=ON;");
        return -1;
    }
    vm_exec_quiet(db, "PRAGMA foreign_keys=ON;");
    return 0;
}

/* Tipo declarado de una columna ("" si no existe). */
static void vm_column_type(sqlite3 *db, const char *table, const char *col,
                           char *out, size_t cap)
{
    out[0] = '\0';
    char sql[128];
    snprintf(sql, sizeof(sql), "PRAGMA table_xinfo(%s);", table);
    sqlite3_stmt *stmt = NULL;
    if (sqlite3_prepare_v2(db, sql, -1, &stmt, NULL) != VM_SQLITE_OK ||
        stmt == NULL) {
        return;
    }
    int rc = sqlite3_step(stmt);
    while (rc == VM_SQLITE_ROW) {
        const char *name = sqlite3_column_text(stmt, 1);
        if (name != NULL && strcmp(name, col) == 0) {
            const char *type = sqlite3_column_text(stmt, 2);
            snprintf(out, cap, "%s", type != NULL ? type : "");
            break;
        }
        rc = sqlite3_step(stmt);
    }
    sqlite3_finalize(stmt);
}

static int vm_exec_script(sqlite3 *db, const char *script)
{
    vm_exec_quiet(db, "PRAGMA foreign_keys=OFF;");
    char *err = NULL;
    int rc = sqlite3_exec(db, script, NULL, NULL, &err);
    if (err != NULL) {
        fprintf(stderr, "migracion literal: %s\n", err);
        sqlite3_free(err);
    }
    if (rc != VM_SQLITE_OK) {
        vm_exec_quiet(db, "ROLLBACK;");
        vm_exec_quiet(db, "PRAGMA foreign_keys=ON;");
        return -1;
    }
    vm_exec_quiet(db, "PRAGMA foreign_keys=ON;");
    return 0;
}

/* Tablas del prototipo a su forma del Apéndice B: scripts +
 * script_versions (id/brain_id/nombre y script_id/fuente/padre/
 * procedencia/creado_en), recalls (consulta/limite/JSONs/ts TEXT),
 * consolidations (entradas/fusiones/promociones/podas/ts) y ts
 * REAL->TEXT en metrics/audit_log/engrams. Todo transaccional e
 * idempotente (detecta la forma por table_xinfo). */
static int vm_migrate_prototype_tables(sqlite3 *db)
{
    char typebuf[64];

    if (vm_table_column(db, "scripts", "name", NULL)) {
        static const char script[] =
            "BEGIN;"
            "INSERT OR IGNORE INTO brains(id, nombre, version,"
            " dim_embedding, creado_en, actualizado_en)"
            " VALUES('default','default',0,64,'0','0');"
            "CREATE TABLE scripts_new("
            " id INTEGER PRIMARY KEY,"
            " brain_id TEXT NOT NULL REFERENCES brains(id),"
            " nombre TEXT NOT NULL,"
            " UNIQUE (brain_id, nombre));"
            "INSERT INTO scripts_new(id, brain_id, nombre)"
            " SELECT id, 'default', name FROM scripts;"
            "DROP TABLE scripts;"
            "ALTER TABLE scripts_new RENAME TO scripts;"
            "CREATE TABLE script_versions_new("
            " id INTEGER PRIMARY KEY,"
            " script_id INTEGER NOT NULL REFERENCES scripts(id),"
            " version INTEGER NOT NULL, fuente TEXT NOT NULL,"
            " bytecode BLOB, hash TEXT NOT NULL,"
            " padre_hash TEXT, procedencia TEXT,"
            " capacidades_json TEXT NOT NULL DEFAULT '[]',"
            " aprobado INTEGER NOT NULL DEFAULT 0,"
            " creado_en TEXT NOT NULL,"
            " UNIQUE (script_id, version));"
            "INSERT INTO script_versions_new(id, script_id, version,"
            " fuente, bytecode, hash, padre_hash, procedencia,"
            " capacidades_json, aprobado, creado_en)"
            " SELECT sv.id, s.id, sv.version, sv.body, NULL, sv.hash,"
            " sv.parent_hash, sv.author, '[]', 0,"
            " CAST(sv.created_ms AS TEXT)"
            " FROM script_versions sv"
            " JOIN scripts s ON s.nombre=sv.name"
            "  AND s.brain_id='default';"
            "DROP TABLE script_versions;"
            "ALTER TABLE script_versions_new RENAME TO script_versions;"
            "COMMIT;";
        if (vm_exec_script(db, script) != 0) return -1;
    }

    if (vm_table_column(db, "recalls", "query", NULL)) {
        static const char script[] =
            "BEGIN;"
            "CREATE TABLE recalls_new("
            " id INTEGER PRIMARY KEY,"
            " session_id TEXT REFERENCES sessions(id),"
            " consulta TEXT NOT NULL, limite INTEGER NOT NULL,"
            " candidatos_json TEXT NOT NULL,"
            " elegidos_json TEXT NOT NULL,"
            " usado INTEGER NOT NULL DEFAULT 0,"
            " ts TEXT NOT NULL);"
            "INSERT INTO recalls_new(id, session_id, consulta, limite,"
            " candidatos_json, elegidos_json, usado, ts)"
            " SELECT id, NULL, query, 1, '[]',"
            " CASE WHEN engram_id IS NOT NULL"
            "  THEN '[' || engram_id || ']' ELSE '[]' END,"
            " 0, CAST(at_ms AS TEXT) FROM recalls;"
            "DROP TABLE recalls;"
            "ALTER TABLE recalls_new RENAME TO recalls;"
            "CREATE INDEX IF NOT EXISTS idx_recalls_session"
            " ON recalls(session_id, ts);"
            "COMMIT;";
        if (vm_exec_script(db, script) != 0) return -1;
    }

    if (vm_table_column(db, "consolidations", "ran_at_ms", NULL)) {
        static const char script[] =
            "BEGIN;"
            "INSERT OR IGNORE INTO brains(id, nombre, version,"
            " dim_embedding, creado_en, actualizado_en)"
            " VALUES('default','default',0,64,'0','0');"
            "CREATE TABLE consolidations_new("
            " id INTEGER PRIMARY KEY,"
            " brain_id TEXT REFERENCES brains(id),"
            " session_id TEXT REFERENCES sessions(id),"
            " entradas INTEGER NOT NULL,"
            " fusiones INTEGER NOT NULL,"
            " promociones INTEGER NOT NULL,"
            " podas INTEGER NOT NULL,"
            " ts TEXT NOT NULL,"
            " detalle_json TEXT NOT NULL DEFAULT '{}');"
            "INSERT INTO consolidations_new(id, brain_id, session_id,"
            " entradas, fusiones, promociones, podas, ts, detalle_json)"
            " SELECT id, 'default', NULL,"
            " merged + forgotten + replayed, merged, replayed,"
            " forgotten, CAST(ran_at_ms AS TEXT), '{}'"
            " FROM consolidations;"
            "DROP TABLE consolidations;"
            "ALTER TABLE consolidations_new RENAME TO consolidations;"
            "COMMIT;";
        if (vm_exec_script(db, script) != 0) return -1;
    }

    vm_column_type(db, "metrics", "ts", typebuf, sizeof(typebuf));
    if (typebuf[0] != '\0' && strcmp(typebuf, "TEXT") != 0) {
        static const char script[] =
            "BEGIN;"
            "CREATE TABLE metrics_new("
            " id INTEGER PRIMARY KEY,"
            " session_id TEXT REFERENCES sessions(id),"
            " nombre TEXT NOT NULL, valor REAL NOT NULL,"
            " unidad TEXT, ts TEXT NOT NULL);"
            "INSERT INTO metrics_new(id, session_id, nombre, valor,"
            " unidad, ts)"
            " SELECT id, CAST(session_id AS TEXT), nombre, valor,"
            " unidad, CAST(ts AS TEXT) FROM metrics;"
            "DROP TABLE metrics;"
            "ALTER TABLE metrics_new RENAME TO metrics;"
            "COMMIT;";
        if (vm_exec_script(db, script) != 0) return -1;
    }

    vm_column_type(db, "audit_log", "ts", typebuf, sizeof(typebuf));
    if (typebuf[0] != '\0' && strcmp(typebuf, "TEXT") != 0) {
        static const char script[] =
            "BEGIN;"
            "CREATE TABLE audit_log_new("
            " id INTEGER PRIMARY KEY, ts TEXT NOT NULL,"
            " session_id TEXT,"
            " actor TEXT NOT NULL, accion TEXT NOT NULL,"
            " objeto TEXT, detalle_json TEXT NOT NULL DEFAULT '{}');"
            "INSERT INTO audit_log_new(id, ts, session_id, actor,"
            " accion, objeto, detalle_json)"
            " SELECT id, CAST(ts AS TEXT), CAST(session_id AS TEXT),"
            " actor, accion, objeto, detalle_json FROM audit_log;"
            "DROP TABLE audit_log;"
            "ALTER TABLE audit_log_new RENAME TO audit_log;"
            "COMMIT;";
        if (vm_exec_script(db, script) != 0) return -1;
    }

    vm_column_type(db, "engrams", "creado_en", typebuf, sizeof(typebuf));
    if (typebuf[0] != '\0' && strcmp(typebuf, "TEXT") != 0) {
        static const char script[] =
            "BEGIN;"
            "CREATE TABLE engrams_new("
            " id INTEGER PRIMARY KEY,"
            " contenido TEXT NOT NULL, saliencia REAL NOT NULL,"
            " brain_id TEXT NOT NULL DEFAULT 'default',"
            " tipo TEXT NOT NULL DEFAULT 'episodica',"
            " procedencia TEXT,"
            " veces_acceso INTEGER NOT NULL DEFAULT 0,"
            " ultimo_acceso TEXT,"
            " creado_en TEXT NOT NULL DEFAULT '');"
            "INSERT INTO engrams_new(id, contenido, saliencia,"
            " brain_id, tipo, procedencia, veces_acceso,"
            " ultimo_acceso, creado_en)"
            " SELECT id, contenido, saliencia, brain_id, tipo,"
            " procedencia, veces_acceso,"
            " CAST(ultimo_acceso AS TEXT), CAST(creado_en AS TEXT)"
            " FROM engrams;"
            "DROP TABLE engrams;"
            "ALTER TABLE engrams_new RENAME TO engrams;"
            "DROP TRIGGER IF EXISTS trg_engrams_fts_ai;"
            "DROP TRIGGER IF EXISTS trg_engrams_fts_ad;"
            "DROP TRIGGER IF EXISTS trg_engrams_fts_au;"
            "CREATE TRIGGER trg_engrams_fts_ai"
            " AFTER INSERT ON engrams BEGIN"
            " INSERT INTO engrams_fts(rowid, contenido)"
            " VALUES(new.id, new.contenido); END;"
            "CREATE TRIGGER trg_engrams_fts_ad"
            " AFTER DELETE ON engrams BEGIN"
            " DELETE FROM engrams_fts WHERE rowid=old.id; END;"
            "CREATE TRIGGER trg_engrams_fts_au"
            " AFTER UPDATE OF contenido ON engrams BEGIN"
            " DELETE FROM engrams_fts WHERE rowid=old.id;"
            " INSERT INTO engrams_fts(rowid, contenido)"
            " VALUES(new.id, new.contenido); END;"
            "COMMIT;";
        if (vm_exec_script(db, script) != 0) return -1;
    }
    return 0;
}

/* snapshot_synapses: clave (brain, pre, post) -> (brain, syn_idx). Con
 * la clave por pareja no cabian dos sinapsis entre las mismas neuronas
 * (basica + quimica) y al cargar se renumeraban por (pre, post). Las filas
 * viejas reciben el numero que les daba la carga antigua: cargar una BD
 * vieja da la misma red que antes. */
static int vm_migrate_snapshot_syn_idx(sqlite3 *db)
{
    if (vm_table_column(db, "snapshot_synapses", "syn_idx", NULL)) return 0;
    static const char script[] =
        "BEGIN;"
        "CREATE TABLE snapshot_synapses_new ("
        " brain TEXT NOT NULL, pre_idx INTEGER NOT NULL,"
        " post_idx INTEGER NOT NULL, delay REAL NOT NULL,"
        " conductance REAL NOT NULL, tau_rise REAL NOT NULL,"
        " tau_decay REAL NOT NULL, reversal REAL NOT NULL,"
        " w REAL NOT NULL, g REAL NOT NULL, g_rise REAL NOT NULL,"
        " is_basic INTEGER DEFAULT 0,"
        " active INTEGER DEFAULT 1,"
        " nmda INTEGER DEFAULT 0,"
        " rigidez REAL DEFAULT 0.0,"
        " syn_idx INTEGER NOT NULL,"
        " PRIMARY KEY(brain, syn_idx));"
        "INSERT INTO snapshot_synapses_new"
        " SELECT brain, pre_idx, post_idx, delay, conductance, tau_rise,"
        " tau_decay, reversal, w, g, g_rise, is_basic, active, nmda,"
        " rigidez,"
        " ROW_NUMBER() OVER (PARTITION BY brain"
        "  ORDER BY pre_idx, post_idx) - 1"
        " FROM snapshot_synapses;"
        "DROP TABLE snapshot_synapses;"
        "ALTER TABLE snapshot_synapses_new RENAME TO snapshot_synapses;"
        "COMMIT;";
    return vm_exec_script(db, script);
}

/* schema_migrations.aplicada_en REAL -> TEXT (ultimo ts REAL). */
static int vm_migrate_aplicada_en(sqlite3 *db)
{
    char typebuf[64];
    vm_column_type(db, "schema_migrations", "aplicada_en", typebuf,
                   sizeof(typebuf));
    if (typebuf[0] == '\0' || strcmp(typebuf, "TEXT") == 0) return 0;
    static const char script[] =
        "BEGIN;"
        "CREATE TABLE schema_migrations_new("
        " version INTEGER PRIMARY KEY, aplicada_en TEXT NOT NULL);"
        "INSERT INTO schema_migrations_new(version, aplicada_en)"
        " SELECT version, CAST(aplicada_en AS TEXT)"
        " FROM schema_migrations;"
        "DROP TABLE schema_migrations;"
        "ALTER TABLE schema_migrations_new RENAME TO schema_migrations;"
        "COMMIT;";
    return vm_exec_script(db, script);
}

/* Carga la extension vec0 (sqlite-vec) si esta disponible: ruta de
 * SOMA_VEC0_PATH, o extensions/vec0.so junto al ejecutable (build/..)
 * o en el cwd. Sin extension, la recuperacion sigue con FTS+dims. */
static void vm_try_load_vec0(Vm *vm)
{
    char exe[4096];
    char rel[4096];
    const char *candidates[3];
    const char *env = getenv("SOMA_VEC0_PATH");
    candidates[0] = env;
    candidates[1] = NULL;
    candidates[2] = "extensions/vec0.so";
    ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    if (n > 0) {
        exe[n] = '\0';
        char *slash = strrchr(exe, '/');
        if (slash != NULL) {
            *slash = '\0';
            size_t el = strlen(exe);
            if (el + 22 < sizeof(rel)) {
                memcpy(rel, exe, el);
                memcpy(rel + el, "/../extensions/vec0.so", 22);
                rel[el + 22] = '\0';
                candidates[1] = rel;
            }
        }
    }
    for (int i = 0; i < 3; ++i) {
        if (candidates[i] == NULL || candidates[i][0] == '\0') continue;
        char *err = NULL;
        if (sqlite3_load_extension(vm->db, candidates[i], NULL, &err)
            == VM_SQLITE_OK) {
            vm->vec0_loaded = 1;
            if (err != NULL) sqlite3_free(err);
            return;
        }
        if (err != NULL) sqlite3_free(err);
    }
}

static Vm *vm_create_internal(const char *db_path, int readonly)
{
    Vm *vm = (Vm *)calloc(1, sizeof(Vm));
    if (vm == NULL) {
        return NULL;
    }
    vm->dopamine = 1.0;
    vm->free_text = -1;
    vm->free_coll = -1;
    vm->heap_gc_at = VM_HEAP_GC_MIN;
    vm->dt_ms = VM_DT_MS;
    vm->homeo_eta = 0.1;
    vm->homeo_tau_ms = 1000.0;
    vm->prune_w_threshold = 0.05;
    vm->replay_rng = 0x9E3779B97F4A7C15ULL;
    vm_seed(&vm->user_rng, 1.0);
    vm->elig_tau_ms = 500.0;
    /* SOMA_VM_SIN_ATAJO: el modo 3 por la via general (para comparar). */
    vm->sin_atajo = getenv("SOMA_VM_SIN_ATAJO") != NULL;
    const char *path = (db_path != NULL) ? db_path : ":memory:";
    vm->readonly = readonly;
    int orc = readonly
        ? sqlite3_open_v2(path, &vm->db, VM_SQLITE_OPEN_READONLY, NULL)
        : sqlite3_open(path, &vm->db);
    if (orc != VM_SQLITE_OK) {
        free(vm);
        return NULL;
    }
    vm_try_load_vec0(vm);
    if (!readonly) {
        /* Forma fisica literal: migra DBs de cortes anteriores antes
         * de crear el esquema vigente (idempotente en DBs nuevas). */
        if (vm_migrate_engrams_literal(vm->db) != 0 ||
            vm_migrate_core_literal(vm->db) != 0) {
            sqlite3_close(vm->db);
            free(vm);
            return NULL;
        }
        char *err = NULL;
        int rc = sqlite3_exec(vm->db,
            "CREATE TABLE IF NOT EXISTS engrams ("
            " id INTEGER PRIMARY KEY,"
            " contenido TEXT NOT NULL,"
            " saliencia REAL NOT NULL,"
            " brain_id TEXT NOT NULL DEFAULT 'default',"
            " tipo TEXT NOT NULL DEFAULT 'episodica'"
            "  CHECK (tipo IN ('episodica','semantica','procedimental',"
            "                   'asociativa','identidad','emocional')),"
            " procedencia TEXT,"
            " veces_acceso INTEGER NOT NULL DEFAULT 0,"
            " ultimo_acceso TEXT,"
            " creado_en TEXT NOT NULL DEFAULT '',"
            " quien TEXT);"
            "CREATE TABLE IF NOT EXISTS scripts ("
            " id INTEGER PRIMARY KEY,"
            " brain_id TEXT NOT NULL REFERENCES brains(id),"
            " nombre TEXT NOT NULL,"
            " UNIQUE (brain_id, nombre));"
            "CREATE TABLE IF NOT EXISTS consolidations ("
            " id INTEGER PRIMARY KEY,"
            " brain_id TEXT REFERENCES brains(id),"
            " session_id TEXT REFERENCES sessions(id),"
            " entradas INTEGER NOT NULL,"
            " fusiones INTEGER NOT NULL,"
            " promociones INTEGER NOT NULL,"
            " podas INTEGER NOT NULL,"
            " ts TEXT NOT NULL,"
            " detalle_json TEXT NOT NULL DEFAULT '{}');"
            "CREATE TABLE IF NOT EXISTS snapshot_neurons ("
            " brain TEXT NOT NULL, idx INTEGER NOT NULL,"
            " tau_m REAL NOT NULL, v_rest REAL NOT NULL,"
            " v_thresh REAL NOT NULL, v_reset REAL NOT NULL,"
            " r_m REAL NOT NULL, v REAL NOT NULL, i_ext REAL NOT NULL,"
            " spike_count INTEGER NOT NULL,"
            " kind INTEGER DEFAULT 0,"
            " izh_a REAL DEFAULT 0.02, izh_b REAL DEFAULT 0.2,"
            " izh_c REAL DEFAULT -65.0, izh_d REAL DEFAULT 8.0,"
            " izh_v REAL DEFAULT -70.0, izh_u REAL DEFAULT 0.0,"
            " adex_delta_t REAL DEFAULT 2.0, adex_tau_w REAL DEFAULT 30.0,"
            " adex_a REAL DEFAULT 2.0, adex_b REAL DEFAULT 60.0,"
            " adex_v REAL DEFAULT -70.0, adex_w REAL DEFAULT 0.0,"
            " hh_v REAL DEFAULT -65.0, hh_m REAL DEFAULT 0.0,"
            " hh_h REAL DEFAULT 0.0, hh_n REAL DEFAULT 0.0,"
            " multi_tau_d REAL DEFAULT 20.0,"
            " multi_v_rest_d REAL DEFAULT -70.0,"
            " multi_r_d REAL DEFAULT 100.0, multi_g_c REAL DEFAULT 10.0,"
            " multi_vs REAL DEFAULT -70.0, multi_vd REAL DEFAULT -70.0,"
            " multi_idend REAL DEFAULT 0.0,"
            " PRIMARY KEY(brain, idx));"
            "CREATE TABLE IF NOT EXISTS snapshot_synapses ("
            " brain TEXT NOT NULL, pre_idx INTEGER NOT NULL,"
            " post_idx INTEGER NOT NULL, delay REAL NOT NULL,"
            " conductance REAL NOT NULL, tau_rise REAL NOT NULL,"
            " tau_decay REAL NOT NULL, reversal REAL NOT NULL,"
            " w REAL NOT NULL, g REAL NOT NULL, g_rise REAL NOT NULL,"
            " is_basic INTEGER DEFAULT 0,"
            " active INTEGER DEFAULT 1,"
            " nmda INTEGER DEFAULT 0,"
            " rigidez REAL DEFAULT 0.0,"
            " syn_idx INTEGER NOT NULL,"
            " PRIMARY KEY(brain, syn_idx));"
            "CREATE TABLE IF NOT EXISTS sessions ("
            " id TEXT PRIMARY KEY,"
            " brain_id TEXT NOT NULL REFERENCES brains(id),"
            " inicio TEXT NOT NULL, fin TEXT,"
            " estado TEXT NOT NULL DEFAULT 'abierta'"
            "  CHECK (estado IN ('abierta','cerrada','abortada')),"
            " version_inicio INTEGER NOT NULL, pid INTEGER, host TEXT);"
            "CREATE TABLE IF NOT EXISTS script_versions ("
            " id INTEGER PRIMARY KEY,"
            " script_id INTEGER NOT NULL REFERENCES scripts(id),"
            " version INTEGER NOT NULL, fuente TEXT NOT NULL,"
            " bytecode BLOB, hash TEXT NOT NULL,"
            " padre_hash TEXT, procedencia TEXT,"
            " capacidades_json TEXT NOT NULL DEFAULT '[]',"
            " aprobado INTEGER NOT NULL DEFAULT 0"
            "  CHECK (aprobado IN (0,1)),"
            " creado_en TEXT NOT NULL,"
            " UNIQUE (script_id, version));"
            "CREATE TABLE IF NOT EXISTS engram_links ("
            " e1 INTEGER NOT NULL, e2 INTEGER NOT NULL,"
            " weight REAL NOT NULL);"
            "CREATE TABLE IF NOT EXISTS recalls ("
            " id INTEGER PRIMARY KEY,"
            " session_id TEXT REFERENCES sessions(id),"
            " consulta TEXT NOT NULL, limite INTEGER NOT NULL,"
            " candidatos_json TEXT NOT NULL,"
            " elegidos_json TEXT NOT NULL,"
            " usado INTEGER NOT NULL DEFAULT 0"
            "  CHECK (usado IN (0,1)),"
            " ts TEXT NOT NULL);"
            "CREATE TABLE IF NOT EXISTS brains ("
            " id TEXT PRIMARY KEY, nombre TEXT NOT NULL,"
            " version INTEGER NOT NULL DEFAULT 1,"
            " dim_embedding INTEGER NOT NULL DEFAULT 64"
            "  CHECK (dim_embedding BETWEEN 8 AND 4096),"
            " creado_en TEXT NOT NULL, actualizado_en TEXT NOT NULL);"
            "CREATE TABLE IF NOT EXISTS engram_vectors ("
            " engram_id INTEGER PRIMARY KEY,"
            " dim INTEGER NOT NULL, vec BLOB NOT NULL);"
            /* --- Tablas del Apéndice B con semántica propia: registro
             * declarativo del snapshot (bodies/layers/neurons/
             * synapses/plasticity_rules), observabilidad
             * (metrics/audit_log) e índices de recuperación. Forma
             * fisica literal en brains/sessions/engrams; los ts de
             * las tablas del prototipo siguen REAL ms (desviacion
             * declarada frente al TEXT del diseño en esas tablas). */
            "CREATE TABLE IF NOT EXISTS schema_migrations ("
            " version INTEGER PRIMARY KEY, aplicada_en TEXT NOT NULL);"
            "CREATE TABLE IF NOT EXISTS bodies ("
            " id TEXT PRIMARY KEY,"
            " brain_id TEXT NOT NULL REFERENCES brains(id),"
            " nombre TEXT NOT NULL, programa TEXT NOT NULL,"
            " hash_programa TEXT NOT NULL,"
            " activo INTEGER NOT NULL DEFAULT 1 CHECK (activo IN (0,1)),"
            " UNIQUE (brain_id, nombre));"
            "CREATE TABLE IF NOT EXISTS layers ("
            " id INTEGER PRIMARY KEY,"
            " brain_id TEXT NOT NULL REFERENCES brains(id)"
            "   ON DELETE CASCADE,"
            " nombre TEXT NOT NULL,"
            " n_neuronas INTEGER NOT NULL CHECK (n_neuronas > 0),"
            " modelo TEXT NOT NULL DEFAULT 'LIF',"
            " params_json TEXT NOT NULL DEFAULT '{}',"
            " UNIQUE (brain_id, nombre));"
            "CREATE TABLE IF NOT EXISTS neurons ("
            " id INTEGER PRIMARY KEY,"
            " layer_id INTEGER NOT NULL REFERENCES layers(id)"
            "   ON DELETE CASCADE,"
            " indice INTEGER NOT NULL,"
            " params_json TEXT NOT NULL DEFAULT '{}',"
            " UNIQUE (layer_id, indice));"
            "CREATE TABLE IF NOT EXISTS synapses ("
            " id INTEGER PRIMARY KEY,"
            " brain_id TEXT NOT NULL REFERENCES brains(id)"
            "   ON DELETE CASCADE,"
            " pre INTEGER NOT NULL REFERENCES neurons(id)"
            "   ON DELETE CASCADE,"
            " post INTEGER NOT NULL REFERENCES neurons(id)"
            "   ON DELETE CASCADE,"
            " peso REAL NOT NULL DEFAULT 0.0,"
            " retardo_ms REAL NOT NULL DEFAULT 1.0 CHECK (retardo_ms >= 0),"
            " regla TEXT NOT NULL DEFAULT 'STDP',"
            " params_json TEXT NOT NULL DEFAULT '{}',"
            " UNIQUE (pre, post));"
            "CREATE INDEX IF NOT EXISTS idx_synapses_post"
            " ON synapses(post);"
            "CREATE INDEX IF NOT EXISTS idx_synapses_brain"
            " ON synapses(brain_id);"
            "CREATE TABLE IF NOT EXISTS plasticity_rules ("
            " id INTEGER PRIMARY KEY,"
            " brain_id TEXT NOT NULL REFERENCES brains(id)"
            "   ON DELETE CASCADE,"
            " nombre TEXT NOT NULL,"
            " params_json TEXT NOT NULL DEFAULT '{}',"
            " UNIQUE (brain_id, nombre));"
            "CREATE TABLE IF NOT EXISTS metrics ("
            " id INTEGER PRIMARY KEY,"
            " session_id TEXT REFERENCES sessions(id),"
            " nombre TEXT NOT NULL, valor REAL NOT NULL,"
            " unidad TEXT, ts TEXT NOT NULL);"
            "CREATE TABLE IF NOT EXISTS audit_log ("
            " id INTEGER PRIMARY KEY, ts TEXT NOT NULL,"
            " session_id TEXT,"
            " actor TEXT NOT NULL, accion TEXT NOT NULL,"
            " objeto TEXT, detalle_json TEXT NOT NULL DEFAULT '{}');"
            "CREATE TABLE IF NOT EXISTS engram_dims ("
            " engram_id INTEGER NOT NULL, dim INTEGER NOT NULL,"
            " weight REAL NOT NULL,"
            " PRIMARY KEY (engram_id, dim));"
            "CREATE INDEX IF NOT EXISTS idx_engram_dims_dim"
            " ON engram_dims(dim);"
            "CREATE TABLE IF NOT EXISTS embed_meta ("
            " key TEXT PRIMARY KEY, value TEXT NOT NULL);"
            "CREATE VIRTUAL TABLE IF NOT EXISTS engrams_fts"
            " USING fts5(contenido);"
            /* DROP+CREATE en cada apertura: repara triggers de DBs
             * creadas por un corte anterior con otra sintaxis. */
            "DROP TRIGGER IF EXISTS trg_engrams_fts_ai;"
            "DROP TRIGGER IF EXISTS trg_engrams_fts_ad;"
            "DROP TRIGGER IF EXISTS trg_engrams_fts_au;"
            "CREATE TRIGGER trg_engrams_fts_ai"
            " AFTER INSERT ON engrams BEGIN"
            " INSERT INTO engrams_fts(rowid, contenido)"
            " VALUES(new.id, new.contenido); END;"
            "CREATE TRIGGER trg_engrams_fts_ad"
            " AFTER DELETE ON engrams BEGIN"
            " DELETE FROM engrams_fts WHERE rowid=old.id; END;"
            "CREATE TRIGGER trg_engrams_fts_au"
            " AFTER UPDATE OF contenido ON engrams BEGIN"
            " DELETE FROM engrams_fts WHERE rowid=old.id;"
            " INSERT INTO engrams_fts(rowid, contenido)"
            " VALUES(new.id, new.contenido); END;",
            NULL, NULL, &err);
        if (rc != VM_SQLITE_OK) {
            if (err != NULL) {
                fprintf(stderr, "esquema VM: %s\n", err);
                sqlite3_free(err);
            }
            sqlite3_close(vm->db);
            free(vm);
            return NULL;
        }
        /* Migraciones para DBs creadas por cortes anteriores. */
        {
            static const char *migrations[] = {
                "ALTER TABLE scripts ADD COLUMN hash TEXT;",
                "ALTER TABLE scripts ADD COLUMN version INTEGER DEFAULT 1;",
                "ALTER TABLE snapshot_neurons ADD COLUMN kind INTEGER DEFAULT 0;",
                "ALTER TABLE snapshot_neurons ADD COLUMN izh_a REAL DEFAULT 0.02;",
                "ALTER TABLE snapshot_neurons ADD COLUMN izh_b REAL DEFAULT 0.2;",
                "ALTER TABLE snapshot_neurons ADD COLUMN izh_c REAL DEFAULT -65.0;",
                "ALTER TABLE snapshot_neurons ADD COLUMN izh_d REAL DEFAULT 8.0;",
                "ALTER TABLE snapshot_neurons ADD COLUMN izh_v REAL DEFAULT -70.0;",
                "ALTER TABLE snapshot_neurons ADD COLUMN izh_u REAL DEFAULT 0.0;",
                "ALTER TABLE snapshot_synapses ADD COLUMN is_basic INTEGER DEFAULT 0;",
                "ALTER TABLE consolidations ADD COLUMN replayed INTEGER DEFAULT 0;",
                "ALTER TABLE scripts ADD COLUMN parent_hash TEXT;",
                "ALTER TABLE scripts ADD COLUMN author TEXT;",
                "ALTER TABLE script_versions ADD COLUMN parent_hash TEXT;",
                "ALTER TABLE script_versions ADD COLUMN author TEXT;",
                "ALTER TABLE snapshot_neurons ADD COLUMN adex_delta_t REAL DEFAULT 2.0;",
                "ALTER TABLE snapshot_neurons ADD COLUMN adex_tau_w REAL DEFAULT 30.0;",
                "ALTER TABLE snapshot_neurons ADD COLUMN adex_a REAL DEFAULT 2.0;",
                "ALTER TABLE snapshot_neurons ADD COLUMN adex_b REAL DEFAULT 60.0;",
                "ALTER TABLE snapshot_neurons ADD COLUMN adex_v REAL DEFAULT -70.0;",
                "ALTER TABLE snapshot_neurons ADD COLUMN adex_w REAL DEFAULT 0.0;",
                "ALTER TABLE snapshot_neurons ADD COLUMN hh_v REAL DEFAULT -65.0;",
                "ALTER TABLE snapshot_neurons ADD COLUMN hh_m REAL DEFAULT 0.0;",
                "ALTER TABLE snapshot_neurons ADD COLUMN hh_h REAL DEFAULT 0.0;",
                "ALTER TABLE snapshot_neurons ADD COLUMN hh_n REAL DEFAULT 0.0;",
                "ALTER TABLE snapshot_neurons ADD COLUMN multi_tau_d REAL DEFAULT 20.0;",
                "ALTER TABLE snapshot_neurons ADD COLUMN multi_v_rest_d REAL DEFAULT -70.0;",
                "ALTER TABLE snapshot_neurons ADD COLUMN multi_r_d REAL DEFAULT 100.0;",
                "ALTER TABLE snapshot_neurons ADD COLUMN multi_g_c REAL DEFAULT 10.0;",
                "ALTER TABLE snapshot_neurons ADD COLUMN multi_vs REAL DEFAULT -70.0;",
                "ALTER TABLE snapshot_neurons ADD COLUMN multi_vd REAL DEFAULT -70.0;",
                "ALTER TABLE snapshot_neurons ADD COLUMN multi_idend REAL DEFAULT 0.0;",
                "ALTER TABLE snapshot_synapses ADD COLUMN active INTEGER DEFAULT 1;",
                "ALTER TABLE snapshot_synapses ADD COLUMN nmda INTEGER DEFAULT 0;",
                "ALTER TABLE snapshot_synapses ADD COLUMN rigidez REAL DEFAULT 0.0;",
                "ALTER TABLE engrams ADD COLUMN brain_id TEXT NOT NULL DEFAULT 'default';",
                "ALTER TABLE engrams ADD COLUMN tipo TEXT NOT NULL DEFAULT 'episodica'"
                " CHECK (tipo IN ('episodica','semantica','procedimental',"
                "                 'asociativa','identidad','emocional'));",
                "ALTER TABLE engrams ADD COLUMN procedencia TEXT;",
                "ALTER TABLE engrams ADD COLUMN veces_acceso INTEGER NOT NULL DEFAULT 0;",
                "ALTER TABLE engrams ADD COLUMN ultimo_acceso REAL;",
                "ALTER TABLE engrams ADD COLUMN creado_en REAL NOT NULL DEFAULT 0;",
            };
            for (size_t i = 0; i < sizeof(migrations) / sizeof(migrations[0]); ++i) {
                char *merr = NULL;
                sqlite3_exec(vm->db, migrations[i], NULL, NULL, &merr);
                if (merr != NULL) sqlite3_free(merr); /* duplicada: ok */
            }
        }
        if (vm_migrate_prototype_tables(vm->db) != 0 ||
            vm_migrate_aplicada_en(vm->db) != 0 ||
            vm_migrate_snapshot_syn_idx(vm->db) != 0) {
            sqlite3_close(vm->db);
            free(vm);
            return NULL;
        }
        /* Quien dijo cada recuerdo (memoria episodica). Va despues de las
         * migraciones literales, que rehacen engrams sin esta columna; si
         * ya existe, el ALTER falla y no pasa nada. */
        vm_exec_quiet(vm->db, "ALTER TABLE engrams ADD COLUMN quien TEXT;");
        vm_exec_quiet(vm->db,
                      "CREATE INDEX IF NOT EXISTS idx_recalls_session"
                      " ON recalls(session_id, ts);");
        /* Ensure primero: si el algoritmo cambio recomputa todo de una
         * vez; backfill despues solo rellena huecos puntuales. */
        vm_embed_ensure_current(vm->db);
        vm_backfill_vectors(vm->db);
        /* Backfill del indice FTS5 para DBs anteriores a su creacion. */
        {
            char *ferr = NULL;
            sqlite3_exec(vm->db,
                "INSERT INTO engrams_fts(rowid, contenido) "
                "SELECT id, contenido FROM engrams "
                "WHERE id NOT IN (SELECT rowid FROM engrams_fts);",
                NULL, NULL, &ferr);
            if (ferr != NULL) sqlite3_free(ferr);
        }
        /* Tabla virtual vec0 (sqlite-vec) si la extension cargo:
         * indice vectorial real, con backfill desde engram_vectors. */
        if (vm->vec0_loaded) {
            char *verr = NULL;
            /* vec0 no admite INSERT OR REPLACE: los vectores de una version
             * anterior se borran y se copian de nuevo. */
            int stale = !vm_embed_is_current(vm->db, "vec0_version");
            int vrc = sqlite3_exec(vm->db, stale
                ? "BEGIN;"
                  "CREATE VIRTUAL TABLE IF NOT EXISTS engram_vec"
                  " USING vec0(embedding float[64]);"
                  "DELETE FROM engram_vec;"
                  "INSERT INTO engram_vec(rowid, embedding)"
                  " SELECT engram_id, vec FROM engram_vectors;"
                  "COMMIT;"
                : "CREATE VIRTUAL TABLE IF NOT EXISTS engram_vec"
                " USING vec0(embedding float[64]);"
                "INSERT OR IGNORE INTO engram_vec(rowid, embedding)"
                " SELECT engram_id, vec FROM engram_vectors v"
                " WHERE NOT EXISTS"
                "  (SELECT 1 FROM engram_vec e WHERE e.rowid=v.engram_id);",
                NULL, NULL, &verr);
            if (verr != NULL) sqlite3_free(verr);
            if (vrc != VM_SQLITE_OK) {
                if (stale) vm_exec_quiet(vm->db, "ROLLBACK;");
                vm->vec0_loaded = 0;
            } else if (stale) {
                vm_embed_mark_current(vm->db, "vec0_version");
            }
        }
        /* Registro de migraciones aplicadas (INV6). */
        {
            char *merr2 = NULL;
            char now[40];
            char sqlbuf[256];
            vm_now_text(now, sizeof(now));
            snprintf(sqlbuf, sizeof(sqlbuf),
                     "INSERT OR IGNORE INTO schema_migrations(version,"
                     " aplicada_en) VALUES(1, '%s'), (2, '%s');", now, now);
            sqlite3_exec(vm->db, sqlbuf, NULL, NULL, &merr2);
            if (merr2 != NULL) sqlite3_free(merr2);
        }
    }
    {
        char *perr = NULL;
        sqlite3_exec(vm->db, "PRAGMA foreign_keys=ON;", NULL, NULL, &perr);
        if (perr != NULL) sqlite3_free(perr);
    }
    vm->db_path = (char *)malloc(strlen(path) + 1);
    if (vm->db_path == NULL) {
        sqlite3_close(vm->db);
        free(vm);
        return NULL;
    }
    strcpy(vm->db_path, path);
    return vm;
}

Vm *vm_create(const char *db_path)
{
    return vm_create_internal(db_path, 0);
}

Vm *vm_create_readonly(const char *db_path)
{
    return vm_create_internal(db_path, 1);
}

/* Marca como abortada la sesion que este Vm deja abierta al terminar (el
 * programa fallo o no llamo a cerrar_sesion): si no, bloquearia el cuerpo
 * para siempre. */
static void vm_abort_open_session(Vm *vm)
{
    if (vm->db == NULL || vm->session_id == 0) return;
    sqlite3_stmt *stmt = NULL;
    if (sqlite3_prepare_v2(vm->db,
            "UPDATE sessions SET estado='abortada', fin=?2"
            " WHERE id=?1 AND estado='abierta';", -1, &stmt, NULL)
            != VM_SQLITE_OK || stmt == NULL) {
        return;
    }
    char id_text[32];
    char fin_text[40];
    snprintf(id_text, sizeof(id_text), "%ld", vm->session_id);
    vm_now_text(fin_text, sizeof(fin_text));
    sqlite3_bind_text(stmt, 1, id_text, -1, VM_SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 2, fin_text, -1, VM_SQLITE_TRANSIENT);
    sqlite3_step(stmt);
    sqlite3_finalize(stmt);
    vm->session_id = 0;
}

void vm_destroy(Vm *vm)
{
    if (vm == NULL) {
        return;
    }
    if (vm->db != NULL) {
        if (vm->in_tx) {
            char *err = NULL;
            sqlite3_exec(vm->db, "ROLLBACK;", NULL, NULL, &err);
            if (err != NULL) sqlite3_free(err);
        }
        vm_abort_open_session(vm);
        sqlite3_close(vm->db);
    }
    for (size_t i = 0; i < vm->n_colls; ++i) {
        free(vm->colls[i]->keys);
        free(vm->colls[i]->vals);
        free(vm->colls[i]->slots);
        free(vm->colls[i]);
    }
    free(vm->colls);
    for (int i = 0; i < vm->n_globals; ++i) {
        free(vm->global_names[i]);
    }
    for (size_t i = 0; i < vm->n_texts; ++i) {
        free(vm->texts[i].data);
    }
    free(vm->texts);
    vm_free_network(vm);
    lex_close(vm->lexicon);
    free(vm->fuente);
    free(vm->session_brain);
    free(vm->db_path);
    free(vm);
}

const char *vm_error(const Vm *vm)
{
    return (vm != NULL) ? vm->error : "vm nula";
}

int vm_error_position(const Vm *vm, int *line, int *column)
{
    if (vm == NULL || vm->error_line <= 0) return 0;
    if (line != NULL) *line = vm->error_line;
    if (column != NULL) *column = vm->error_column;
    return 1;
}

const char *vm_error_file(const Vm *vm)
{
    return (vm != NULL && vm->error_line > 0) ? vm->error_file : NULL;
}

/* --- Valores de la pila ------------------------------------------------
 * Un valor es un double. Los textos y las colecciones viajan como un NaN
 * con etiqueta propia en los 16 bits altos y el indice en vm->texts o
 * vm->colls en los 32 bajos; ningun calculo produce esa etiqueta y vm_push normaliza los NaN que llegan de
 * fuera (strtod acepta "nan(...)"), asi que no se pueden falsificar.
 *
 * vm_pop solo entrega numeros: una operacion numerica que reciba un texto
 * falla con un mensaje claro. Las que aceptan ambos usan vm_pop_value. */
#define VM_TEXT_TAG 0x7FFCULL
#define VM_COLL_TAG 0x7FFDULL
/* nulo: «ningun valor». Es falso en una condicion, solo es igual a si mismo
 * y operar con el (sumar, ordenar, usarlo de clave) es un error. */
#define VM_NULL_TAG 0x7FFEULL

static unsigned long long vm_tag(double value)
{
    unsigned long long bits;
    memcpy(&bits, &value, sizeof(bits));
    return bits >> 48;
}

static int vm_is_text(double value)
{
    return vm_tag(value) == VM_TEXT_TAG;
}

static int vm_is_collection(double value)
{
    return vm_tag(value) == VM_COLL_TAG;
}

static int vm_is_null(double value)
{
    return vm_tag(value) == VM_NULL_TAG;
}

static double vm_null(void)
{
    unsigned long long bits = VM_NULL_TAG << 48;
    double value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static double vm_tagged(unsigned long long tag, size_t index)
{
    unsigned long long bits = (tag << 48) | (unsigned long long)index;
    double value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static VmCollection *vm_collection_of(const Vm *vm, double value)
{
    unsigned long long bits;
    if (!vm_is_collection(value)) return NULL;
    memcpy(&bits, &value, sizeof(bits));
    size_t index = (size_t)(bits & 0xFFFFFFFFULL);
    if (index >= vm->n_colls || !vm->colls[index]->live) return NULL;
    return vm->colls[index];
}

static VmText *vm_text_of(const Vm *vm, double value)
{
    unsigned long long bits;
    if (!vm_is_text(value)) return NULL;
    memcpy(&bits, &value, sizeof(bits));
    size_t index = (size_t)(bits & 0xFFFFFFFFULL);
    if (index >= vm->n_texts || vm->texts[index].data == NULL) return NULL;
    return &vm->texts[index];
}

static int vm_push_value(Vm *vm, double value)
{
    if (vm->sp >= VM_STACK_MAX) {
        return vm_fail(vm, "pila llena");
    }
    vm->stack[vm->sp++] = value;
    return 0;
}

static int vm_push(Vm *vm, double value)
{
    return vm_push_value(vm, vm_is_text(value) || vm_is_collection(value) ||
                                 vm_is_null(value) ? (double)NAN : value);
}

static int vm_pop_value(Vm *vm, double *out)
{
    if (vm->sp <= 0) {
        return vm_fail(vm, "stack underflow");
    }
    *out = vm->stack[--vm->sp];
    return 0;
}

static int vm_pop(Vm *vm, double *out)
{
    if (vm_pop_value(vm, out) != 0) return -1;
    if (vm_is_text(*out)) {
        return vm_fail(vm, "se esperaba un numero y se recibio un texto");
    }
    if (vm_is_collection(*out)) {
        return vm_fail(vm, "se esperaba un numero y se recibio una lista o "
                           "un diccionario");
    }
    if (vm_is_null(*out)) {
        return vm_fail(vm, "se esperaba un numero y se recibio nulo");
    }
    return 0;
}

/* El puntero vale hasta la siguiente instruccion (alli puede recolectarse). */
static int vm_pop_text(Vm *vm, const char **out, size_t *out_len)
{
    double value;
    if (vm_pop_value(vm, &value) != 0) return -1;
    if (!vm_is_text(value)) {
        if (vm_is_null(value)) {
            return vm_fail(vm, "se esperaba un texto y se recibio nulo");
        }
        return vm_fail(vm, vm_is_collection(value)
            ? "se esperaba un texto y se recibio una lista o un diccionario"
            : "se esperaba un texto y se recibio un numero");
    }
    VmText *text = vm_text_of(vm, value);
    if (text == NULL) return vm_fail(vm, "texto no valido");
    *out = text->data;
    if (out_len != NULL) *out_len = text->len;
    return 0;
}

/* Verdad de un valor: 0 y lo que esta vacio son falsos. */
static int vm_pop_truth(Vm *vm, int *out)
{
    double value;
    if (vm_pop_value(vm, &value) != 0) return -1;
    if (vm_is_text(value)) {
        const VmText *text = vm_text_of(vm, value);
        *out = (text != NULL && text->len > 0);
    } else if (vm_is_collection(value)) {
        const VmCollection *coll = vm_collection_of(vm, value);
        *out = (coll != NULL && coll->len > 0);
    } else if (vm_is_null(value)) {
        *out = 0;
    } else {
        *out = (value != 0.0);
    }
    return 0;
}

/* Crea un texto y se queda con `data` (de malloc), tambien si falla. */
static int vm_new_text_owned(Vm *vm, char *data, size_t len, double *out)
{
    if (data == NULL) return vm_fail(vm, "sin memoria para textos");
    if (len > VM_MAX_TEXT_LEN) {
        free(data);
        return vm_fail(vm, "texto demasiado largo (maximo 1 MiB)");
    }
    size_t index;
    if (vm->free_text >= 0) {
        index = (size_t)vm->free_text;
        vm->free_text = vm->texts[index].next_free;
    } else {
        if (vm->n_texts == vm->cap_texts) {
            size_t cap = (vm->cap_texts == 0) ? 64 : vm->cap_texts * 2;
            VmText *grown = (VmText *)realloc(vm->texts, cap * sizeof(VmText));
            if (grown == NULL) {
                free(data);
                return vm_fail(vm, "sin memoria para textos");
            }
            vm->texts = grown;
            vm->cap_texts = cap;
        }
        index = vm->n_texts++;
    }
    vm->texts[index].data = data;
    vm->texts[index].len = len;
    vm->texts[index].marked = 0;
    vm->heap_bytes += len + 1 + sizeof(VmText);
    *out = vm_tagged(VM_TEXT_TAG, index);
    return 0;
}

static int vm_new_text(Vm *vm, const char *text, size_t len, double *out)
{
    char *copy = (char *)malloc(len + 1);
    if (copy != NULL) {
        memcpy(copy, text, len);
        copy[len] = '\0';
    }
    return vm_new_text_owned(vm, copy, len, out);
}

/* Si la pila esta llena quedan sin referencias: los libera el recolector. */
static int vm_push_text_owned(Vm *vm, char *data, size_t len)
{
    double value;
    if (vm_new_text_owned(vm, data, len, &value) != 0) return -1;
    return vm_push_value(vm, value);
}

static int vm_push_text(Vm *vm, const char *text, size_t len)
{
    double value;
    if (vm_new_text(vm, text, len, &value) != 0) return -1;
    return vm_push_value(vm, value);
}

static int vm_collection_reserve(Vm *vm, VmCollection *coll, size_t needed)
{
    if (needed <= coll->cap) return 0;
    if (needed > VM_MAX_HEAP_BYTES / sizeof(double)) {
        return vm_fail(vm, "lista demasiado grande");
    }
    size_t cap = (coll->cap == 0) ? 4 : coll->cap * 2;
    if (cap < needed) cap = needed;
    for (int i = 0; i <= coll->is_dict; ++i) {
        double **array = (i == 0) ? &coll->vals : &coll->keys;
        double *grown = (double *)realloc(*array, cap * sizeof(double));
        if (grown == NULL) return vm_fail(vm, "sin memoria para listas");
        *array = grown;
        vm->heap_bytes += (cap - coll->cap) * sizeof(double);
    }
    coll->cap = cap;
    return 0;
}

/* Marca textos y colecciones; estas quedan en la lista `pending` para
 * recorrerlas despues, sin recursion aunque haya ciclos. */
static void vm_mark_values(Vm *vm, const double *values, size_t n,
                           long *pending)
{
    for (size_t i = 0; i < n; ++i) {
        VmText *text = vm_text_of(vm, values[i]);
        VmCollection *coll = vm_collection_of(vm, values[i]);
        if (text != NULL) text->marked = 1;
        if (coll != NULL && !coll->marked) {
            unsigned long long bits;
            memcpy(&bits, &values[i], sizeof(bits));
            coll->marked = 1;
            coll->next_marked = *pending;
            *pending = (long)(bits & 0xFFFFFFFFULL);
        }
    }
}

/* Marcado y barrido. Solo se llama entre instrucciones, cuando todo valor
 * vivo esta en la pila, los locales, las globales o una coleccion viva. Los
 * locales de marcos ya cerrados se marcan tambien: retienen algo de mas,
 * pero nunca apuntan a un hueco reciclado. */
static void vm_collect(Vm *vm)
{
    long pending = -1;
    vm_mark_values(vm, vm->stack, (size_t)vm->sp, &pending);
    vm_mark_values(vm, vm->locals, VM_MAX_LOCALS, &pending);
    vm_mark_values(vm, vm->global_values, (size_t)vm->n_globals, &pending);
    while (pending >= 0) {
        const VmCollection *coll = vm->colls[pending];
        pending = coll->next_marked;
        vm_mark_values(vm, coll->vals, coll->len, &pending);
        if (coll->is_dict) vm_mark_values(vm, coll->keys, coll->len, &pending);
    }
    for (size_t i = 0; i < vm->n_colls; ++i) {
        VmCollection *coll = vm->colls[i];
        if (!coll->live) continue;
        if (coll->marked) {
            coll->marked = 0;
            continue;
        }
        vm->heap_bytes -= sizeof(VmCollection) +
            coll->cap * sizeof(double) * (coll->is_dict ? 2 : 1) +
            coll->n_slots * sizeof(unsigned);
        free(coll->keys);
        free(coll->vals);
        free(coll->slots);
        memset(coll, 0, sizeof(*coll));
        coll->next_free = vm->free_coll;
        vm->free_coll = (long)i;
    }
    for (size_t i = 0; i < vm->n_texts; ++i) {
        VmText *text = &vm->texts[i];
        if (text->data == NULL) continue;
        if (text->marked) {
            text->marked = 0;
            continue;
        }
        vm->heap_bytes -= text->len + 1 + sizeof(VmText);
        free(text->data);
        text->data = NULL;
        text->next_free = vm->free_text;
        vm->free_text = (long)i;
    }
    vm->heap_gc_at = vm->heap_bytes * 2;
    if (vm->heap_gc_at < VM_HEAP_GC_MIN) vm->heap_gc_at = VM_HEAP_GC_MIN;
    if (vm->heap_gc_at > VM_MAX_HEAP_BYTES) {
        vm->heap_gc_at = VM_MAX_HEAP_BYTES;
    }
}

const char *vm_stack_top_text(const Vm *vm)
{
    if (vm == NULL || vm->sp <= 0) return NULL;
    const VmText *text = vm_text_of(vm, vm->stack[vm->sp - 1]);
    return (text != NULL) ? text->data : NULL;
}

int vm_stack_top(const Vm *vm, double *out)
{
    if (vm == NULL || out == NULL || vm->sp <= 0 ||
        vm_is_text(vm->stack[vm->sp - 1]) ||
        vm_is_collection(vm->stack[vm->sp - 1])) {
        return -1;
    }
    *out = vm->stack[vm->sp - 1];
    return 0;
}

static const char *const VM_ENGRAM_TIPOS[6] = {
    "episodica", "semantica", "procedimental",
    "asociativa", "identidad", "emocional"
};

/* Cuerpo al que pertenece la memoria que se guarda y se busca: el de la
 * sesion abierta o "default". Cada cuerpo solo ve sus propios recuerdos. */
static const char *vm_brain(const Vm *vm)
{
    return vm->session_brain != NULL ? vm->session_brain : "default";
}

static int vm_mem_store(Vm *vm, const char *text, double score,
                        const char *tipo)
{
    char procedencia[64];
    const char *proc = NULL;
    if (vm->session_id != 0) {
        snprintf(procedencia, sizeof(procedencia), "session:%ld",
                 vm->session_id);
        proc = procedencia;
    }
    sqlite3_stmt *stmt = NULL;
    int rc = sqlite3_prepare_v2(vm->db,
        "INSERT INTO engrams(contenido, saliencia, brain_id, tipo, procedencia,"
        " veces_acceso, creado_en, quien) VALUES(?1, ?2, ?3, ?4, ?5, 0, ?6,"
        " ?7);",
        -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) {
        return vm_fail(vm, "sqlite: prepare INSERT");
    }
    sqlite3_bind_text(stmt, 1, text, -1, VM_SQLITE_TRANSIENT);
    sqlite3_bind_double(stmt, 2, score);
    sqlite3_bind_text(stmt, 3, vm_brain(vm), -1, VM_SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 4, tipo, -1, VM_SQLITE_TRANSIENT);
    if (proc != NULL) {
        sqlite3_bind_text(stmt, 5, proc, -1, VM_SQLITE_TRANSIENT);
    } else {
        sqlite3_bind_null(stmt, 5);
    }
    {
        char tbuf[64];
        vm_now_text(tbuf, sizeof(tbuf));
        sqlite3_bind_text(stmt, 6, tbuf, -1, VM_SQLITE_TRANSIENT);
    }
    if (vm->fuente != NULL) {
        sqlite3_bind_text(stmt, 7, vm->fuente, -1, VM_SQLITE_TRANSIENT);
    } else {
        sqlite3_bind_null(stmt, 7);
    }
    rc = sqlite3_step(stmt);
    sqlite3_finalize(stmt);
    if (rc != VM_SQLITE_DONE) {
        return vm_fail(vm, "sqlite: INSERT");
    }
    if (vm_store_vector(vm->db, sqlite3_last_insert_rowid(vm->db), text) != 0) {
        return vm_fail(vm, "sqlite: guardar vector");
    }
    return 0;
}

/* Contadores de acceso (ultimo_acceso/veces_acceso): best-effort. */
static void vm_touch_engram(Vm *vm, long long id)
{
    sqlite3_stmt *stmt = NULL;
    int rc = sqlite3_prepare_v2(vm->db,
        "UPDATE engrams SET veces_acceso=veces_acceso+1,"
        " ultimo_acceso=?2 WHERE id=?1;", -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) return;
    sqlite3_bind_double(stmt, 1, (double)id);
    {
        char tbuf[64];
        vm_now_text(tbuf, sizeof(tbuf));
        sqlite3_bind_text(stmt, 2, tbuf, -1, VM_SQLITE_TRANSIENT);
    }
    sqlite3_step(stmt);
    sqlite3_finalize(stmt);
}

/* Fila literal de recalls (una por operacion de recuperacion):
 * candidatos/elegidos como JSON de ids, ts TEXT, sesion si la hay. */
static void vm_log_recall(Vm *vm, const char *query, long limite,
                          const char *cand_json, const char *elegidos_json,
                          int usado)
{
    char tbuf[64];
    vm_now_text(tbuf, sizeof(tbuf));
    sqlite3_stmt *stmt = NULL;
    int rc = sqlite3_prepare_v2(vm->db,
        "INSERT INTO recalls(session_id, consulta, limite,"
        " candidatos_json, elegidos_json, usado, ts)"
        " VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7);", -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) return;
    if (vm->session_id != 0) {
        char idbuf[32];
        snprintf(idbuf, sizeof(idbuf), "%ld", vm->session_id);
        sqlite3_bind_text(stmt, 1, idbuf, -1, VM_SQLITE_TRANSIENT);
    } else {
        sqlite3_bind_null(stmt, 1);
    }
    sqlite3_bind_text(stmt, 2, query, -1, VM_SQLITE_TRANSIENT);
    sqlite3_bind_double(stmt, 3, (double)limite);
    sqlite3_bind_text(stmt, 4, cand_json, -1, VM_SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 5, elegidos_json, -1, VM_SQLITE_TRANSIENT);
    sqlite3_bind_double(stmt, 6, usado ? 1.0 : 0.0);
    sqlite3_bind_text(stmt, 7, tbuf, -1, VM_SQLITE_TRANSIENT);
    sqlite3_step(stmt);
    sqlite3_finalize(stmt);
}

/* Apila el contenido del engrama `id` ("" si id < 0). */
static int vm_push_engram_text(Vm *vm, long long id)
{
    if (id < 0) return vm_push_text(vm, "", 0);
    sqlite3_stmt *stmt = NULL;
    int rc = sqlite3_prepare_v2(vm->db,
        "SELECT contenido FROM engrams WHERE id=?1;", -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) {
        return vm_fail(vm, "sqlite: prepare SELECT contenido");
    }
    sqlite3_bind_int64(stmt, 1, id);
    const char *text = "";
    if (sqlite3_step(stmt) == VM_SQLITE_ROW) {
        const char *found = (const char *)sqlite3_column_text(stmt, 0);
        if (found != NULL) text = found;
    }
    rc = vm_push_text(vm, text, strlen(text));
    sqlite3_finalize(stmt);
    return rc;
}

/* Recorre, del mas reciente al mas antiguo, los engramas que contienen query
 * sin distinguir mayusculas (LIKE solo las ignora en ASCII). Deja hasta
 * `max` scores en `scores` e ids en `ids` (puede ser NULL) y devuelve
 * cuantos hay, o -1 con el error puesto. */
static long vm_find_literal(Vm *vm, const char *query, long max,
                            double *scores, long long *ids)
{
    char *folded = vm_fold_case(query);
    sqlite3_stmt *stmt = NULL;
    if (folded == NULL) return vm_fail(vm, "sin memoria al recuperar");
    if (sqlite3_prepare_v2(vm->db,
            "SELECT id, saliencia, contenido FROM engrams WHERE brain_id=?1"
            " ORDER BY id DESC;",
            -1, &stmt, NULL) != VM_SQLITE_OK || stmt == NULL) {
        free(folded);
        return vm_fail(vm, "sqlite: prepare SELECT");
    }
    sqlite3_bind_text(stmt, 1, vm_brain(vm), -1, VM_SQLITE_TRANSIENT);
    long n = 0;
    int rc = VM_SQLITE_DONE;
    while (n < max && (rc = sqlite3_step(stmt)) == VM_SQLITE_ROW) {
        const char *text = sqlite3_column_text(stmt, 2);
        int found = vm_contains_folded(text != NULL ? text : "", folded);
        if (found < 0) {
            n = vm_fail(vm, "sin memoria al recuperar");
            break;
        }
        if (!found) continue;
        scores[n] = sqlite3_column_double(stmt, 1);
        if (ids != NULL) ids[n] = sqlite3_column_int64(stmt, 0);
        n++;
    }
    if (n >= 0 && n < max && rc != VM_SQLITE_DONE) {
        n = vm_fail(vm, "sqlite: leer engramas");
    }
    sqlite3_finalize(stmt);
    free(folded);
    return n;
}

/* Engrama mas reciente que contiene query: score (-1 si no hay) e id. */
static int vm_mem_recall(Vm *vm, const char *query, double *out,
                         long long *out_id)
{
    long long found_id = -1;
    *out = -1.0;
    if (vm_find_literal(vm, query, 1, out, &found_id) < 0) return -1;
    if (out_id != NULL) *out_id = found_id;
    if (found_id >= 0) vm_touch_engram(vm, found_id);

    /* Log de recuperacion (procedencia, §5.5). */
    {
        char jsonbuf[64];
        if (found_id >= 0) {
            snprintf(jsonbuf, sizeof(jsonbuf), "[%lld]", found_id);
        } else {
            snprintf(jsonbuf, sizeof(jsonbuf), "[]");
        }
        vm_log_recall(vm, query, 1, jsonbuf, jsonbuf, found_id >= 0);
    }
    return 0;
}

/* Asegura la fila brains(id) de un cuerpo (para FKs del registro). */
static void vm_ensure_brain(Vm *vm, const char *brain)
{
    char tbuf[64];
    vm_now_text(tbuf, sizeof(tbuf));
    sqlite3_stmt *stmt = NULL;
    int rc = sqlite3_prepare_v2(vm->db,
        "INSERT OR IGNORE INTO brains(id, nombre, version,"
        " dim_embedding, creado_en, actualizado_en)"
        " VALUES(?1, ?1, 0, 64, ?2, ?2);", -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) return;
    sqlite3_bind_text(stmt, 1, brain, -1, VM_SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 2, tbuf, -1, VM_SQLITE_TRANSIENT);
    sqlite3_step(stmt);
    sqlite3_finalize(stmt);
}

/* Log append-only de auditoria (INV6): best-effort, nunca derriba la
 * operacion auditada (p. ej. en BDs readonly antiguas sin la tabla). */
static void vm_audit_event(Vm *vm, const char *actor, const char *accion,
                           const char *objeto, const char *detalle_json)
{
    if (vm == NULL || vm->db == NULL || actor == NULL || accion == NULL) {
        return;
    }
    sqlite3_stmt *stmt = NULL;
    int rc = sqlite3_prepare_v2(vm->db,
        "INSERT INTO audit_log(ts, session_id, actor, accion, objeto,"
        " detalle_json) VALUES(?1, ?2, ?3, ?4, ?5, ?6);",
        -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) return;
    {
        char tbuf[64];
        vm_now_text(tbuf, sizeof(tbuf));
        sqlite3_bind_text(stmt, 1, tbuf, -1, VM_SQLITE_TRANSIENT);
    }
    if (vm->session_id != 0) {
        char idbuf[32];
        snprintf(idbuf, sizeof(idbuf), "%ld", vm->session_id);
        sqlite3_bind_text(stmt, 2, idbuf, -1, VM_SQLITE_TRANSIENT);
    } else {
        sqlite3_bind_null(stmt, 2);
    }
    sqlite3_bind_text(stmt, 3, actor, -1, VM_SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 4, accion, -1, VM_SQLITE_TRANSIENT);
    if (objeto != NULL) {
        sqlite3_bind_text(stmt, 5, objeto, -1, VM_SQLITE_TRANSIENT);
    } else {
        sqlite3_bind_null(stmt, 5);
    }
    sqlite3_bind_text(stmt, 6,
                      detalle_json != NULL ? detalle_json : "{}",
                      -1, VM_SQLITE_TRANSIENT);
    sqlite3_step(stmt);
    sqlite3_finalize(stmt);
}

static void vm_record_metric(Vm *vm, const char *nombre, double valor,
                             const char *unidad)
{
    if (vm == NULL || vm->db == NULL || nombre == NULL) return;
    sqlite3_stmt *stmt = NULL;
    int rc = sqlite3_prepare_v2(vm->db,
        "INSERT INTO metrics(session_id, nombre, valor, unidad, ts) "
        "VALUES(?1, ?2, ?3, ?4, ?5);", -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) return;
    if (vm->session_id != 0) {
        char idbuf[32];
        snprintf(idbuf, sizeof(idbuf), "%ld", vm->session_id);
        sqlite3_bind_text(stmt, 1, idbuf, -1, VM_SQLITE_TRANSIENT);
    } else {
        sqlite3_bind_null(stmt, 1);
    }
    sqlite3_bind_text(stmt, 2, nombre, -1, VM_SQLITE_TRANSIENT);
    sqlite3_bind_double(stmt, 3, valor);
    if (unidad != NULL) {
        sqlite3_bind_text(stmt, 4, unidad, -1, VM_SQLITE_TRANSIENT);
    } else {
        sqlite3_bind_null(stmt, 4);
    }
    {
        char tbuf[64];
        vm_now_text(tbuf, sizeof(tbuf));
        sqlite3_bind_text(stmt, 5, tbuf, -1, VM_SQLITE_TRANSIENT);
    }
    sqlite3_step(stmt);
    sqlite3_finalize(stmt);
}

static int vm_audit2(Vm *vm, long merged, long forgotten, long replayed)
{
    const char *brain = vm->session_brain != NULL ? vm->session_brain
                                                  : "default";
    vm_ensure_brain(vm, brain);
    char detalle[160];
    snprintf(detalle, sizeof(detalle),
             "{\"merged\":%ld,\"forgotten\":%ld,\"replayed\":%ld}",
             merged, forgotten, replayed);
    sqlite3_stmt *stmt = NULL;
    int rc = sqlite3_prepare_v2(vm->db,
        "INSERT INTO consolidations(brain_id, session_id, entradas,"
        " fusiones, promociones, podas, ts, detalle_json)"
        " VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8);",
        -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) {
        return vm_fail(vm, "sqlite: prepare auditoria");
    }
    sqlite3_bind_text(stmt, 1, brain, -1, VM_SQLITE_TRANSIENT);
    if (vm->session_id != 0) {
        char idbuf[32];
        snprintf(idbuf, sizeof(idbuf), "%ld", vm->session_id);
        sqlite3_bind_text(stmt, 2, idbuf, -1, VM_SQLITE_TRANSIENT);
    } else {
        sqlite3_bind_null(stmt, 2);
    }
    sqlite3_bind_double(stmt, 3, (double)(merged + forgotten + replayed));
    sqlite3_bind_double(stmt, 4, (double)merged);
    sqlite3_bind_double(stmt, 5, (double)replayed);
    sqlite3_bind_double(stmt, 6, (double)forgotten);
    {
        char tbuf[64];
        vm_now_text(tbuf, sizeof(tbuf));
        sqlite3_bind_text(stmt, 7, tbuf, -1, VM_SQLITE_TRANSIENT);
    }
    sqlite3_bind_text(stmt, 8, detalle, -1, VM_SQLITE_TRANSIENT);
    rc = sqlite3_step(stmt);
    sqlite3_finalize(stmt);
    if (rc != VM_SQLITE_DONE) {
        return vm_fail(vm, "sqlite: auditoria");
    }
    vm_audit_event(vm, "vm", "consolidate", NULL, detalle);
    return 0;
}

static int vm_audit(Vm *vm, long merged, long forgotten)
{
    return vm_audit2(vm, merged, forgotten, 0);
}

typedef struct {
    long long id;
    double hybrid;
} HybridHit;

static int vm_hybrid_cmp(const void *pa, const void *pb)
{
    double a = ((const HybridHit *)pa)->hybrid;
    double b = ((const HybridHit *)pb)->hybrid;
    if (a < b) return 1;
    if (a > b) return -1;
    return 0;
}

static int vm_cmp_ll(const void *pa, const void *pb)
{
    long long a = *(const long long *)pa;
    long long b = *(const long long *)pb;
    return (a > b) - (a < b);
}

static int vm_cand_push(long long **arr, size_t *n, size_t *cap, long long id)
{
    if (*n == *cap) {
        size_t new_cap = (*cap == 0) ? 32 : (*cap) * 2;
        long long *new_arr = (long long *)realloc(*arr,
                                                  new_cap * sizeof(long long));
        if (new_arr == NULL) return -1;
        *arr = new_arr;
        *cap = new_cap;
    }
    (*arr)[(*n)++] = id;
    return 0;
}

/* Una fila de recalls por operacion: candidatos = todos los hits
 * reordenados, elegidos = los n_chosen primeros. */
static void vm_log_hits(Vm *vm, const char *query, long k,
                        const HybridHit *hits, size_t n_hits, long n_chosen)
{
    size_t cap_c = (n_hits > 0 ? n_hits : 1) * 24 + 3;
    size_t cap_e = (size_t)(n_chosen > 0 ? n_chosen : 1) * 24 + 3;
    char *cand_json = (char *)malloc(cap_c);
    char *eleg_json = (char *)malloc(cap_e);
    if (cand_json != NULL && eleg_json != NULL) {
        size_t off = 0;
        off += (size_t)snprintf(cand_json + off, cap_c - off, "[");
        for (size_t i = 0; i < n_hits; ++i) {
            off += (size_t)snprintf(cand_json + off, cap_c - off,
                                    "%s%lld", i > 0 ? "," : "",
                                    hits[i].id);
            if (off >= cap_c) break;
        }
        snprintf(cand_json + off, cap_c - off, "]");
        off = 0;
        off += (size_t)snprintf(eleg_json + off, cap_e - off, "[");
        for (long i = 0; i < n_chosen; ++i) {
            off += (size_t)snprintf(eleg_json + off, cap_e - off,
                                    "%s%lld", i > 0 ? "," : "",
                                    hits[i].id);
            if (off >= cap_e) break;
        }
        snprintf(eleg_json + off, cap_e - off, "]");
        vm_log_recall(vm, query, k, cand_json, eleg_json,
                      n_chosen > 0);
    }
    free(cand_json);
    free(eleg_json);
}

/* Anade los 500 vecinos del vector en vec0. -1 solo si falta memoria. */
static int vm_cand_knn(Vm *vm, const float qv[VM_EMB_DIM], long long **cand,
                       size_t *n_cand, size_t *cap_cand)
{
    sqlite3_stmt *stmt = NULL;
    int failed = 0;
    if (sqlite3_prepare_v2(vm->db,
            "SELECT rowid FROM engram_vec WHERE embedding MATCH ?1"
            " AND k=500;", -1, &stmt, NULL) != VM_SQLITE_OK || stmt == NULL) {
        return 0;
    }
    sqlite3_bind_blob(stmt, 1, qv, (int)(sizeof(float) * VM_EMB_DIM),
                      VM_SQLITE_TRANSIENT);
    while (!failed && sqlite3_step(stmt) == VM_SQLITE_ROW) {
        failed = vm_cand_push(cand, n_cand, cap_cand,
                              sqlite3_column_int64(stmt, 0)) != 0;
    }
    sqlite3_finalize(stmt);
    return failed ? -1 : 0;
}

/* Recuperacion hibrida en dos etapas (§5.5): candidatos por indice —
 * FTS5 (terminos con prefijo) si hay coincidencias textuales; si no,
 * el indice invertido de dimensiones del embedding (engram_dims) —
 * y reordenamiento con el score completo 0.7*((cos+1)/2)+0.3*hit.
 * Si los indices no existen (BD readonly antigua) o no hay candidatos,
 * se cae al barrido completo. (FTS primero: es el indice selectivo;
 * las dimensiones por hashing son un respaldo ruidoso, no un filtro.) */
static int vm_mem_recall_hybrid(Vm *vm, const char *query, long k,
                                long *out_found)
{
    float qv[VM_EMB_DIM];
    vm_embed_text(query, qv);

    long long *cand = NULL;
    size_t n_cand = 0;
    size_t cap_cand = 0;
    int indexed_ok = 1;

    /* --- Etapa 1a: candidatos textuales (FTS5, MATCH con prefijos) --- */
    {
        char match[512];
        size_t mlen = 0;
        match[0] = '\0';
        char *words = lex_normalize(query);
        if (words == NULL) return vm_fail(vm, "sin memoria en hibrida");
        /* Cada palabra va entre comillas: asi FTS5 no toma por operador
         * un NOT u OR de la consulta. */
        char tok[64];
        size_t tlen = 0;
        size_t tok_chars = 0;
        int truncated = 0;
        for (const unsigned char *p = (const unsigned char *)words; ; ++p) {
            int is_word = lex_is_word_byte(*p);
            int starts_char = (*p & 0xC0) != 0x80;
            if (is_word) {
                /* Al llenarse, cortar en un limite de caracter. */
                if (starts_char && tlen + 4 >= sizeof(tok)) truncated = 1;
                if (!truncated && tlen < sizeof(tok) - 1) {
                    tok[tlen++] = (char)*p;
                }
                if (starts_char) tok_chars++;
            } else if (tlen > 0) {
                tok[tlen] = '\0';
                int w = snprintf(match + mlen, sizeof(match) - mlen,
                                 "%s\"%s\"%s", (mlen > 0) ? " OR " : "", tok,
                                 (tok_chars >= 3) ? "*" : "");
                if (w < 0 || (size_t)w >= sizeof(match) - mlen) {
                    match[mlen] = '\0'; /* no cabe: basta con las previas */
                    break;
                }
                mlen += (size_t)w;
                tlen = 0;
                tok_chars = 0;
                truncated = 0;
            }
            if (*p == '\0') break;
        }
        free(words);
        if (mlen > 0) {
            sqlite3_stmt *stmt = NULL;
            int rc = sqlite3_prepare_v2(vm->db,
                "SELECT engrams_fts.rowid FROM engrams_fts"
                " JOIN engrams e ON e.id=engrams_fts.rowid"
                " WHERE engrams_fts MATCH ?1 AND e.brain_id=?2"
                " ORDER BY rank LIMIT 1000;",
                -1, &stmt, NULL);
            if (rc != VM_SQLITE_OK || stmt == NULL) {
                indexed_ok = 0;
                if (stmt != NULL) sqlite3_finalize(stmt);
            } else {
                sqlite3_bind_text(stmt, 1, match, -1, VM_SQLITE_TRANSIENT);
                sqlite3_bind_text(stmt, 2, vm_brain(vm), -1,
                                  VM_SQLITE_TRANSIENT);
                rc = sqlite3_step(stmt);
                while (rc == VM_SQLITE_ROW) {
                    if (vm_cand_push(&cand, &n_cand, &cap_cand,
                                     sqlite3_column_int64(stmt, 0)) != 0) {
                        sqlite3_finalize(stmt);
                        free(cand);
                        return vm_fail(vm, "sin memoria en hibrida");
                    }
                    rc = sqlite3_step(stmt);
                }
                sqlite3_finalize(stmt);
            }
        }
    }

    /* --- Etapa 1b: candidatos vec0 (KNN real si la extension cargo) - */
    if (n_cand == 0 && vm->vec0_loaded &&
        vm_cand_knn(vm, qv, &cand, &n_cand, &cap_cand) != 0) {
        free(cand);
        return vm_fail(vm, "sin memoria en hibrida");
    }

    /* --- Etapa 1c: candidatos por dimensiones del embedding --------- */
    if (n_cand == 0) {
        int qdims[VM_EMB_DIM];
        int n_qd = 0;
        for (int i = 0; i < VM_EMB_DIM; ++i) {
            if (qv[i] != 0.0f) qdims[n_qd++] = i;
        }
        if (n_qd > 0) {
            char ph[256];
            size_t plen = 0;
            ph[0] = '\0';
            for (int i = 0; i < n_qd; ++i) {
                int w = snprintf(ph + plen, sizeof(ph) - plen, "%s?%d",
                                 (i > 0) ? "," : "", i + 1);
                if (w < 0 || (size_t)w >= sizeof(ph) - plen) break;
                plen += (size_t)w;
            }
            char sql[1024];
            snprintf(sql, sizeof(sql),
                     "SELECT engram_id FROM engram_dims "
                     "WHERE dim IN (%s) GROUP BY engram_id;", ph);
            sqlite3_stmt *stmt = NULL;
            int rc = sqlite3_prepare_v2(vm->db, sql, -1, &stmt, NULL);
            if (rc != VM_SQLITE_OK || stmt == NULL) {
                indexed_ok = 0;
                if (stmt != NULL) sqlite3_finalize(stmt);
            } else {
                for (int i = 0; i < n_qd; ++i) {
                    sqlite3_bind_double(stmt, i + 1, (double)qdims[i]);
                }
                rc = sqlite3_step(stmt);
                while (rc == VM_SQLITE_ROW) {
                    if (vm_cand_push(&cand, &n_cand, &cap_cand,
                                     sqlite3_column_int64(stmt, 0)) != 0) {
                        sqlite3_finalize(stmt);
                        free(cand);
                        return vm_fail(vm, "sin memoria en hibrida");
                    }
                    rc = sqlite3_step(stmt);
                }
                sqlite3_finalize(stmt);
            }
        }
    }

    if (n_cand > 1) {
        qsort(cand, n_cand, sizeof(long long), vm_cmp_ll);
        size_t uniq = 1;
        for (size_t i = 1; i < n_cand; ++i) {
            if (cand[i] != cand[uniq - 1]) cand[uniq++] = cand[i];
        }
        n_cand = uniq;
    }
    if (!indexed_ok || n_cand == 0) {
        free(cand);
        cand = NULL;
        n_cand = 0;
        cap_cand = 0;
        sqlite3_stmt *stmt = NULL;
        int rc = sqlite3_prepare_v2(vm->db,
            "SELECT id FROM engrams WHERE brain_id=?1 ORDER BY id;", -1,
            &stmt, NULL);
        if (rc != VM_SQLITE_OK || stmt == NULL) {
            return vm_fail(vm, "sqlite: prepare hibrida");
        }
        sqlite3_bind_text(stmt, 1, vm_brain(vm), -1, VM_SQLITE_TRANSIENT);
        rc = sqlite3_step(stmt);
        while (rc == VM_SQLITE_ROW) {
            if (vm_cand_push(&cand, &n_cand, &cap_cand,
                             sqlite3_column_int64(stmt, 0)) != 0) {
                sqlite3_finalize(stmt);
                free(cand);
                return vm_fail(vm, "sin memoria en hibrida");
            }
            rc = sqlite3_step(stmt);
        }
        sqlite3_finalize(stmt);
    }

    /* --- Etapa 2: reordenamiento de candidatos con el score completo  */
    sqlite3_stmt *stmt = NULL;
    int rc = sqlite3_prepare_v2(vm->db,
        "SELECT e.contenido, v.vec FROM engrams e "
        "LEFT JOIN engram_vectors v ON v.engram_id=e.id"
        " WHERE e.id=?1 AND e.brain_id=?2;", /* vec0 no filtra por cuerpo */
        -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) {
        free(cand);
        return vm_fail(vm, "sqlite: prepare hibrida");
    }
    sqlite3_bind_text(stmt, 2, vm_brain(vm), -1, VM_SQLITE_TRANSIENT);
    char *folded = vm_fold_case(query);
    if (folded == NULL) {
        sqlite3_finalize(stmt);
        free(cand);
        return vm_fail(vm, "sin memoria en hibrida");
    }
    HybridHit *hits = NULL;
    size_t n_hits = 0;
    size_t cap = 0;
    for (size_t ci = 0; ci < n_cand; ++ci) {
        sqlite3_bind_double(stmt, 1, (double)cand[ci]);
        rc = sqlite3_step(stmt);
        if (rc == VM_SQLITE_ROW) {
            const char *text = (const char *)sqlite3_column_text(stmt, 0);
            double cosine = 0.0;
            const void *blob = sqlite3_column_blob(stmt, 1);
            int nbytes = sqlite3_column_bytes(stmt, 1);
            if (blob != NULL && nbytes == (int)sizeof(float) * VM_EMB_DIM) {
                const float *vec = (const float *)blob;
                double dot = 0.0;
                for (int i = 0; i < VM_EMB_DIM; ++i) dot += (double)qv[i] * vec[i];
                cosine = dot; /* ambos normalizados en origen */
            }
            double hit_text = (text != NULL &&
                               vm_contains_folded(text, folded) == 1)
                                  ? 1.0 : 0.0;
            double hybrid = 0.7 * ((cosine + 1.0) / 2.0) + 0.3 * hit_text;
            if (n_hits == cap) {
                cap = (cap == 0) ? 16 : cap * 2;
                HybridHit *new_hits = (HybridHit *)realloc(
                    hits, cap * sizeof(HybridHit));
                if (new_hits == NULL) {
                    sqlite3_finalize(stmt);
                    free(folded);
                    free(hits);
                    free(cand);
                    return vm_fail(vm, "sin memoria en hibrida");
                }
                hits = new_hits;
            }
            hits[n_hits].id = cand[ci];
            hits[n_hits].hybrid = hybrid;
            n_hits++;
        }
        sqlite3_reset(stmt);
    }
    sqlite3_finalize(stmt);
    free(folded);
    free(cand);

    if (n_hits > 1) {
        qsort(hits, n_hits, sizeof(HybridHit), vm_hybrid_cmp);
    }
    long to_print = (long)n_hits;
    if (to_print > k) to_print = k;

    for (long i = 0; i < to_print; ++i) {
        printf("%g\n", hits[i].hybrid);
        vm_touch_engram(vm, hits[i].id);
    }
    vm_log_hits(vm, query, k, hits, n_hits, to_print);
    free(hits);
    *out_found = to_print;
    return 0;
}

/* --- Recuerdo mas relacionado (MEM_RECALL_SIMILAR) -------------------- */

#define VM_SIMILAR_MIN_COS 0.5
#define VM_SIMILAR_TERMS 1000 /* palabras por consulta FTS5 */
/* Anade los ids de una consulta SQL con un parametro de texto opcional.
 * 0 ok, 1 si la consulta fallo, -1 sin memoria. */
static int vm_cand_sql(Vm *vm, const char *sql, const char *arg,
                       long long **cand, size_t *n, size_t *cap)
{
    sqlite3_stmt *stmt = NULL;
    if (sqlite3_prepare_v2(vm->db, sql, -1, &stmt, NULL) != VM_SQLITE_OK ||
        stmt == NULL) {
        return 1;
    }
    if (arg != NULL) sqlite3_bind_text(stmt, 1, arg, -1, VM_SQLITE_TRANSIENT);
    /* ?2, si la consulta lo usa, es el cuerpo actual */
    if (strstr(sql, "?2") != NULL) {
        sqlite3_bind_text(stmt, 2, vm_brain(vm), -1, VM_SQLITE_TRANSIENT);
    }
    int rc;
    while ((rc = sqlite3_step(stmt)) == VM_SQLITE_ROW) {
        if (vm_cand_push(cand, n, cap, sqlite3_column_int64(stmt, 0)) != 0) {
            sqlite3_finalize(stmt);
            return -1;
        }
    }
    sqlite3_finalize(stmt);
    return (rc == VM_SQLITE_DONE) ? 0 : 1;
}

/* Coseno minimo para relacionar dos textos con el embedder externo. Depende
 * del modelo, asi que el operador puede ajustarlo con SOMA_SIMILAR_MIN. */
static double vm_similar_min_cos(void)
{
    const char *env = getenv("SOMA_SIMILAR_MIN");
    char *end = NULL;
    if (env == NULL || *env == '\0') return VM_SIMILAR_MIN_COS;
    double v = strtod(env, &end);
    return (*end == '\0' && v >= -1.0 && v <= 1.0) ? v : VM_SIMILAR_MIN_COS;
}

/* Anade a *match (crece con realloc) una palabra del indice. */
static int vm_match_push(char **match, size_t *len, size_t *cap,
                         const char *term)
{
    size_t need = *len + strlen(term) + 8;
    if (need > *cap) {
        size_t grown_cap = need * 2;
        char *grown = (char *)realloc(*match, grown_cap);
        if (grown == NULL) return -1;
        *match = grown;
        *cap = grown_cap;
    }
    *len += (size_t)sprintf(*match + *len, "%s\"%s\"",
                            (*len > 0) ? " OR " : "", term);
    return 0;
}

/* Candidatos por palabras: recorre el vocabulario de FTS5, se queda con las
 * palabras relacionadas con la consulta y busca los engramas que las
 * contienen. Los sinonimos van en una busqueda aparte, para que el limite
 * no deje fuera las coincidencias directas. 0 ok, 1 sin indice (BD antigua
 * de solo lectura), -1 sin memoria. */
static int vm_cand_related(Vm *vm, const LexQuery *query, long long **cand,
                           size_t *n_cand, size_t *cap_cand)
{
    vm_exec_quiet(vm->db,
                  "CREATE VIRTUAL TABLE IF NOT EXISTS temp.engrams_vocab"
                  " USING fts5vocab(main, engrams_fts, row);");
    sqlite3_stmt *stmt = NULL;
    if (sqlite3_prepare_v2(vm->db, "SELECT term FROM temp.engrams_vocab;",
                           -1, &stmt, NULL) != VM_SQLITE_OK || stmt == NULL) {
        return 1;
    }
    char *match[2] = {NULL, NULL}; /* directas y sinonimos */
    size_t len[2] = {0, 0};
    size_t cap[2] = {0, 0};
    int count[2] = {0, 0};
    int rc;
    int result = 0;
    while (result == 0 && (rc = sqlite3_step(stmt)) == VM_SQLITE_ROW) {
        const char *term = sqlite3_column_text(stmt, 0);
        if (term == NULL) continue;
        double m = lex_query_match(query, term, strlen(term), NULL);
        int which = (m >= 0.65) ? 0 : 1;
        if (m <= 0.0 || count[which] >= VM_SIMILAR_TERMS) continue;
        count[which]++;
        result = vm_match_push(&match[which], &len[which], &cap[which], term);
    }
    if (result == 0 && rc != VM_SQLITE_DONE) result = 1;
    sqlite3_finalize(stmt);
    for (int i = 0; i < 2 && result == 0; ++i) {
        if (match[i] == NULL) continue;
        result = vm_cand_sql(vm,
            "SELECT engrams_fts.rowid FROM engrams_fts"
            " JOIN engrams e ON e.id=engrams_fts.rowid"
            " WHERE engrams_fts MATCH ?1 AND e.brain_id=?2"
            " ORDER BY rank LIMIT 1000;", match[i], cand, n_cand, cap_cand);
    }
    free(match[0]);
    free(match[1]);
    return result;
}

/* Id del engrama mas relacionado con query, o -1 si ninguno lo esta. Hay
 * relacion si comparten alguna palabra con contenido, en cualquiera de sus
 * formas o por sinonimo (lexicon.h), o, solo con embedder externo, si el
 * coseno llega al minimo: el del hashing interno es demasiado ruidoso para
 * decidirlo. Gana el que cubre mejor las palabras de la consulta; el coseno
 * desempata, y luego el mas reciente. */
static int vm_mem_recall_similar(Vm *vm, const char *query, long long *best)
{
    *best = -1;
    if (vm->lexicon == NULL) vm->lexicon = lex_open();
    if (vm->lexicon == NULL) return vm_fail(vm, "sin memoria al recuperar");
    LexQuery *lq = lex_query_new(vm->lexicon, query);
    if (lq == NULL) return vm_fail(vm, "sin memoria al recuperar");
    size_t n_words = lex_query_size(lq);
    float qv[VM_EMB_DIM];
    int external = vm_embed_text(query, qv);
    double min_cos = vm_similar_min_cos();

    long long *cand = NULL;
    size_t n_cand = 0;
    size_t cap_cand = 0;
    HybridHit *hits = NULL;
    size_t n_hits = 0;
    sqlite3_stmt *stmt = NULL;
    const char *error = "sin memoria al recuperar";

    /* Etapa 1: candidatos por palabras y, con embedder, por vecindad. */
    int scan = external && !vm->vec0_loaded;
    if (n_words > 0 && !scan) {
        int rc = vm_cand_related(vm, lq, &cand, &n_cand, &cap_cand);
        if (rc < 0) goto fail;
        if (rc > 0) scan = 1;
    }
    if (external && !scan &&
        vm_cand_knn(vm, qv, &cand, &n_cand, &cap_cand) != 0) {
        goto fail;
    }
    if (scan) {
        n_cand = 0;
        int rc = vm_cand_sql(vm, "SELECT id FROM engrams WHERE brain_id=?2;",
                             NULL,
                             &cand, &n_cand, &cap_cand);
        if (rc != 0) {
            if (rc > 0) error = "sqlite: leer engramas";
            goto fail;
        }
    }
    if (n_cand > 1) qsort(cand, n_cand, sizeof(long long), vm_cmp_ll);

    /* Etapa 2: comprobar la relacion y puntuar. */
    if (n_cand > 0) {
        hits = (HybridHit *)malloc(n_cand * sizeof(HybridHit));
        if (hits == NULL) goto fail;
    }
    if (sqlite3_prepare_v2(vm->db,
            "SELECT e.contenido, v.vec FROM engrams e "
            "LEFT JOIN engram_vectors v ON v.engram_id=e.id"
            " WHERE e.id=?1 AND e.brain_id=?2;", /* vec0 no filtra */
            -1, &stmt, NULL) != VM_SQLITE_OK || stmt == NULL) {
        error = "sqlite: prepare SELECT";
        goto fail;
    }
    sqlite3_bind_text(stmt, 2, vm_brain(vm), -1, VM_SQLITE_TRANSIENT);
    for (size_t ci = 0; ci < n_cand; ++ci) {
        if (ci > 0 && cand[ci] == cand[ci - 1]) continue;
        sqlite3_bind_int64(stmt, 1, cand[ci]);
        if (sqlite3_step(stmt) == VM_SQLITE_ROW) {
            const char *text = sqlite3_column_text(stmt, 0);
            char *doc = lex_normalize(text != NULL ? text : "");
            if (doc == NULL) goto fail;
            double per_word[LEX_QUERY_WORDS] = {0.0};
            const char *p = doc;
            const char *word;
            size_t len;
            while (lex_next_word(&p, &word, &len)) {
                lex_query_match(lq, word, len, per_word);
            }
            free(doc);
            double lexical = 0.0;
            for (size_t i = 0; i < n_words; ++i) lexical += per_word[i];
            if (n_words > 0) lexical /= (double)n_words;
            double cosine = 0.0;
            const float *vec = (const float *)sqlite3_column_blob(stmt, 1);
            if (vec != NULL && sqlite3_column_bytes(stmt, 1) ==
                                   (int)sizeof(float) * VM_EMB_DIM) {
                for (int i = 0; i < VM_EMB_DIM; ++i) {
                    cosine += (double)qv[i] * vec[i];
                }
            }
            if (lexical > 0.0 || (external && cosine >= min_cos)) {
                hits[n_hits].id = cand[ci];
                /* 0.01: el coseno del hashing solo desempata. */
                hits[n_hits].hybrid = lexical +
                                      (external ? 1.0 : 0.01) * cosine;
                n_hits++;
            }
        }
        sqlite3_reset(stmt);
    }
    sqlite3_finalize(stmt);

    /* Ids en orden creciente: con >= gana el mas reciente en un empate. */
    size_t top = 0;
    for (size_t i = 1; i < n_hits; ++i) {
        if (hits[i].hybrid >= hits[top].hybrid) top = i;
    }
    if (n_hits > 0) {
        HybridHit first = hits[top];
        hits[top] = hits[0];
        hits[0] = first;
        *best = first.id;
        vm_touch_engram(vm, first.id);
    }
    vm_log_hits(vm, query, 1, hits, n_hits, n_hits > 0 ? 1 : 0);
    free(hits);
    free(cand);
    lex_query_free(lq);
    return 0;

fail:
    if (stmt != NULL) sqlite3_finalize(stmt);
    free(hits);
    free(cand);
    lex_query_free(lq);
    return vm_fail(vm, error);
}

static int vm_exec_count(Vm *vm, const char *sql, long *count)
{
    sqlite3_stmt *stmt = NULL;
    int rc = sqlite3_prepare_v2(vm->db, sql, -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) {
        return vm_fail(vm, "sqlite: prepare sentencia");
    }
    rc = sqlite3_step(stmt);
    *count = (long)sqlite3_changes(vm->db);
    sqlite3_finalize(stmt);
    if (rc != VM_SQLITE_DONE) {
        return vm_fail(vm, "sqlite: sentencia");
    }
    return 0;
}

static void vm_fnv1a_hex(const char *text, char out[17])
{
    unsigned long long h = 1469598103934665603ULL;
    for (const unsigned char *p = (const unsigned char *)text; *p; ++p) {
        h ^= (unsigned long long)*p;
        h *= 1099511628211ULL;
    }
    snprintf(out, 17, "%016llx", h);
}

int vm_script_save_ex(Vm *vm, const char *name, const char *body,
                      const char *author, const char *parent_hash)
{
    if (vm == NULL || name == NULL || body == NULL) {
        return -1;
    }
    char hash[17];
    vm_fnv1a_hex(body, hash);
    const char *author_eff = author;
    if (author_eff == NULL) {
        author_eff = getenv("SOMA_AUTHOR");
    }
    if (author_eff == NULL) {
        author_eff = "unknown";
    }

    vm_ensure_brain(vm, "default");
    int version = 1;
    char prev_hash[17];
    prev_hash[0] = '\0';
    sqlite3_stmt *stmt = NULL;
    int rc = sqlite3_prepare_v2(vm->db,
        "SELECT COALESCE(MAX(sv.version),0) FROM script_versions sv "
        "JOIN scripts s ON s.id=sv.script_id "
        "WHERE s.brain_id='default' AND s.nombre=?1;",
        -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) {
        return vm_fail(vm, "sqlite: prepare version");
    }
    sqlite3_bind_text(stmt, 1, name, -1, VM_SQLITE_TRANSIENT);
    if (sqlite3_step(stmt) == VM_SQLITE_ROW) {
        version = (int)sqlite3_column_int64(stmt, 0) + 1;
    }
    sqlite3_finalize(stmt);

    /* Padre por defecto: el hash vigente antes de guardar esta version. */
    const char *parent_eff = parent_hash;
    if (parent_eff == NULL) {
        rc = sqlite3_prepare_v2(vm->db,
            "SELECT sv.hash FROM script_versions sv "
            "JOIN scripts s ON s.id=sv.script_id "
            "WHERE s.brain_id='default' AND s.nombre=?1 "
            "ORDER BY sv.version DESC LIMIT 1;", -1, &stmt, NULL);
        if (rc == VM_SQLITE_OK && stmt != NULL) {
            sqlite3_bind_text(stmt, 1, name, -1, VM_SQLITE_TRANSIENT);
            if (sqlite3_step(stmt) == VM_SQLITE_ROW) {
                const char *h = sqlite3_column_text(stmt, 0);
                if (h != NULL) {
                    snprintf(prev_hash, sizeof(prev_hash), "%s", h);
                    parent_eff = prev_hash;
                }
            }
            sqlite3_finalize(stmt);
        }
    }

    rc = sqlite3_prepare_v2(vm->db,
        "INSERT INTO scripts(brain_id, nombre) VALUES('default', ?1) "
        "ON CONFLICT(brain_id, nombre) DO NOTHING;",
        -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) {
        return vm_fail(vm, "sqlite: prepare script");
    }
    sqlite3_bind_text(stmt, 1, name, -1, VM_SQLITE_TRANSIENT);
    rc = sqlite3_step(stmt);
    sqlite3_finalize(stmt);
    if (rc != VM_SQLITE_DONE) {
        return vm_fail(vm, "sqlite: guardar script");
    }

    long long script_id = -1;
    rc = sqlite3_prepare_v2(vm->db,
        "SELECT id FROM scripts WHERE brain_id='default' AND nombre=?1;",
        -1, &stmt, NULL);
    if (rc == VM_SQLITE_OK && stmt != NULL) {
        sqlite3_bind_text(stmt, 1, name, -1, VM_SQLITE_TRANSIENT);
        if (sqlite3_step(stmt) == VM_SQLITE_ROW) {
            script_id = sqlite3_column_int64(stmt, 0);
        }
        sqlite3_finalize(stmt);
    }
    if (script_id < 0) {
        return vm_fail(vm, "sqlite: localizar script");
    }

    rc = sqlite3_prepare_v2(vm->db,
        "INSERT INTO script_versions(script_id, version, fuente,"
        " bytecode, hash, padre_hash, procedencia, capacidades_json,"
        " aprobado, creado_en)"
        " VALUES(?1, ?2, ?3, NULL, ?4, ?5, ?6, '[]', 0, ?7);",
        -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) {
        return vm_fail(vm, "sqlite: prepare version historial");
    }
    sqlite3_bind_double(stmt, 1, (double)script_id);
    sqlite3_bind_double(stmt, 2, (double)version);
    sqlite3_bind_text(stmt, 3, body, -1, VM_SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 4, hash, -1, VM_SQLITE_TRANSIENT);
    if (parent_eff != NULL) {
        sqlite3_bind_text(stmt, 5, parent_eff, -1, VM_SQLITE_TRANSIENT);
    } else {
        sqlite3_bind_null(stmt, 5);
    }
    sqlite3_bind_text(stmt, 6, author_eff, -1, VM_SQLITE_TRANSIENT);
    {
        char tbuf[64];
        vm_now_text(tbuf, sizeof(tbuf));
        sqlite3_bind_text(stmt, 7, tbuf, -1, VM_SQLITE_TRANSIENT);
    }
    rc = sqlite3_step(stmt);
    sqlite3_finalize(stmt);
    if (rc != VM_SQLITE_DONE) {
        return vm_fail(vm, "sqlite: guardar version");
    }
    {
        char detalle[256];
        snprintf(detalle, sizeof(detalle),
                 "{\"version\":%d,\"hash\":\"%s\",\"parent_hash\":\"%s\"}",
                 version, hash,
                 parent_eff != NULL ? parent_eff : "");
        vm_audit_event(vm, author_eff, "script_save", name, detalle);
    }
    return 0;
}

int vm_script_save(Vm *vm, const char *name, const char *body)
{
    return vm_script_save_ex(vm, name, body, NULL, NULL);
}

static void vm_copy_str(char *dst, size_t cap, const char *src)
{
    if (dst == NULL || cap == 0) return;
    snprintf(dst, cap, "%s", (src != NULL) ? src : "");
}

int vm_script_info(Vm *vm, const char *name, int *out_version,
                   char *hash, size_t hash_cap,
                   char *parent_hash, size_t parent_cap,
                   char *author, size_t author_cap)
{
    if (vm == NULL || name == NULL) {
        return -1;
    }
    sqlite3_stmt *stmt = NULL;
    int rc = sqlite3_prepare_v2(vm->db,
        "SELECT sv.version, sv.hash, sv.padre_hash, sv.procedencia "
        "FROM scripts s JOIN script_versions sv ON sv.script_id=s.id "
        "WHERE s.brain_id='default' AND s.nombre=?1 "
        "ORDER BY sv.version DESC LIMIT 1;", -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) {
        return -1;
    }
    sqlite3_bind_text(stmt, 1, name, -1, VM_SQLITE_TRANSIENT);
    int found = (sqlite3_step(stmt) == VM_SQLITE_ROW);
    if (found) {
        if (out_version != NULL) {
            *out_version = (int)sqlite3_column_int64(stmt, 0);
        }
        vm_copy_str(hash, hash_cap, sqlite3_column_text(stmt, 1));
        vm_copy_str(parent_hash, parent_cap, sqlite3_column_text(stmt, 2));
        vm_copy_str(author, author_cap, sqlite3_column_text(stmt, 3));
    }
    sqlite3_finalize(stmt);
    return found ? 0 : -1;
}

int vm_script_version(Vm *vm, const char *name, int *out_version)
{
    if (vm == NULL || name == NULL || out_version == NULL) {
        return -1;
    }
    sqlite3_stmt *stmt = NULL;
    int rc = sqlite3_prepare_v2(vm->db,
        "SELECT COALESCE(MAX(sv.version),0) FROM scripts s "
        "JOIN script_versions sv ON sv.script_id=s.id "
        "WHERE s.brain_id='default' AND s.nombre=?1;", -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) {
        return -1;
    }
    sqlite3_bind_text(stmt, 1, name, -1, VM_SQLITE_TRANSIENT);
    rc = sqlite3_step(stmt);
    int found = (rc == VM_SQLITE_ROW);
    if (found) {
        *out_version = (int)sqlite3_column_int64(stmt, 0);
    }
    sqlite3_finalize(stmt);
    return found ? 0 : -1;
}

/* Lee el cuerpo de un script; *out_body es malloc (NULL si no existe). */
static int vm_script_load(const char *db_path, const char *name,
                          char **out_body)
{
    *out_body = NULL;
    sqlite3 *db = NULL;
    if (sqlite3_open(db_path, &db) != VM_SQLITE_OK) {
        return -1;
    }
    sqlite3_stmt *stmt = NULL;
    int rc = sqlite3_prepare_v2(db,
        "SELECT sv.fuente FROM scripts s "
        "JOIN script_versions sv ON sv.script_id=s.id "
        "WHERE s.brain_id='default' AND s.nombre=?1 "
        "ORDER BY sv.version DESC LIMIT 1;", -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) {
        sqlite3_close(db);
        return -1;
    }
    sqlite3_bind_text(stmt, 1, name, -1, VM_SQLITE_TRANSIENT);
    rc = sqlite3_step(stmt);
    if (rc == VM_SQLITE_ROW) {
        const char *text = sqlite3_column_text(stmt, 0);
        if (text != NULL) {
            *out_body = (char *)malloc(strlen(text) + 1);
            if (*out_body != NULL) strcpy(*out_body, text);
        }
    }
    sqlite3_finalize(stmt);
    sqlite3_close(db);
    return (*out_body != NULL) ? 0 : -1;
}

/* El hijo sandbox ejecuta soma_sim (no "uno mismo"): si este binario no
 * es soma_sim, se busca un hermano soma_sim junto al ejecutable actual
 * o en $SOMA_SIM_BIN. Sin eso, llamar desde un test re-ejecutaria el test
 * en bucle. Devuelve 0 y rellena out si lo encuentra. */
static int vm_resolve_sandbox_binary(char *out, size_t cap)
{
    ssize_t n = readlink("/proc/self/exe", out, cap - 1);
    if (n < 0) return -1;
    out[n] = '\0';
    const char *base = strrchr(out, '/');
    base = (base != NULL) ? base + 1 : out;
    if (strncmp(base, "soma_sim", 8) == 0) {
        return 0;
    }
    const char *env_bin = getenv("SOMA_SIM_BIN");
    if (env_bin != NULL && access(env_bin, X_OK) == 0) {
        snprintf(out, cap, "%s", env_bin);
        return 0;
    }
    char *slash = strrchr(out, '/');
    if (slash == NULL) return -1;
    strcpy(slash + 1, "soma_sim");
    if (access(out, X_OK) == 0) {
        return 0;
    }
    return -1;
}

/* Lee del pipe del hijo lo que haya. Con el buffer lleno sigue leyendo y
 * descarta: si el padre dejara de leer, el hijo se bloquearia al escribir
 * (pipe lleno, ~64 KB) y se tomaria por un timeout. Devuelve los bytes
 * leidos (0 si no habia nada o el hijo cerro). */
static ssize_t vm_sandbox_read(int fd, char *out_buf, size_t out_cap,
                               size_t *total, int *truncated)
{
    char scratch[4096];
    ssize_t r;
    if (*total + 1 < out_cap) {
        r = read(fd, out_buf + *total, out_cap - 1 - *total);
        if (r > 0) {
            *total += (size_t)r;
            out_buf[*total] = '\0';
        }
    } else {
        r = read(fd, scratch, sizeof(scratch));
        if (r > 0) *truncated = 1;
    }
    return r > 0 ? r : 0;
}

/* Salida recortada: se corta en la ultima linea completa que deje sitio
 * al aviso, para no dejar media linea. */
static void vm_sandbox_mark_truncated(char *out_buf, size_t out_cap,
                                      size_t total)
{
    static const char mark[] = "[salida recortada]\n";
    size_t mark_len = sizeof(mark) - 1;
    if (out_cap <= mark_len) return;
    size_t cut = total;
    if (cut > out_cap - 1 - mark_len) cut = out_cap - 1 - mark_len;
    while (cut > 0 && out_buf[cut - 1] != '\n') cut--;
    memcpy(out_buf + cut, mark, mark_len + 1);
}

/* Espera a un hijo leyendo su salida (fd, el extremo de lectura del tubo)
 * en out_buf, como mucho timeout_sec segundos; al pasarse lo mata. Lo que
 * no cabe se descarta y la salida acaba en «[salida recortada]». Devuelve 1
 * si vencio el tiempo; en *status, el estado de waitpid. */
static int vm_child_collect(pid_t pid, int fd, double timeout_sec,
                            char *out_buf, size_t out_cap, int *status)
{
    int flags = fcntl(fd, F_GETFL, 0);
    if (flags >= 0) fcntl(fd, F_SETFL, flags | O_NONBLOCK);
    struct timespec start_ts;
    clock_gettime(CLOCK_MONOTONIC, &start_ts);
    size_t total = 0;
    int timed_out = 0;
    int truncated = 0;
    out_buf[0] = '\0';
    for (;;) {
        vm_sandbox_read(fd, out_buf, out_cap, &total, &truncated);
        pid_t done = waitpid(pid, status, WNOHANG);
        if (done == pid) break;
        struct timespec now_ts;
        clock_gettime(CLOCK_MONOTONIC, &now_ts);
        double elapsed = (double)(now_ts.tv_sec - start_ts.tv_sec) +
                         (double)(now_ts.tv_nsec - start_ts.tv_nsec) / 1e9;
        if (elapsed > timeout_sec) {
            kill(pid, SIGKILL);
            waitpid(pid, status, 0);
            timed_out = 1;
            break;
        }
        struct timespec pause_ts;
        pause_ts.tv_sec = 0;
        pause_ts.tv_nsec = 10000000L; /* 10 ms */
        nanosleep(&pause_ts, NULL);
    }
    /* Drenar lo que quede en el tubo. */
    while (vm_sandbox_read(fd, out_buf, out_cap, &total, &truncated) > 0) {
    }
    if (truncated) vm_sandbox_mark_truncated(out_buf, out_cap, total);
    return timed_out;
}

/* share_stdin: el hijo hereda la entrada estandar. Un script lanzado desde
 * un programa no debe: le quitaria lineas al programa que lo llama. */
static int vm_sandbox_run(const char *db_path, const char *name,
                          double timeout_sec, int share_stdin,
                          char *out_buf, size_t out_cap)
{
    if (db_path == NULL || name == NULL || out_buf == NULL || out_cap == 0) {
        return -1;
    }
    out_buf[0] = '\0';

    char self_path[4096];
    if (vm_resolve_sandbox_binary(self_path, sizeof(self_path)) != 0) {
        snprintf(out_buf, out_cap,
                 "sandbox: no se encuentra el binario soma_sim\n");
        return -1;
    }

    char *body = NULL;
    if (vm_script_load(db_path, name, &body) != 0) {
        snprintf(out_buf, out_cap, "script no encontrado: %s\n", name);
        return -1;
    }
    char prog_tmpl[] = "/tmp/soma_script_XXXXXX";
    int fd = mkstemp(prog_tmpl);
    if (fd < 0) {
        free(body);
        return -1;
    }
    size_t body_len = strlen(body);
    if (write(fd, body, body_len) != (ssize_t)body_len) {
        close(fd);
        unlink(prog_tmpl);
        free(body);
        return -1;
    }
    close(fd);
    free(body);

    int pipefd[2];
    if (pipe(pipefd) != 0) {
        unlink(prog_tmpl);
        return -1;
    }
    pid_t pid = fork();
    if (pid == 0) {
        /* Hijo: limites, stdout al pipe y exec del propio binario. */
        struct rlimit cpu_limit;
        cpu_limit.rlim_cur = (rlim_t)(timeout_sec + 1.0);
        cpu_limit.rlim_max = cpu_limit.rlim_cur;
        setrlimit(RLIMIT_CPU, &cpu_limit);
#ifndef __SANITIZE_ADDRESS__
        /* ASan necesita reservar su shadow (~14 TB virtuales): un limite
         * de direccion destruiria al hijo instrumentado. En builds ASan
         * el sandbox conserva RLIMIT_CPU + timeout + BD solo lectura. */
        struct rlimit as_limit;
        as_limit.rlim_cur = (rlim_t)1 << 30;
        as_limit.rlim_max = as_limit.rlim_cur;
        setrlimit(RLIMIT_AS, &as_limit);
#endif
        struct rlimit core_limit;
        core_limit.rlim_cur = 0;
        core_limit.rlim_max = 0;
        setrlimit(RLIMIT_CORE, &core_limit);
        if (!share_stdin) {
            int null_fd = open("/dev/null", O_RDONLY);
            if (null_fd < 0) _exit(127);
            if (null_fd != STDIN_FILENO) {
                dup2(null_fd, STDIN_FILENO);
                close(null_fd);
            }
        }
        dup2(pipefd[1], STDOUT_FILENO);
        close(pipefd[0]);
        close(pipefd[1]);
        execl(self_path, self_path, "vm-sandbox-child", prog_tmpl, db_path,
              (char *)NULL);
        _exit(127);
    }
    if (pid < 0) {
        close(pipefd[0]);
        close(pipefd[1]);
        unlink(prog_tmpl);
        return -1;
    }
    close(pipefd[1]);
    int status = 0;
    int timed_out = vm_child_collect(pid, pipefd[0], timeout_sec, out_buf,
                                     out_cap, &status);
    close(pipefd[0]);
    unlink(prog_tmpl);
    if (timed_out) return 1;
    if (WIFEXITED(status) && WEXITSTATUS(status) == 0) return 0;
    return -1;
}

int vm_run_script_sandboxed(const char *db_path, const char *name,
                            double timeout_sec,
                            char *out_buf, size_t out_cap)
{
    return vm_sandbox_run(db_path, name, timeout_sec, 1, out_buf, out_cap);
}

static int vm_exec_sql(Vm *vm, const char *sql)
{
    char *err = NULL;
    int rc = sqlite3_exec(vm->db, sql, NULL, NULL, &err);
    if (err != NULL) sqlite3_free(err);
    if (rc != VM_SQLITE_OK) {
        return vm_fail(vm, "sqlite: sentencia de control");
    }
    return 0;
}

static int vm_exec_brain_param(Vm *vm, const char *sql, const char *brain)
{
    sqlite3_stmt *stmt = NULL;
    int rc = sqlite3_prepare_v2(vm->db, sql, -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) return -1;
    sqlite3_bind_text(stmt, 1, brain, -1, VM_SQLITE_TRANSIENT);
    rc = sqlite3_step(stmt);
    sqlite3_finalize(stmt);
    return (rc == VM_SQLITE_DONE) ? 0 : -1;
}

/* Pobla el registro declarativo del Apendice B (bodies, layers, neurons,
 * synapses, plasticity_rules) desde el estado vivo de la VM, dentro de
 * la misma transaccion que el snapshot. Las snapshot_* son el almacen
 * operativo de carga; estas tablas son su registro consultable con
 * claves foraneas (I1: toda sinapsis referencia neuronas existentes). */
static int vm_snapshot_register(Vm *vm, const char *brain)
{
    static const char *kind_names[5] = {
        "LIF", "Izhikevich", "AdEx", "Hodgkin-Huxley", "Multi2"
    };
    static const char *mode_names[4] = {"pairwise", "triplet", "bcm", "reward"};
    sqlite3_stmt *stmt = NULL;
    int rc;

    rc = sqlite3_prepare_v2(vm->db,
        "INSERT OR IGNORE INTO brains(id, nombre, version,"
        " dim_embedding, creado_en, actualizado_en)"
        " VALUES(?1, ?1, 0, 64, ?2, ?2);", -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) {
        return vm_fail(vm, "sqlite: registrar cerebro");
    }
    sqlite3_bind_text(stmt, 1, brain, -1, VM_SQLITE_TRANSIENT);
    {
        char tbuf[64];
        vm_now_text(tbuf, sizeof(tbuf));
        sqlite3_bind_text(stmt, 2, tbuf, -1, VM_SQLITE_TRANSIENT);
    }
    rc = sqlite3_step(stmt);
    sqlite3_finalize(stmt);
    if (rc != VM_SQLITE_DONE) {
        return vm_fail(vm, "sqlite: registrar cerebro");
    }

    if (vm_exec_brain_param(vm,
            "DELETE FROM synapses WHERE brain_id=?1;", brain) != 0 ||
        vm_exec_brain_param(vm,
            "DELETE FROM neurons WHERE layer_id IN "
            "(SELECT id FROM layers WHERE brain_id=?1);", brain) != 0 ||
        vm_exec_brain_param(vm,
            "DELETE FROM layers WHERE brain_id=?1;", brain) != 0 ||
        vm_exec_brain_param(vm,
            "DELETE FROM plasticity_rules WHERE brain_id=?1;", brain) != 0) {
        return vm_fail(vm, "sqlite: limpiar registro anterior");
    }

    /* bodies: una fila por cuerpo guardado (id = nombre del cuerpo). */
    {
        char programa[256];
        char hash[17];
        snprintf(programa, sizeof(programa),
                 "snapshot neurons=%d synapses=%d dt=%g plasticity_mode=%d",
                 vm->n_neurons, vm->n_synapses, vm->dt_ms,
                 vm->plasticity_mode);
        vm_fnv1a_hex(programa, hash);
        rc = sqlite3_prepare_v2(vm->db,
            "INSERT INTO bodies(id, brain_id, nombre, programa,"
            " hash_programa, activo) VALUES(?1, ?2, ?3, ?4, ?5, 1) "
            "ON CONFLICT(brain_id, nombre) DO UPDATE SET "
            "programa=excluded.programa,"
            "hash_programa=excluded.hash_programa, activo=1;",
            -1, &stmt, NULL);
        if (rc != VM_SQLITE_OK || stmt == NULL) {
            return vm_fail(vm, "sqlite: registrar cuerpo");
        }
        sqlite3_bind_text(stmt, 1, brain, -1, VM_SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 2, brain, -1, VM_SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 3, brain, -1, VM_SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 4, programa, -1, VM_SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 5, hash, -1, VM_SQLITE_TRANSIENT);
        rc = sqlite3_step(stmt);
        sqlite3_finalize(stmt);
        if (rc != VM_SQLITE_DONE) {
            return vm_fail(vm, "sqlite: registrar cuerpo");
        }
    }

    /* layers: una por modelo presente en la red. */
    long long layer_id_by_kind[5];
    for (int k = 0; k < 5; ++k) layer_id_by_kind[k] = -1;
    for (int kind = 0; kind < 5; ++kind) {
        long count = 0;
        for (int i = 0; i < vm->n_neurons; ++i) {
            if (vm->neuron_kind[i] == kind) count++;
        }
        if (count == 0) continue;
        char params[160];
        snprintf(params, sizeof(params),
                 "{\"dt_ms\":%g,\"plasticity_mode\":%d}",
                 vm->dt_ms, vm->plasticity_mode);
        rc = sqlite3_prepare_v2(vm->db,
            "INSERT INTO layers(brain_id, nombre, n_neuronas, modelo,"
            " params_json) VALUES(?1, ?2, ?3, ?4, ?5);",
            -1, &stmt, NULL);
        if (rc != VM_SQLITE_OK || stmt == NULL) {
            return vm_fail(vm, "sqlite: registrar capa");
        }
        sqlite3_bind_text(stmt, 1, brain, -1, VM_SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 2, kind_names[kind], -1, VM_SQLITE_TRANSIENT);
        sqlite3_bind_double(stmt, 3, (double)count);
        sqlite3_bind_text(stmt, 4, kind_names[kind], -1, VM_SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 5, params, -1, VM_SQLITE_TRANSIENT);
        rc = sqlite3_step(stmt);
        sqlite3_finalize(stmt);
        if (rc != VM_SQLITE_DONE) {
            return vm_fail(vm, "sqlite: registrar capa");
        }
        layer_id_by_kind[kind] = sqlite3_last_insert_rowid(vm->db);
    }

    /* neurons: indice -> fila (para las FK de synapses). */
    long long *neuron_ids = (long long *)malloc(
        (size_t)(vm->n_neurons > 0 ? vm->n_neurons : 1) * sizeof(long long));
    if (neuron_ids == NULL) return vm_fail(vm, "sin memoria en registro");
    rc = sqlite3_prepare_v2(vm->db,
        "INSERT INTO neurons(layer_id, indice, params_json) "
        "VALUES(?1, ?2, ?3);", -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) {
        free(neuron_ids);
        return vm_fail(vm, "sqlite: registrar neuronas");
    }
    for (int i = 0; i < vm->n_neurons; ++i) {
        char json[1024];
        int kind = vm->neuron_kind[i];
        switch (kind) {
        case 1:
            snprintf(json, sizeof(json),
                     "{\"kind\":\"Izhikevich\",\"a\":%g,\"b\":%g,\"c\":%g,"
                     "\"d\":%g,\"v\":%g,\"u\":%g,\"i_ext\":%g,\"spikes\":%ld}",
                     vm->izh_neurons[i].a, vm->izh_neurons[i].b,
                     vm->izh_neurons[i].c, vm->izh_neurons[i].d,
                     vm->izh_neurons[i].v, vm->izh_neurons[i].u,
                     vm->base_ext[i], vm->spike_counts[i]);
            break;
        case 2:
            snprintf(json, sizeof(json),
                     "{\"kind\":\"AdEx\",\"tau_m\":%g,\"v_rest\":%g,"
                     "\"v_thresh\":%g,\"v_reset\":%g,\"r_m\":%g,"
                     "\"delta_t\":%g,\"tau_w\":%g,\"a\":%g,\"b\":%g,"
                     "\"v\":%g,\"w\":%g,\"i_ext\":%g,\"spikes\":%ld}",
                     vm->adex_neurons[i].tau_m, vm->adex_neurons[i].v_rest,
                     vm->base_thresh[i], vm->adex_neurons[i].v_reset,
                     vm->adex_neurons[i].r_m, vm->adex_neurons[i].delta_t,
                     vm->adex_neurons[i].tau_w, vm->adex_neurons[i].a,
                     vm->adex_neurons[i].b, vm->adex_neurons[i].v,
                     vm->adex_neurons[i].w, vm->base_ext[i],
                     vm->spike_counts[i]);
            break;
        case 3:
            snprintf(json, sizeof(json),
                     "{\"kind\":\"Hodgkin-Huxley\",\"v\":%g,\"m\":%g,"
                     "\"h\":%g,\"n\":%g,\"i_ext\":%g,\"spikes\":%ld}",
                     vm->hh_neurons[i].v, vm->hh_neurons[i].m,
                     vm->hh_neurons[i].h, vm->hh_neurons[i].n,
                     vm->base_ext[i], vm->spike_counts[i]);
            break;
        case 4:
            snprintf(json, sizeof(json),
                     "{\"kind\":\"Multi2\",\"tau_m\":%g,\"v_rest\":%g,"
                     "\"v_thresh\":%g,\"v_reset\":%g,\"r_m\":%g,"
                     "\"tau_d\":%g,\"v_rest_d\":%g,\"r_d\":%g,\"g_c\":%g,"
                     "\"v_s\":%g,\"v_d\":%g,\"i_soma\":%g,\"i_dend\":%g,"
                     "\"spikes\":%ld}",
                     vm->multi_neurons[i].tau_m,
                     vm->multi_neurons[i].v_rest_s, vm->base_thresh[i],
                     vm->multi_neurons[i].v_reset,
                     vm->multi_neurons[i].r_m, vm->multi_neurons[i].tau_d,
                     vm->multi_neurons[i].v_rest_d,
                     vm->multi_neurons[i].r_d, vm->multi_neurons[i].g_c,
                     vm->multi_neurons[i].v_s, vm->multi_neurons[i].v_d,
                     vm->base_ext[i], vm->base_dend_ext[i],
                     vm->spike_counts[i]);
            break;
        default:
            snprintf(json, sizeof(json),
                     "{\"kind\":\"LIF\",\"tau_m\":%g,\"v_rest\":%g,"
                     "\"v_thresh\":%g,\"v_reset\":%g,\"r_m\":%g,"
                     "\"v\":%g,\"i_ext\":%g,\"spikes\":%ld}",
                     vm->neurons[i].tau_m, vm->neurons[i].v_rest,
                     vm->base_thresh[i], vm->neurons[i].v_reset,
                     vm->neurons[i].r_m, vm->neurons[i].v,
                     vm->base_ext[i], vm->spike_counts[i]);
            break;
        }
        sqlite3_bind_double(stmt, 1, (double)layer_id_by_kind[kind]);
        sqlite3_bind_double(stmt, 2, (double)i);
        sqlite3_bind_text(stmt, 3, json, -1, VM_SQLITE_TRANSIENT);
        rc = sqlite3_step(stmt);
        if (rc != VM_SQLITE_DONE) {
            sqlite3_finalize(stmt);
            free(neuron_ids);
            return vm_fail(vm, "sqlite: registrar neurona");
        }
        neuron_ids[i] = sqlite3_last_insert_rowid(vm->db);
        sqlite3_reset(stmt);
    }
    sqlite3_finalize(stmt);

    /* synapses: pre/post como filas de neurons (FK, invariante I1). El
     * Apendice B admite una sinapsis por pareja (UNIQUE (pre, post)): si una
     * pareja tiene dos (basica + quimica), aqui queda la primera; la red
     * completa esta en snapshot_synapses, que es lo que carga `cargar`. */
    rc = sqlite3_prepare_v2(vm->db,
        "INSERT OR IGNORE INTO synapses(brain_id, pre, post, peso, retardo_ms,"
        " regla, params_json) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7);",
        -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) {
        free(neuron_ids);
        return vm_fail(vm, "sqlite: registrar sinapsis");
    }
    for (int e = 0; e < vm->n_synapses; ++e) {
        int is_basic = vm->syn_is_basic[e];
        const char *regla = (is_basic == 2) ? "electrical"
                          : (is_basic == 1) ? "basic"
                          : vm->synapses[e].nmda ? "NMDA" : "chemical";
        double peso = is_basic ? vm->basics[e].conductance
                               : vm->synapses[e].w;
        double retardo = is_basic ? vm->basics[e].delay
                                  : vm->synapses[e].delay;
        char json[512];
        snprintf(json, sizeof(json),
                 "{\"conductance\":%g,\"tau_rise\":%g,\"tau_decay\":%g,"
                 "\"reversal\":%g,\"g\":%g,\"active\":%d,\"nmda\":%d}",
                 is_basic ? vm->basics[e].conductance
                          : vm->synapses[e].conductance,
                 is_basic ? 0.5 : vm->synapses[e].tau_rise,
                 is_basic ? 5.0 : vm->synapses[e].tau_decay,
                 is_basic ? vm->basics[e].reversal
                          : vm->synapses[e].reversal,
                 is_basic ? 0.0 : vm->synapses[e].g,
                 vm->syn_active[e] ? 1 : 0,
                 (is_basic == 0 && vm->synapses[e].nmda) ? 1 : 0);
        sqlite3_bind_text(stmt, 1, brain, -1, VM_SQLITE_TRANSIENT);
        sqlite3_bind_double(stmt, 2, (double)neuron_ids[vm->syn_pre[e]]);
        sqlite3_bind_double(stmt, 3, (double)neuron_ids[vm->syn_post[e]]);
        sqlite3_bind_double(stmt, 4, peso);
        sqlite3_bind_double(stmt, 5, retardo);
        sqlite3_bind_text(stmt, 6, regla, -1, VM_SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 7, json, -1, VM_SQLITE_TRANSIENT);
        rc = sqlite3_step(stmt);
        if (rc != VM_SQLITE_DONE) {
            sqlite3_finalize(stmt);
            free(neuron_ids);
            return vm_fail(vm, "sqlite: registrar sinapsis");
        }
        sqlite3_reset(stmt);
    }
    sqlite3_finalize(stmt);
    free(neuron_ids);

    /* plasticity_rules: modo vigente + parametros de modulacion. */
    {
        char params[384];
        snprintf(params, sizeof(params),
                 "{\"dopamine\":%g,\"homeo_target_hz\":%g,"
                 "\"homeo_eta\":%g,\"homeo_tau_ms\":%g,"
                 "\"prune_period_steps\":%ld,\"prune_w_threshold\":%g}",
                 vm->dopamine, vm->homeo_target_hz, vm->homeo_eta,
                 vm->homeo_tau_ms, vm->prune_period_steps,
                 vm->prune_w_threshold);
        rc = sqlite3_prepare_v2(vm->db,
            "INSERT INTO plasticity_rules(brain_id, nombre, params_json) "
            "VALUES(?1, ?2, ?3) "
            "ON CONFLICT(brain_id, nombre) DO UPDATE SET "
            "params_json=excluded.params_json;",
            -1, &stmt, NULL);
        if (rc != VM_SQLITE_OK || stmt == NULL) {
            return vm_fail(vm, "sqlite: registrar regla de plasticidad");
        }
        sqlite3_bind_text(stmt, 1, brain, -1, VM_SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 2, mode_names[vm->plasticity_mode],
                          -1, VM_SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 3, params, -1, VM_SQLITE_TRANSIENT);
        rc = sqlite3_step(stmt);
        sqlite3_finalize(stmt);
        if (rc != VM_SQLITE_DONE) {
            return vm_fail(vm, "sqlite: registrar regla de plasticidad");
        }
    }

    /* metrics del snapshot (observabilidad). */
    {
        long total_spikes = 0;
        for (int i = 0; i < vm->n_neurons; ++i) {
            total_spikes += vm->spike_counts[i];
        }
        vm_record_metric(vm, "snapshot.neurons", (double)vm->n_neurons,
                         "neuronas");
        vm_record_metric(vm, "snapshot.synapses", (double)vm->n_synapses,
                         "sinapsis");
        vm_record_metric(vm, "snapshot.spikes", (double)total_spikes,
                         "spikes");
    }
    return 0;
}

static int vm_snapshot_save(Vm *vm, const char *brain)
{
    int own_tx = !vm->in_tx;
    if (own_tx && vm_exec_sql(vm, "BEGIN;") != 0) return -1;

    sqlite3_stmt *stmt = NULL;
    int rc = sqlite3_prepare_v2(vm->db,
        "DELETE FROM snapshot_neurons WHERE brain=?1;", -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) {
        if (own_tx) vm_exec_sql(vm, "ROLLBACK;");
        return vm_fail(vm, "sqlite: prepare snapshot");
    }
    sqlite3_bind_text(stmt, 1, brain, -1, VM_SQLITE_TRANSIENT);
    sqlite3_step(stmt);
    sqlite3_finalize(stmt);

    rc = sqlite3_prepare_v2(vm->db,
        "DELETE FROM snapshot_synapses WHERE brain=?1;", -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) {
        if (own_tx) vm_exec_sql(vm, "ROLLBACK;");
        return vm_fail(vm, "sqlite: prepare snapshot");
    }
    sqlite3_bind_text(stmt, 1, brain, -1, VM_SQLITE_TRANSIENT);
    sqlite3_step(stmt);
    sqlite3_finalize(stmt);

    rc = sqlite3_prepare_v2(vm->db,
        "INSERT INTO snapshot_neurons VALUES"
        "(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,"
        "?18,?19,?20,?21,?22,?23,?24,?25,?26,?27,?28,?29,?30,?31,?32,?33,?34);",
        -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) {
        if (own_tx) vm_exec_sql(vm, "ROLLBACK;");
        return vm_fail(vm, "sqlite: prepare snapshot");
    }
    for (int i = 0; i < vm->n_neurons; ++i) {
        if (!isfinite(vm_neuron_v(vm, i))) {
            sqlite3_finalize(stmt);
            if (own_tx) vm_exec_sql(vm, "ROLLBACK;");
            return vm_fail(vm, "no se puede guardar: una neurona tiene un "
                               "voltaje imposible (corriente excesiva)");
        }
        LIF *n = &vm->neurons[i];
        sqlite3_bind_text(stmt, 1, brain, -1, VM_SQLITE_TRANSIENT);
        sqlite3_bind_double(stmt, 2, (double)i);
        sqlite3_bind_double(stmt, 3, n->tau_m);
        sqlite3_bind_double(stmt, 4, n->v_rest);
        sqlite3_bind_double(stmt, 5, vm->base_thresh[i]);
        sqlite3_bind_double(stmt, 6, n->v_reset);
        sqlite3_bind_double(stmt, 7, n->r_m);
        sqlite3_bind_double(stmt, 8, vm_neuron_v(vm, i));
        sqlite3_bind_double(stmt, 9, vm->base_ext[i]);
        sqlite3_bind_double(stmt, 10, (double)vm->spike_counts[i]);
        sqlite3_bind_double(stmt, 11, (double)vm->neuron_kind[i]);
        sqlite3_bind_double(stmt, 12, vm->izh_neurons[i].a);
        sqlite3_bind_double(stmt, 13, vm->izh_neurons[i].b);
        sqlite3_bind_double(stmt, 14, vm->izh_neurons[i].c);
        sqlite3_bind_double(stmt, 15, vm->izh_neurons[i].d);
        sqlite3_bind_double(stmt, 16, vm->izh_neurons[i].v);
        sqlite3_bind_double(stmt, 17, vm->izh_neurons[i].u);
        sqlite3_bind_double(stmt, 18, vm->adex_neurons[i].delta_t);
        sqlite3_bind_double(stmt, 19, vm->adex_neurons[i].tau_w);
        sqlite3_bind_double(stmt, 20, vm->adex_neurons[i].a);
        sqlite3_bind_double(stmt, 21, vm->adex_neurons[i].b);
        sqlite3_bind_double(stmt, 22, vm->adex_neurons[i].v);
        sqlite3_bind_double(stmt, 23, vm->adex_neurons[i].w);
        sqlite3_bind_double(stmt, 24, vm->hh_neurons[i].v);
        sqlite3_bind_double(stmt, 25, vm->hh_neurons[i].m);
        sqlite3_bind_double(stmt, 26, vm->hh_neurons[i].h);
        sqlite3_bind_double(stmt, 27, vm->hh_neurons[i].n);
        sqlite3_bind_double(stmt, 28, vm->multi_neurons[i].tau_d);
        sqlite3_bind_double(stmt, 29, vm->multi_neurons[i].v_rest_d);
        sqlite3_bind_double(stmt, 30, vm->multi_neurons[i].r_d);
        sqlite3_bind_double(stmt, 31, vm->multi_neurons[i].g_c);
        sqlite3_bind_double(stmt, 32, vm->multi_neurons[i].v_s);
        sqlite3_bind_double(stmt, 33, vm->multi_neurons[i].v_d);
        sqlite3_bind_double(stmt, 34, vm->base_dend_ext[i]);
        if (sqlite3_step(stmt) != VM_SQLITE_DONE) {
            sqlite3_finalize(stmt);
            if (own_tx) vm_exec_sql(vm, "ROLLBACK;");
            return vm_fail(vm, "sqlite: guardar neurona");
        }
        sqlite3_reset(stmt);
    }
    sqlite3_finalize(stmt);

    rc = sqlite3_prepare_v2(vm->db,
        "INSERT INTO snapshot_synapses(brain, pre_idx, post_idx, delay,"
        " conductance, tau_rise, tau_decay, reversal, w, g, g_rise,"
        " is_basic, active, nmda, rigidez, syn_idx) VALUES"
        "(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16);",
        -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) {
        if (own_tx) vm_exec_sql(vm, "ROLLBACK;");
        return vm_fail(vm, "sqlite: prepare snapshot");
    }
    for (int e = 0; e < vm->n_synapses; ++e) {
        ChemicalSynapse *s = &vm->synapses[e];
        int is_basic = vm->syn_is_basic[e];
        sqlite3_bind_text(stmt, 1, brain, -1, VM_SQLITE_TRANSIENT);
        sqlite3_bind_double(stmt, 2, (double)vm->syn_pre[e]);
        sqlite3_bind_double(stmt, 3, (double)vm->syn_post[e]);
        sqlite3_bind_double(stmt, 4, is_basic ? vm->basics[e].delay : s->delay);
        sqlite3_bind_double(stmt, 5, is_basic ? vm->basics[e].conductance : s->conductance);
        sqlite3_bind_double(stmt, 6, is_basic ? 0.5 : s->tau_rise);
        sqlite3_bind_double(stmt, 7, is_basic ? 5.0 : s->tau_decay);
        sqlite3_bind_double(stmt, 8, is_basic ? vm->basics[e].reversal : s->reversal);
        sqlite3_bind_double(stmt, 9, is_basic ? 0.0 : s->w);
        sqlite3_bind_double(stmt, 10, is_basic ? 0.0 : s->g);
        sqlite3_bind_double(stmt, 11, is_basic ? 0.0 : s->g_rise);
        sqlite3_bind_double(stmt, 12, (double)is_basic);
        sqlite3_bind_double(stmt, 13, vm->syn_active[e] ? 1.0 : 0.0);
        sqlite3_bind_double(stmt, 14,
                            (is_basic == 0 && s->nmda) ? 1.0 : 0.0);
        sqlite3_bind_double(stmt, 15, vm->syn_rigid[e]);
        sqlite3_bind_double(stmt, 16, (double)e);
        if (sqlite3_step(stmt) != VM_SQLITE_DONE) {
            sqlite3_finalize(stmt);
            if (own_tx) vm_exec_sql(vm, "ROLLBACK;");
            return vm_fail(vm, "sqlite: guardar sinapsis");
        }
        sqlite3_reset(stmt);
    }
    sqlite3_finalize(stmt);

    if (vm_snapshot_register(vm, brain) != 0) {
        if (own_tx) vm_exec_sql(vm, "ROLLBACK;");
        return -1;
    }
    if (own_tx && vm_exec_sql(vm, "COMMIT;") != 0) return -1;
    {
        char detalle[160];
        snprintf(detalle, sizeof(detalle),
                 "{\"neurons\":%d,\"synapses\":%d}",
                 vm->n_neurons, vm->n_synapses);
        vm_audit_event(vm, "vm", "snapshot_save", brain, detalle);
    }
    return 0;
}

static int vm_snapshot_load(Vm *vm, const char *brain)
{
    sqlite3_stmt *stmt = NULL;
    int rc = sqlite3_prepare_v2(vm->db,
        "SELECT idx,tau_m,v_rest,v_thresh,v_reset,r_m,v,i_ext,spike_count,"
        "kind,izh_a,izh_b,izh_c,izh_d,izh_v,izh_u,"
        "adex_delta_t,adex_tau_w,adex_a,adex_b,adex_v,adex_w,"
        "hh_v,hh_m,hh_h,hh_n,"
        "multi_tau_d,multi_v_rest_d,multi_r_d,multi_g_c,multi_vs,multi_vd,"
        "multi_idend "
        "FROM snapshot_neurons WHERE brain=?1 ORDER BY idx;",
        -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) {
        return vm_fail(vm, "sqlite: prepare carga");
    }
    sqlite3_bind_text(stmt, 1, brain, -1, VM_SQLITE_TRANSIENT);

    /* Cargar en temporales y solo sustituir si hay filas. */
    int found = 0;
    int new_n = 0;
    rc = sqlite3_step(stmt);
    while (rc == VM_SQLITE_ROW) {
        found = 1;
        int idx = (int)sqlite3_column_int64(stmt, 0);
        if (idx < 0 || idx >= VM_MAX_NEURONS) {
            sqlite3_finalize(stmt);
            return vm_fail(vm, "snapshot corrupto: indice invalido");
        }
        if (vm_reserve_neurons(vm, (size_t)idx + 1) != 0) {
            sqlite3_finalize(stmt);
            return -1;
        }
        int kind = (int)sqlite3_column_int64(stmt, 9);
        if (kind < 0 || kind > 4) {
            sqlite3_finalize(stmt);
            return vm_fail(vm, "snapshot corrupto: tipo de neurona invalido");
        }
        double i_dend = (kind == 4) ? sqlite3_column_double(stmt, 32) : 0.0;
        vm_reset_neuron_slot(vm, idx, kind,
                             sqlite3_column_double(stmt, 7), i_dend,
                             sqlite3_column_double(stmt, 3));
        if (kind == 1) {
            izh_init(&vm->izh_neurons[idx],
                     sqlite3_column_double(stmt, 10),
                     sqlite3_column_double(stmt, 11),
                     sqlite3_column_double(stmt, 12),
                     sqlite3_column_double(stmt, 13));
            vm->izh_neurons[idx].v = sqlite3_column_double(stmt, 14);
            vm->izh_neurons[idx].u = sqlite3_column_double(stmt, 15);
            vm->izh_neurons[idx].i_ext = vm->base_ext[idx];
            lif_init(&vm->neurons[idx],
                     sqlite3_column_double(stmt, 1),
                     sqlite3_column_double(stmt, 2),
                     sqlite3_column_double(stmt, 3),
                     sqlite3_column_double(stmt, 4),
                     sqlite3_column_double(stmt, 5));
        } else if (kind == 2) {
            adex_init(&vm->adex_neurons[idx],
                      sqlite3_column_double(stmt, 1),
                      sqlite3_column_double(stmt, 2),
                      sqlite3_column_double(stmt, 3),
                      sqlite3_column_double(stmt, 4),
                      sqlite3_column_double(stmt, 5),
                      sqlite3_column_double(stmt, 16),
                      sqlite3_column_double(stmt, 17),
                      sqlite3_column_double(stmt, 18),
                      sqlite3_column_double(stmt, 19));
            vm->adex_neurons[idx].v = sqlite3_column_double(stmt, 20);
            vm->adex_neurons[idx].w = sqlite3_column_double(stmt, 21);
            vm->adex_neurons[idx].i_ext = vm->base_ext[idx];
            lif_init(&vm->neurons[idx],
                     sqlite3_column_double(stmt, 1),
                     sqlite3_column_double(stmt, 2),
                     sqlite3_column_double(stmt, 3),
                     sqlite3_column_double(stmt, 4),
                     sqlite3_column_double(stmt, 5));
            vm->neurons[idx].i_ext = vm->base_ext[idx];
        } else if (kind == 3) {
            hh_init(&vm->hh_neurons[idx]);
            vm->hh_neurons[idx].v = sqlite3_column_double(stmt, 22);
            vm->hh_neurons[idx].prev_v = vm->hh_neurons[idx].v;
            vm->hh_neurons[idx].m = sqlite3_column_double(stmt, 23);
            vm->hh_neurons[idx].h = sqlite3_column_double(stmt, 24);
            vm->hh_neurons[idx].n = sqlite3_column_double(stmt, 25);
            vm->hh_neurons[idx].i_ext = vm->base_ext[idx];
            lif_init(&vm->neurons[idx], 20.0, -70.0, -55.0, -75.0, 100.0);
            vm->neurons[idx].i_ext = vm->base_ext[idx];
        } else if (kind == 4) {
            multi2_init(&vm->multi_neurons[idx],
                        sqlite3_column_double(stmt, 1),
                        sqlite3_column_double(stmt, 2),
                        sqlite3_column_double(stmt, 3),
                        sqlite3_column_double(stmt, 4),
                        sqlite3_column_double(stmt, 5),
                        sqlite3_column_double(stmt, 26),
                        sqlite3_column_double(stmt, 27),
                        sqlite3_column_double(stmt, 28),
                        sqlite3_column_double(stmt, 29));
            vm->multi_neurons[idx].v_s = sqlite3_column_double(stmt, 30);
            vm->multi_neurons[idx].v_d = sqlite3_column_double(stmt, 31);
            vm->multi_neurons[idx].i_soma = vm->base_ext[idx];
            vm->multi_neurons[idx].i_dend = vm->base_dend_ext[idx];
            lif_init(&vm->neurons[idx],
                     sqlite3_column_double(stmt, 1),
                     sqlite3_column_double(stmt, 2),
                     sqlite3_column_double(stmt, 3),
                     sqlite3_column_double(stmt, 4),
                     sqlite3_column_double(stmt, 5));
            vm->neurons[idx].i_ext = vm->base_ext[idx];
        } else {
            lif_init(&vm->neurons[idx],
                     sqlite3_column_double(stmt, 1),
                     sqlite3_column_double(stmt, 2),
                     sqlite3_column_double(stmt, 3),
                     sqlite3_column_double(stmt, 4),
                     sqlite3_column_double(stmt, 5));
            vm->neurons[idx].v = sqlite3_column_double(stmt, 6);
            vm->neurons[idx].i_ext = vm->base_ext[idx];
        }
        vm->spike_counts[idx] = (long)sqlite3_column_int64(stmt, 8);
        if (idx + 1 > new_n) new_n = idx + 1;
        rc = sqlite3_step(stmt);
    }
    sqlite3_finalize(stmt);
    if (!found) {
        return vm_fail(vm, "cuerpo no encontrado en snapshot");
    }
    vm->n_neurons = new_n;

    rc = sqlite3_prepare_v2(vm->db,
        "SELECT pre_idx,post_idx,delay,conductance,tau_rise,tau_decay,"
        "reversal,w,g,g_rise,is_basic,active,nmda,rigidez "
        "FROM snapshot_synapses WHERE brain=?1 "
        "ORDER BY syn_idx;",
        -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) {
        return vm_fail(vm, "sqlite: prepare carga");
    }
    sqlite3_bind_text(stmt, 1, brain, -1, VM_SQLITE_TRANSIENT);
    vm->n_synapses = 0;
    vm->n_dead = 0;
    vm->topo_gen++;
    rc = sqlite3_step(stmt);
    while (rc == VM_SQLITE_ROW) {
        int e = vm->n_synapses;
        if (e >= VM_MAX_SYNAPSES) {
            sqlite3_finalize(stmt);
            return vm_fail(vm, "snapshot corrupto: demasiadas sinapsis");
        }
        if (vm_reserve_synapses(vm, (size_t)e + 1) != 0) {
            sqlite3_finalize(stmt);
            return -1;
        }
        int pre = (int)sqlite3_column_int64(stmt, 0);
        int post = (int)sqlite3_column_int64(stmt, 1);
        double delay = sqlite3_column_double(stmt, 2);
        double cond = sqlite3_column_double(stmt, 3);
        double rise = sqlite3_column_double(stmt, 4);
        double decay = sqlite3_column_double(stmt, 5);
        double rev = sqlite3_column_double(stmt, 6);
        int is_basic = (int)sqlite3_column_int64(stmt, 10);
        vm->syn_is_basic[e] = is_basic;
        vm->syn_active[e] = sqlite3_column_int64(stmt, 11) ? 1 : 0;
        vm->syn_elig[e] = 0.0;
        vm->syn_rigid[e] = sqlite3_column_double(stmt, 13);
        if (!vm->syn_active[e]) vm->n_dead++;
        if (is_basic) {
            synapse_init(&vm->basics[e], delay, cond, rev, post);
        } else {
            chemical_init(&vm->synapses[e], delay, cond, rise, decay, rev, post);
            vm->synapses[e].w = sqlite3_column_double(stmt, 7);
            vm->synapses[e].g = sqlite3_column_double(stmt, 8);
            vm->synapses[e].g_rise = sqlite3_column_double(stmt, 9);
            vm->synapses[e].nmda = sqlite3_column_int64(stmt, 12) ? 1 : 0;
            vm->syn_decay_g[e] = exp(-vm->dt_ms / decay);
            vm->syn_decay_rise[e] = exp(-vm->dt_ms / rise);
            vm->syn_peak[e] = chemical_normalization_peak(&vm->synapses[e]);
        }
        vm->syn_pre[e] = pre;
        vm->syn_post[e] = post;
        vm->n_synapses++;
        rc = sqlite3_step(stmt);
    }
    sqlite3_finalize(stmt);
    {
        char detalle[160];
        snprintf(detalle, sizeof(detalle),
                 "{\"neurons\":%d,\"synapses\":%d}",
                 vm->n_neurons, vm->n_synapses);
        vm_audit_event(vm, "vm", "snapshot_load", brain, detalle);
    }
    return 0;
}

static int vm_registry_count(Vm *vm, const char *sql, const char *brain,
                             long *out)
{
    sqlite3_stmt *stmt = NULL;
    int rc = sqlite3_prepare_v2(vm->db, sql, -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) return -1;
    if (brain != NULL) {
        sqlite3_bind_text(stmt, 1, brain, -1, VM_SQLITE_TRANSIENT);
    }
    int ok = (sqlite3_step(stmt) == VM_SQLITE_ROW);
    if (ok) *out = (long)sqlite3_column_int64(stmt, 0);
    sqlite3_finalize(stmt);
    return ok ? 0 : -1;
}

int vm_registry_info(Vm *vm, const char *brain, VmRegistryInfo *out)
{
    if (vm == NULL || brain == NULL || out == NULL) return -1;
    memset(out, 0, sizeof(*out));
    if (vm_registry_count(vm,
            "SELECT COUNT(*) FROM bodies WHERE brain_id=?1;",
            brain, &out->bodies) != 0) return -1;
    if (vm_registry_count(vm,
            "SELECT COUNT(*) FROM layers WHERE brain_id=?1;",
            brain, &out->layers) != 0) return -1;
    if (vm_registry_count(vm,
            "SELECT COUNT(*) FROM neurons n JOIN layers l"
            " ON l.id=n.layer_id WHERE l.brain_id=?1;",
            brain, &out->neurons) != 0) return -1;
    if (vm_registry_count(vm,
            "SELECT COUNT(*) FROM synapses WHERE brain_id=?1;",
            brain, &out->synapses) != 0) return -1;
    if (vm_registry_count(vm,
            "SELECT COUNT(*) FROM synapses s"
            " JOIN neurons pn ON pn.id=s.pre"
            " JOIN neurons dn ON dn.id=s.post WHERE s.brain_id=?1;",
            brain, &out->joined_synapses) != 0) return -1;
    if (vm_registry_count(vm,
            "SELECT COUNT(*) FROM plasticity_rules WHERE brain_id=?1;",
            brain, &out->plasticity_rules) != 0) return -1;
    if (vm_registry_count(vm, "SELECT COUNT(*) FROM metrics;",
                          NULL, &out->metrics) != 0) return -1;
    if (vm_registry_count(vm, "SELECT COUNT(*) FROM audit_log;",
                          NULL, &out->audit_log) != 0) return -1;
    return 0;
}

/* Una sesion abierta por un proceso de esta maquina que ya no existe (se
 * cayo sin pasar por vm_destroy, p. ej. con kill -9) no puede cerrarse
 * nunca: se marca como abortada para que no bloquee el cuerpo. Las de otra
 * maquina o de un proceso vivo se respetan. */
static void vm_abort_dead_sessions(Vm *vm, const char *brain)
{
    char host[256];
    if (gethostname(host, sizeof(host)) != 0) return;
    host[sizeof(host) - 1] = '\0';
    sqlite3_stmt *stmt = NULL;
    if (sqlite3_prepare_v2(vm->db,
            "SELECT id, pid FROM sessions WHERE brain_id=?1"
            " AND estado='abierta' AND host=?2;", -1, &stmt, NULL)
            != VM_SQLITE_OK || stmt == NULL) {
        return;
    }
    sqlite3_bind_text(stmt, 1, brain, -1, VM_SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 2, host, -1, VM_SQLITE_TRANSIENT);
    char dead[64][32];
    int n_dead = 0;
    while (n_dead < 64 && sqlite3_step(stmt) == VM_SQLITE_ROW) {
        long pid = (long)sqlite3_column_int64(stmt, 1);
        if (pid <= 0 || (kill((pid_t)pid, 0) == 0 || errno != ESRCH)) {
            continue; /* vivo, o no se puede saber: se respeta */
        }
        const char *id = (const char *)sqlite3_column_text(stmt, 0);
        snprintf(dead[n_dead++], sizeof(dead[0]), "%s",
                 id != NULL ? id : "");
    }
    sqlite3_finalize(stmt);
    char fin_text[40];
    vm_now_text(fin_text, sizeof(fin_text));
    for (int i = 0; i < n_dead; ++i) {
        if (sqlite3_prepare_v2(vm->db,
                "UPDATE sessions SET estado='abortada', fin=?2 WHERE id=?1;",
                -1, &stmt, NULL) != VM_SQLITE_OK || stmt == NULL) {
            return;
        }
        sqlite3_bind_text(stmt, 1, dead[i], -1, VM_SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 2, fin_text, -1, VM_SQLITE_TRANSIENT);
        sqlite3_step(stmt);
        sqlite3_finalize(stmt);
        vm_audit_event(vm, "vm", "session_abort", brain, "{\"motivo\":\"proceso muerto\"}");
    }
}

static int vm_session_open(Vm *vm, const char *brain)
{
    if (vm->session_id != 0) {
        return vm_fail(vm, "ya hay una sesion abierta");
    }
    /* Conflicto tambien al abrir: otra sesion (VM/proceso) con este
     * cuerpo sigue abierta (estado='abierta'); se falla antes de nada.
     * El bloqueo optimista al commitear sigue protegiendo la carrera
     * entre la apertura y el commit. */
    vm_abort_dead_sessions(vm, brain);
    {
        sqlite3_stmt *chk = NULL;
        int crc = sqlite3_prepare_v2(vm->db,
            "SELECT COUNT(*) FROM sessions WHERE brain_id=?1"
            " AND estado='abierta';",
            -1, &chk, NULL);
        if (crc == VM_SQLITE_OK && chk != NULL) {
            sqlite3_bind_text(chk, 1, brain, -1, VM_SQLITE_TRANSIENT);
            long open_sessions = 0;
            if (sqlite3_step(chk) == VM_SQLITE_ROW) {
                open_sessions = (long)sqlite3_column_int64(chk, 0);
            }
            sqlite3_finalize(chk);
            if (open_sessions > 0) {
                return vm_fail(vm,
                               "conflicto al abrir: sesion ya abierta "
                               "para este cuerpo");
            }
        }
    }
    /* Bloqueo optimista: la version vive en brains; abrir sesion lee la
     * version actual y TX_COMMIT solo avanza si nadie la movio. */
    sqlite3_stmt *stmt = NULL;
    char time_text[64];
    vm_now_text(time_text, sizeof(time_text));
    int rc = sqlite3_prepare_v2(vm->db,
        "INSERT INTO brains(id, nombre, version, dim_embedding,"
        " creado_en, actualizado_en) VALUES(?1, ?1, 0, 64, ?2, ?2) "
        "ON CONFLICT(id) DO NOTHING;",
        -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) {
        return vm_fail(vm, "sqlite: prepare sesion");
    }
    sqlite3_bind_text(stmt, 1, brain, -1, VM_SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 2, time_text, -1, VM_SQLITE_TRANSIENT);
    sqlite3_step(stmt);
    sqlite3_finalize(stmt);

    rc = sqlite3_prepare_v2(vm->db,
        "SELECT version FROM brains WHERE id=?1;",
        -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) {
        return vm_fail(vm, "sqlite: prepare sesion");
    }
    sqlite3_bind_text(stmt, 1, brain, -1, VM_SQLITE_TRANSIENT);
    int version = 0;
    if (sqlite3_step(stmt) == VM_SQLITE_ROW) {
        version = (int)sqlite3_column_int64(stmt, 0);
    }
    sqlite3_finalize(stmt);

    /* id TEXT de sesion: siguiente entero libre (las filas migradas
     * conservan su id numerico como texto). */
    long new_session_id = 1;
    rc = sqlite3_prepare_v2(vm->db,
        "SELECT COALESCE(MAX(CAST(id AS INTEGER)),0)+1 FROM sessions;",
        -1, &stmt, NULL);
    if (rc == VM_SQLITE_OK && stmt != NULL) {
        if (sqlite3_step(stmt) == VM_SQLITE_ROW) {
            new_session_id = (long)sqlite3_column_int64(stmt, 0);
        }
        sqlite3_finalize(stmt);
    }
    char session_id_text[32];
    snprintf(session_id_text, sizeof(session_id_text), "%ld",
             new_session_id);
    char host[256];
    if (gethostname(host, sizeof(host)) != 0) {
        snprintf(host, sizeof(host), "unknown");
    }
    rc = sqlite3_prepare_v2(vm->db,
        "INSERT INTO sessions(id, brain_id, inicio, estado,"
        " version_inicio, pid, host)"
        " VALUES(?1, ?2, ?3, 'abierta', ?4, ?5, ?6);",
        -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) {
        return vm_fail(vm, "sqlite: prepare sesion");
    }
    sqlite3_bind_text(stmt, 1, session_id_text, -1, VM_SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 2, brain, -1, VM_SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 3, time_text, -1, VM_SQLITE_TRANSIENT);
    sqlite3_bind_double(stmt, 4, (double)version);
    sqlite3_bind_double(stmt, 5, (double)getpid());
    sqlite3_bind_text(stmt, 6, host, -1, VM_SQLITE_TRANSIENT);
    rc = sqlite3_step(stmt);
    sqlite3_finalize(stmt);
    if (rc != VM_SQLITE_DONE) {
        return vm_fail(vm, "sqlite: abrir sesion");
    }
    vm->session_id = new_session_id;
    vm->session_version = version;
    free(vm->session_brain);
    vm->session_brain = (char *)malloc(strlen(brain) + 1);
    if (vm->session_brain == NULL) return vm_fail(vm, "sin memoria");
    strcpy(vm->session_brain, brain);
    {
        char detalle[128];
        snprintf(detalle, sizeof(detalle), "{\"version\":%d}", version);
        vm_audit_event(vm, "vm", "session_open", brain, detalle);
    }
    return 0;
}

static int vm_session_close(Vm *vm)
{
    if (vm->session_id == 0) {
        return vm_fail(vm, "no hay sesion abierta");
    }
    if (vm->in_tx) {
        if (vm_exec_sql(vm, "ROLLBACK;") != 0) return -1;
        vm->in_tx = 0;
    }
    sqlite3_stmt *stmt = NULL;
    int rc = sqlite3_prepare_v2(vm->db,
        "UPDATE sessions SET estado='cerrada', fin=?2 WHERE id=?1;",
        -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) {
        return vm_fail(vm, "sqlite: cerrar sesion");
    }
    {
        char id_text[32];
        char fin_text[64];
        snprintf(id_text, sizeof(id_text), "%ld", vm->session_id);
        vm_now_text(fin_text, sizeof(fin_text));
        sqlite3_bind_text(stmt, 1, id_text, -1, VM_SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 2, fin_text, -1, VM_SQLITE_TRANSIENT);
    }
    rc = sqlite3_step(stmt);
    sqlite3_finalize(stmt);
    if (rc != VM_SQLITE_DONE) {
        return vm_fail(vm, "sqlite: cerrar sesion");
    }
    vm_audit_event(vm, "vm", "session_close",
                   vm->session_brain != NULL ? vm->session_brain : "", "{}");
    free(vm->session_brain);
    vm->session_brain = NULL;
    vm->session_id = 0;
    vm->session_version = 0;
    return 0;
}

/* Avanza la red de la VM `steps` ticks: decaimiento, entrega con retardo,
 * corrientes sinapticas, integracion (5 modelos), spikes, plasticidad
 * segun modo (pairwise/triplet/BCM por fases, como la red de sim.c),
 * homeostasis de umbral LIF y poda periodica. */
/* Integra un paso con la corriente sinaptica dada; 1 si dispara. */
static int vm_step_neuron(Vm *vm, int i, double i_syn, double t)
{
    double dt = vm->dt_ms;
    switch (vm->neuron_kind[i]) {
    case 1:
        vm->izh_neurons[i].i_ext = vm->base_ext[i] + i_syn;
        izh_integrate(&vm->izh_neurons[i], dt);
        return izh_check_spike(&vm->izh_neurons[i], t);
    case 2:
        adex_integrate_i(&vm->adex_neurons[i], dt, vm->base_ext[i] + i_syn);
        return adex_check_spike(&vm->adex_neurons[i], t);
    case 3:
        hh_integrate_i(&vm->hh_neurons[i], dt, vm->base_ext[i] + i_syn);
        return hh_check_spike(&vm->hh_neurons[i], t);
    case 4:
        /* Sinapsis -> dendrita; EXCITE/base -> soma. */
        multi2_integrate_i(&vm->multi_neurons[i], dt, vm->base_ext[i],
                           vm->base_dend_ext[i] + i_syn);
        return multi2_check_spike(&vm->multi_neurons[i], t);
    default:
        lif_integrate_i(&vm->neurons[i], dt, vm->base_ext[i] + i_syn);
        return lif_check_spike(&vm->neurons[i], t);
    }
}

/* Deshace la parte de un cambio de peso que la rigidez no admite. */
static void vm_apply_rigidity(Vm *vm, int e, double before)
{
    if (vm->syn_rigid[e] > 0.0) {
        ChemicalSynapse *syn = &vm->synapses[e];
        syn->w = before + (1.0 - vm->syn_rigid[e]) * (syn->w - before);
    }
}

/* Actividad reciente de una neurona: un spike vale 1 y se desvanece. */
static double vm_activity(const Vm *vm, int i)
{
    if (vm->last_pre[i] < 0.0) return 0.0;
    return vm->activity[i] *
           exp(-(vm->time_ms - vm->last_pre[i]) / VM_ACTIVITY_TAU_MS);
}

/* Elimina una sinapsis quimica; su hueco se podra reutilizar. */
static void vm_disconnect(Vm *vm, int e)
{
    ChemicalSynapse *syn = &vm->synapses[e];
    vm->syn_active[e] = 0;
    vm->syn_elig[e] = 0.0;
    vm->n_dead++;
    vm->topo_gen++;
    syn->g = 0.0;
    syn->g_rise = 0.0;
    syn->pending_scheduled = 0;
    syn->pending_count = 0;
}

/* --- Modo 3 (recompensa): via rapida ----------------------------------
 * Una IA hecha en Soma tiene muchas sinapsis y casi todas quietas casi
 * siempre. La via general recorre todas en cada paso (para ver si estan
 * quietas y para decaer su traza); esta solo calcula:
 *   - las sinapsis vivas (live): las que recibieron un spike y aun tienen
 *     conductancia o entregas pendientes;
 *   - las trazas cuando se usan: traza * exp(-pasos * dt / tau), en vez de
 *     multiplicar en cada paso (mismo valor salvo redondeo);
 *   - la plasticidad de las sinapsis de las neuronas que disparan (adj_*).
 * Ademas da por apagado lo que ya no cuenta: una sinapsis cuya conductancia
 * baja de VM_LIVE_MIN (aportaria ~1e-9 pA; con SYN_FLUSH seguiria viva unos
 * 2 s simulados tras cada spike) y una LIF sin entrada a menos de
 * VM_REST_EPS mV del reposo (se deja en el reposo y no se integra).
 * Solo con sinapsis quimicas y sin homeostasis (si no, la general). Los
 * modos 0-2 no la usan: deben dar lo mismo que la via C (sim.c). */

#define VM_LIVE_MIN 1e-12
#define VM_REST_EPS 1e-9

/* La traza de la sinapsis e al paso actual (y la deja al dia). */
static double vm_elig_now(Vm *vm, int e)
{
    long n = vm->tick_count - vm->syn_elig_tick[e];
    double v = vm->syn_elig[e];
    if (n > 0 && v != 0.0) {
        v = syn_flush(v * exp(-(double)n * vm->dt_ms / vm->elig_tau_ms));
        vm->syn_elig[e] = v;
    }
    vm->syn_elig_tick[e] = vm->tick_count;
    return v;
}

static void vm_live_add(Vm *vm, int e)
{
    if (vm->syn_live[e]) return;
    vm->syn_live[e] = 1;
    vm->live[vm->n_live++] = e;
}

/* Rehace las listas de vecinos (CSR por neurona: sinapsis que salen y que
 * llegan) y la de vivas si la red cambio. 1 si la red admite la via rapida,
 * 0 si no, -1 sin memoria. */
static int vm_tick_prepare(Vm *vm)
{
    if (vm->adj_gen == vm->topo_gen && vm->adj_n_syn == vm->n_synapses &&
        vm->adj_n_neu == vm->n_neurons && vm->live != NULL) {
        return vm->adj_fast;
    }
    int n = vm->n_neurons, m = vm->n_synapses;
    vm->adj_fast = 1;
    for (int e = 0; e < m; ++e) {
        if (vm->syn_is_basic[e] != 0) vm->adj_fast = 0;
    }
    vm->adj_gen = vm->topo_gen;
    vm->adj_n_syn = m;
    vm->adj_n_neu = n;
    int *grown[5];
    size_t sizes[5] = {(size_t)n + 1, (size_t)m + 1, (size_t)n + 1,
                       (size_t)m + 1, (size_t)m + 1};
    int **fields[5] = {&vm->adj_out_start, &vm->adj_out, &vm->adj_in_start,
                       &vm->adj_in, &vm->live};
    for (int k = 0; k < 5; ++k) {
        grown[k] = (int *)realloc(*fields[k], sizes[k] * sizeof(int));
        if (grown[k] == NULL) return vm_fail(vm, "sin memoria para la red");
        *fields[k] = grown[k];
    }
    if (!vm->adj_fast) return 0;
    memset(vm->adj_out_start, 0, ((size_t)n + 1) * sizeof(int));
    memset(vm->adj_in_start, 0, ((size_t)n + 1) * sizeof(int));
    for (int e = 0; e < m; ++e) {
        if (!vm->syn_active[e]) continue;
        vm->adj_out_start[vm->syn_pre[e] + 1]++;
        vm->adj_in_start[vm->syn_post[e] + 1]++;
    }
    for (int i = 0; i < n; ++i) {
        vm->adj_out_start[i + 1] += vm->adj_out_start[i];
        vm->adj_in_start[i + 1] += vm->adj_in_start[i];
    }
    /* Rellena en orden de sinapsis: cada lista queda ordenada. */
    int *fill_out = (int *)malloc(((size_t)n + 1) * sizeof(int));
    int *fill_in = (int *)malloc(((size_t)n + 1) * sizeof(int));
    if (fill_out == NULL || fill_in == NULL) {
        free(fill_out);
        free(fill_in);
        return vm_fail(vm, "sin memoria para la red");
    }
    memcpy(fill_out, vm->adj_out_start, ((size_t)n + 1) * sizeof(int));
    memcpy(fill_in, vm->adj_in_start, ((size_t)n + 1) * sizeof(int));
    for (int e = 0; e < m; ++e) {
        if (!vm->syn_active[e]) continue;
        vm->adj_out[fill_out[vm->syn_pre[e]]++] = e;
        vm->adj_in[fill_in[vm->syn_post[e]]++] = e;
    }
    free(fill_out);
    free(fill_in);
    vm->n_live = 0;
    for (int e = 0; e < m; ++e) {
        const ChemicalSynapse *q = &vm->synapses[e];
        vm->syn_live[e] = 0;
        if (vm->syn_active[e] &&
            (q->g != 0.0 || q->g_rise != 0.0 || q->pending_scheduled)) {
            vm_live_add(vm, e);
        }
    }
    return 1;
}

/* Avanza `steps` pasos por la via rapida. 1 si la red no la admite (la
 * hace vm_do_tick por la general), 0 si bien, -1 si error. */
static int vm_tick_reward(Vm *vm, long steps, int record_idx)
{
    if (vm->homeo_target_hz > 0.0 || vm->sin_atajo) return 1;   /* por la general */
    int ok = vm_tick_prepare(vm);
    if (ok <= 0) return ok < 0 ? -1 : 1;
    double dt = vm->dt_ms;
    for (long s = 0; s < steps; ++s) {
        vm->time_ms += dt;
        vm->tick_count++;
        double t = vm->time_ms;
        memset(vm->i_syn, 0, (size_t)vm->n_neurons * sizeof(double));
        for (int k = 0; k < vm->n_live; ++k) {
            int e = vm->live[k];
            ChemicalSynapse *syn = &vm->synapses[e];
            if (!syn->pending_scheduled && fabs(syn->g) < VM_LIVE_MIN &&
                fabs(syn->g_rise) < VM_LIVE_MIN) {
                syn->g = 0.0;
                syn->g_rise = 0.0;
            }
            if (!vm->syn_active[e] ||
                (syn->g == 0.0 && syn->g_rise == 0.0 &&
                 !syn->pending_scheduled)) {
                /* Quieta: fuera de la lista hasta su proximo spike. */
                vm->syn_live[e] = 0;
                vm->live[k--] = vm->live[--vm->n_live];
                continue;
            }
            int post = vm->syn_post[e];
            double vpost = vm_neuron_v(vm, post);
            syn->g = syn_flush(syn->g * vm->syn_decay_g[e]);
            syn->g_rise = syn_flush(syn->g_rise * vm->syn_decay_rise[e]);
            chemical_deliver(syn, t);
            vm->i_syn[post] += chemical_current_pa_peak(syn, vpost,
                                                        vm->syn_peak[e]);
        }
        int any = 0;
        for (int i = 0; i < vm->n_neurons; ++i) {
            if (vm->neuron_kind[i] == 0 && vm->i_syn[i] == 0.0 &&
                vm->base_ext[i] == 0.0) {
                LIF *n = &vm->neurons[i];
                if (fabs(n->v - n->v_rest) < VM_REST_EPS &&
                    n->v_rest < n->v_thresh) {
                    n->v = n->v_rest;   /* en reposo y sin entrada: nada */
                    continue;
                }
            }
            if (vm_step_neuron(vm, i, vm->i_syn[i], t)) {
                vm->spiked[i] = 1;
                vm->spike_counts[i]++;
                any = 1;
            }
        }
        if (record_idx >= 0) {
            printf("%.6f,%.6f\n", t, vm_neuron_v(vm, record_idx));
        }
        if (any) {
            /* Como la via general: por sinapsis, primero lo del post y
             * luego lo del pre (con los ultimos tiempos aun sin cambiar). */
            for (int p = 0; p < vm->n_neurons; ++p) {
                if (!vm->spiked[p]) continue;
                for (int k = vm->adj_in_start[p]; k < vm->adj_in_start[p + 1]; ++k) {
                    int e = vm->adj_in[k];
                    double v = vm_elig_now(vm, e);
                    vm->syn_elig[e] = v + chemical_stdp_delta(
                        &vm->synapses[e], vm->last_pre[vm->syn_pre[e]], t);
                }
            }
            for (int p = 0; p < vm->n_neurons; ++p) {
                if (!vm->spiked[p]) continue;
                for (int k = vm->adj_out_start[p]; k < vm->adj_out_start[p + 1]; ++k) {
                    int e = vm->adj_out[k];
                    double v = vm_elig_now(vm, e);
                    vm->syn_elig[e] = v + chemical_stdp_delta(
                        &vm->synapses[e], t, vm->last_post[vm->syn_post[e]]);
                    chemical_schedule(&vm->synapses[e], t);
                    vm_live_add(vm, e);
                }
            }
            for (int i = 0; i < vm->n_neurons; ++i) {
                if (vm->spiked[i]) {
                    vm->activity[i] = vm_activity(vm, i) + 1.0;
                    if (vm->last_pre[i] >= 0.0) {
                        vm->last_isi[i] = t - vm->last_pre[i];
                    }
                    vm->last_pre[i] = t;
                    vm->last_post[i] = t;
                    vm->spiked[i] = 0;
                }
            }
        }
        if (vm->prune_period_steps > 0 &&
            (vm->tick_count % vm->prune_period_steps) == 0) {
            for (int e = 0; e < vm->n_synapses; ++e) {
                if (vm->syn_active[e] && vm->synapses[e].w <=
                    vm->prune_w_threshold) {
                    vm_disconnect(vm, e);
                }
            }
            if (vm_tick_prepare(vm) < 0) return -1;
        }
    }
    return 0;
}

static int vm_do_tick(Vm *vm, long steps, int record_idx)
{
    if (vm->plasticity_mode == VM_PLASTICITY_REWARD) {
        int r = vm_tick_reward(vm, steps, record_idx);
        if (r != 1) return r;   /* 1: la red no admite la via rapida */
    }
    /* Decaimiento y pico por sinapsis: precomputados al crearla. */
    double dt = vm->dt_ms;
    double homeo_decay = (vm->homeo_target_hz > 0.0)
        ? exp(-dt / vm->homeo_tau_ms) : 1.0;
    double bcm_decay = exp(-dt / 20.0);
    int by_reward = vm->plasticity_mode == VM_PLASTICITY_REWARD;
    double elig_decay = by_reward ? exp(-dt / vm->elig_tau_ms) : 1.0;

    for (long s = 0; s < steps; ++s) {
        vm->time_ms += dt;
        vm->tick_count++;
        double t = vm->time_ms;
        memset(vm->i_syn, 0,
               (size_t)vm->n_neurons * sizeof(double));
        for (int e = 0; e < vm->n_synapses; ++e) {
            if (!vm->syn_active[e]) continue;
            int post = vm->syn_post[e];
            if (vm->syn_is_basic[e] == 0) {
                /* Quieta: como en sim.c, contando las trazas de triplet/BCM.
                 * Antes de leer el voltaje: es lo que mas se repite. */
                const ChemicalSynapse *q = &vm->synapses[e];
                if (q->g == 0.0 && q->g_rise == 0.0 && !q->pending_scheduled &&
                    ((vm->plasticity_mode != 1 && vm->plasticity_mode != 2) ||
                     chemical_traces_zero(q))) {
                    continue; /* quieta: sin coste (como sim.c) */
                }
            }
            double vpost = vm_neuron_v(vm, post);
            if (vm->syn_is_basic[e] == 2) {
                /* Gap junction: instantanea y bidireccional. */
                int pre = vm->syn_pre[e];
                double vpre = vm_neuron_v(vm, pre);
                double g = vm->basics[e].conductance;
                vm->i_syn[post] += g * (vpre - vpost);
                vm->i_syn[pre] += g * (vpost - vpre);
                continue;
            }
            if (vm->syn_is_basic[e] == 1) {
                double g = 0.0;
                synapse_deliver(&vm->basics[e], t, &g);
                if (g != 0.0) {
                    vm->i_syn[post] += synapse_current_pa(
                        g, vm->basics[e].reversal, vpost);
                }
                continue;
            }
            ChemicalSynapse *syn = &vm->synapses[e];
            syn->g = syn_flush(syn->g * vm->syn_decay_g[e]);
            syn->g_rise = syn_flush(syn->g_rise * vm->syn_decay_rise[e]);
            chemical_deliver(syn, t);
            vm->i_syn[post] += chemical_current_pa_peak(
                syn, vpost, vm->syn_peak[e]);
            if (vm->plasticity_mode == 1 || vm->plasticity_mode == 2) {
                chemical_trace_decay(syn, dt);
            }
        }
        for (int i = 0; i < vm->n_neurons; ++i) {
            int spiked = 0;
            if (vm->neuron_kind[i] == 0 && vm->homeo_target_hz > 0.0) {
                vm->rate_est[i] *= homeo_decay;
                vm->thresh_off[i] += vm->homeo_eta *
                    (vm->rate_est[i] - vm->homeo_target_hz) * dt / 1000.0;
                if (vm->thresh_off[i] > 10.0) vm->thresh_off[i] = 10.0;
                if (vm->thresh_off[i] < -10.0) vm->thresh_off[i] = -10.0;
                vm->neurons[i].v_thresh =
                    vm->base_thresh[i] + vm->thresh_off[i];
            }
            if (vm->plasticity_mode == 2) {
                vm->post_act[i] *= bcm_decay;
                vm->theta_arr[i] += (dt / 1000.0) *
                    (vm->post_act[i] * vm->post_act[i] - vm->theta_arr[i]);
            }
            spiked = vm_step_neuron(vm, i, vm->i_syn[i], t);
            if (spiked) {
                vm->spiked[i] = 1;
                vm->spike_counts[i]++;
                if (vm->neuron_kind[i] == 0 &&
                    vm->homeo_target_hz > 0.0) {
                    vm->rate_est[i] += 1000.0 / vm->homeo_tau_ms;
                }
            }
        }
        if (record_idx >= 0) {
            /* Monitor record: voltaje tras integrar y chequear spike
             * (con reset aplicado), una fila por paso. */
            printf("%.6f,%.6f\n", t, vm_neuron_v(vm, record_idx));
        }
        if (vm->plasticity_mode == 1) {
            /* Triplet: primero salientes (pre), luego entrantes (post). */
            for (int e = 0; e < vm->n_synapses; ++e) {
                if (!vm->syn_active[e] || vm->syn_is_basic[e] != 0) continue;
                int pre = vm->syn_pre[e];
                if (vm->spiked[pre]) {
                    double w = vm->synapses[e].w;
                    chemical_triplet_pre(&vm->synapses[e]);
                    vm_apply_rigidity(vm, e, w);
                    chemical_schedule(&vm->synapses[e], t);
                }
            }
            for (int e = 0; e < vm->n_synapses; ++e) {
                if (!vm->syn_active[e] || vm->syn_is_basic[e] != 0) continue;
                int post = vm->syn_post[e];
                if (vm->spiked[post]) {
                    double w = vm->synapses[e].w;
                    chemical_triplet_post(&vm->synapses[e]);
                    vm_apply_rigidity(vm, e, w);
                }
            }
        } else if (vm->plasticity_mode == 2) {
            /* BCM: post primero (con la traza pre vigente), despues pre. */
            for (int p = 0; p < vm->n_neurons; ++p) {
                if (!vm->spiked[p]) continue;
                for (int e = 0; e < vm->n_synapses; ++e) {
                    if (!vm->syn_active[e] || vm->syn_is_basic[e] != 0) continue;
                    if (vm->syn_post[e] != p) continue;
                    double w = vm->synapses[e].w;
                    chemical_bcm_post(&vm->synapses[e],
                                      vm->synapses[e].r_pre,
                                      vm->post_act[p], vm->theta_arr[p]);
                    vm_apply_rigidity(vm, e, w);
                }
                vm->post_act[p] += 1.0;
            }
            for (int e = 0; e < vm->n_synapses; ++e) {
                if (!vm->syn_active[e] || vm->syn_is_basic[e] != 0) continue;
                int pre = vm->syn_pre[e];
                if (vm->spiked[pre]) {
                    vm->synapses[e].r_pre = 1.0;
                    chemical_schedule(&vm->synapses[e], t);
                }
            }
        } else {
            for (int e = 0; e < vm->n_synapses; ++e) {
                int pre = vm->syn_pre[e];
                int post = vm->syn_post[e];
                if (vm->syn_is_basic[e] == 2) {
                    continue; /* electrical: sin schedule ni STDP */
                }
                if (vm->syn_is_basic[e] == 1) {
                    if (vm->spiked[pre]) {
                        synapse_schedule(&vm->basics[e], t);
                    }
                    continue;
                }
                if (!vm->syn_active[e]) continue;
                if (by_reward) {
                    /* Mismos pares que el pairwise, pero van a la traza:
                     * el peso espera a la recompensa. */
                    vm->syn_elig[e] = syn_flush(vm->syn_elig[e] * elig_decay);
                    vm->syn_elig_tick[e] = vm->tick_count;   /* al dia */
                    if (vm->spiked[post]) {
                        vm->syn_elig[e] += chemical_stdp_delta(
                            &vm->synapses[e], vm->last_pre[pre], t);
                    }
                    if (vm->spiked[pre]) {
                        vm->syn_elig[e] += chemical_stdp_delta(
                            &vm->synapses[e], t, vm->last_post[post]);
                        chemical_schedule(&vm->synapses[e], t);
                    }
                    continue;
                }
                double w = vm->synapses[e].w;
                if (vm->spiked[post] && vm->last_pre[pre] >= 0.0) {
                    chemical_stdp_scaled(&vm->synapses[e], vm->last_pre[pre], t,
                                         vm->dopamine);
                }
                if (vm->spiked[pre]) {
                    if (vm->last_post[post] >= 0.0) {
                        chemical_stdp_scaled(&vm->synapses[e], t, vm->last_post[post],
                                             vm->dopamine);
                    }
                    chemical_schedule(&vm->synapses[e], t);
                }
                vm_apply_rigidity(vm, e, w);
            }
        }
        if (vm->plasticity_mode == 1 || vm->plasticity_mode == 2) {
            /* En triplet/BCM las basic mezcladas tambien se programan. */
            for (int e = 0; e < vm->n_synapses; ++e) {
                if (vm->syn_is_basic[e] == 1 && vm->spiked[vm->syn_pre[e]]) {
                    synapse_schedule(&vm->basics[e], t);
                }
            }
        }
        for (int i = 0; i < vm->n_neurons; ++i) {
            if (vm->spiked[i]) {
                vm->activity[i] = vm_activity(vm, i) + 1.0;
                if (vm->last_pre[i] >= 0.0) {
                    vm->last_isi[i] = t - vm->last_pre[i];
                }
                vm->last_pre[i] = t;
                vm->last_post[i] = t;
                vm->spiked[i] = 0;
            }
        }
        if (vm->prune_period_steps > 0 &&
            (vm->tick_count % vm->prune_period_steps) == 0) {
            for (int e = 0; e < vm->n_synapses; ++e) {
                if (vm->syn_active[e] && vm->syn_is_basic[e] == 0 &&
                    vm->synapses[e].w <= vm->prune_w_threshold) {
                    vm_disconnect(vm, e);
                }
            }
        }
    }
    return 0;
}

/* --- Colecciones -------------------------------------------------------
 * Listas y diccionarios. Un valor los referencia por indice, como a los
 * textos, y copiar el valor no copia la coleccion. Los diccionarios guardan
 * las claves en orden de insercion y, si pasan de unas pocas, un indice
 * hash con las posiciones (pos + 1; 0 = hueco libre). */

/* Crea una coleccion vacia con sitio para `reserve` elementos. */
static VmCollection *vm_new_collection(Vm *vm, int is_dict, size_t reserve,
                                       double *out)
{
    VmCollection *coll;
    size_t index;
    if (vm->free_coll >= 0) {
        index = (size_t)vm->free_coll;
        coll = vm->colls[index];
        vm->free_coll = coll->next_free;
    } else {
        if (vm->n_colls == vm->cap_colls) {
            size_t cap = (vm->cap_colls == 0) ? 16 : vm->cap_colls * 2;
            VmCollection **grown = (VmCollection **)realloc(
                vm->colls, cap * sizeof(*grown));
            if (grown == NULL) {
                vm_fail(vm, "sin memoria para listas");
                return NULL;
            }
            vm->colls = grown;
            vm->cap_colls = cap;
        }
        coll = (VmCollection *)malloc(sizeof(VmCollection));
        if (coll == NULL) {
            vm_fail(vm, "sin memoria para listas");
            return NULL;
        }
        index = vm->n_colls;
        vm->colls[vm->n_colls++] = coll;
    }
    memset(coll, 0, sizeof(*coll));
    coll->live = 1;
    coll->is_dict = is_dict;
    vm->heap_bytes += sizeof(VmCollection);
    *out = vm_tagged(VM_COLL_TAG, index);
    /* Si falla queda sin referencias: la libera el recolector. */
    if (vm_collection_reserve(vm, coll, reserve) != 0) return NULL;
    return coll;
}

static int vm_key_valid(Vm *vm, double key)
{
    if (vm_is_null(key)) return vm_fail(vm, "nulo no puede ser una clave");
    if (vm_is_collection(key) || (!vm_is_text(key) && isnan(key))) {
        return vm_fail(vm, "una clave debe ser un numero o un texto");
    }
    return 0;
}

static int vm_key_equal(const Vm *vm, double a, double b)
{
    if (vm_is_null(a) || vm_is_null(b)) return vm_is_null(a) && vm_is_null(b);
    if (vm_is_text(a) != vm_is_text(b)) return 0;
    if (!vm_is_text(a)) return a == b;
    const VmText *ta = vm_text_of(vm, a);
    const VmText *tb = vm_text_of(vm, b);
    return ta != NULL && tb != NULL && ta->len == tb->len &&
           memcmp(ta->data, tb->data, ta->len) == 0;
}

static size_t vm_key_hash(const Vm *vm, double key)
{
    const VmText *text = vm_text_of(vm, key);
    unsigned long long h = 1469598103934665603ULL;
    if (text != NULL) {
        for (size_t i = 0; i < text->len; ++i) {
            h = (h ^ (unsigned char)text->data[i]) * 1099511628211ULL;
        }
    } else {
        if (key == 0.0) key = 0.0; /* -0 y 0 son la misma clave */
        memcpy(&h, &key, sizeof(h));
        h *= 0x9E3779B97F4A7C15ULL;
    }
    return (size_t)(h ^ (h >> 32));
}

/* Posicion de la clave, o -1. */
static long vm_dict_find(const Vm *vm, const VmCollection *coll, double key)
{
    if (coll->slots == NULL) {
        for (size_t i = 0; i < coll->len; ++i) {
            if (vm_key_equal(vm, coll->keys[i], key)) return (long)i;
        }
        return -1;
    }
    size_t mask = coll->n_slots - 1;
    for (size_t h = vm_key_hash(vm, key) & mask; coll->slots[h] != 0;
         h = (h + 1) & mask) {
        size_t pos = coll->slots[h] - 1;
        if (vm_key_equal(vm, coll->keys[pos], key)) return (long)pos;
    }
    return -1;
}

static void vm_dict_index(const Vm *vm, VmCollection *coll, size_t pos)
{
    size_t mask = coll->n_slots - 1;
    size_t h = vm_key_hash(vm, coll->keys[pos]) & mask;
    while (coll->slots[h] != 0) h = (h + 1) & mask;
    coll->slots[h] = (unsigned)(pos + 1);
}

/* Quita la clave de la posicion `pos` del indice hash, sin volver a calcular
 * ningun hash (antes se rehacia entero: quitar de un diccionario grande era
 * lento). Borrado con desplazamiento hacia atras, el propio del sondeo lineal:
 * las entradas siguientes del mismo grupo se adelantan si su hueco natural lo
 * permite. Despues, las posiciones mayores que `pos` bajan uno, como las
 * claves que memmove adelanta en vm_remove. */
static void vm_dict_unindex(const Vm *vm, VmCollection *coll, size_t pos)
{
    size_t mask = coll->n_slots - 1;
    size_t h = vm_key_hash(vm, coll->keys[pos]) & mask;
    while (coll->slots[h] != (unsigned)(pos + 1)) h = (h + 1) & mask;
    size_t hole = h;
    for (size_t j = (hole + 1) & mask; coll->slots[j] != 0; j = (j + 1) & mask) {
        size_t home = vm_key_hash(vm, coll->keys[coll->slots[j] - 1]) & mask;
        /* j puede ocupar el hueco si su sitio natural no esta entre el hueco
         * (exclusive) y j (inclusive), contando la vuelta. */
        int between = (hole <= j) ? (home > hole && home <= j)
                                  : (home > hole || home <= j);
        if (!between) {
            coll->slots[hole] = coll->slots[j];
            hole = j;
        }
    }
    coll->slots[hole] = 0;
    for (size_t k = 0; k < coll->n_slots; ++k) {
        if (coll->slots[k] > pos + 1) coll->slots[k]--;
    }
}

/* Rehace el indice hash, con al menos el doble de huecos que de claves. */
static int vm_dict_reindex(Vm *vm, VmCollection *coll)
{
    size_t n = (coll->n_slots == 0) ? 32 : coll->n_slots;
    while (n < coll->len * 2) n *= 2;
    if (n != coll->n_slots) {
        unsigned *grown = (unsigned *)realloc(coll->slots,
                                              n * sizeof(unsigned));
        if (grown == NULL) return vm_fail(vm, "sin memoria para listas");
        vm->heap_bytes += (n - coll->n_slots) * sizeof(unsigned);
        coll->slots = grown;
        coll->n_slots = n;
    }
    memset(coll->slots, 0, n * sizeof(unsigned));
    for (size_t i = 0; i < coll->len; ++i) vm_dict_index(vm, coll, i);
    return 0;
}

static int vm_list_append(Vm *vm, VmCollection *coll, double value)
{
    if (vm_collection_reserve(vm, coll, coll->len + 1) != 0) return -1;
    coll->vals[coll->len++] = value;
    return 0;
}

static int vm_dict_set(Vm *vm, VmCollection *coll, double key, double value)
{
    if (vm_key_valid(vm, key) != 0) return -1;
    long pos = vm_dict_find(vm, coll, key);
    if (pos >= 0) {
        coll->vals[pos] = value;
        return 0;
    }
    if (vm_collection_reserve(vm, coll, coll->len + 1) != 0) return -1;
    coll->keys[coll->len] = key;
    coll->vals[coll->len++] = value;
    if (coll->slots != NULL && coll->len * 2 <= coll->n_slots) {
        vm_dict_index(vm, coll, coll->len - 1);
        return 0;
    }
    return (coll->len > 8) ? vm_dict_reindex(vm, coll) : 0;
}

/* Convierte un valor en posicion 0..len-1 (los negativos cuentan desde el
 * final). Con `at_end` admite tambien len. */
static int vm_position(Vm *vm, double index, size_t len, int at_end,
                       size_t *out)
{
    if (vm_is_text(index) || vm_is_collection(index) ||
        index != floor(index)) { /* tambien rechaza NaN */
        return vm_fail(vm, "el indice debe ser un numero entero");
    }
    if (index < 0.0) index += (double)len;
    if (index < 0.0 || index >= (double)len + (at_end ? 1.0 : 0.0)) {
        return vm_fail(vm, "indice fuera de rango");
    }
    *out = (size_t)index;
    return 0;
}

/* Bytes del caracter UTF-8 que empieza en p (sin pasar del final). */
static size_t vm_char_len(const char *p)
{
    size_t n = (*p != '\0') ? 1 : 0;
    while (n > 0 && ((unsigned char)p[n] & 0xC0) == 0x80) n++;
    return n;
}

static size_t vm_text_chars(const VmText *text)
{
    size_t chars = 0;
    const char *p = text->data;
    for (; *p != '\0'; p += vm_char_len(p)) chars++;
    return chars;
}

/* Igualdad de dos valores cualesquiera: las colecciones, por contenido (en
 * los diccionarios da igual el orden). -1 con el error puesto si estan
 * demasiado anidadas, por ejemplo una lista que se contiene a si misma. */
static int vm_equal(Vm *vm, double a, double b, int depth, long *budget)
{
    if (!vm_is_collection(a) || !vm_is_collection(b)) {
        return !vm_is_collection(a) && !vm_is_collection(b) &&
               vm_key_equal(vm, a, b);
    }
    const VmCollection *ca = vm_collection_of(vm, a);
    const VmCollection *cb = vm_collection_of(vm, b);
    if (ca == NULL || cb == NULL) return vm_fail(vm, "lista no valida");
    if (ca == cb) return 1;
    if (ca->is_dict != cb->is_dict || ca->len != cb->len) return 0;
    if (depth >= VM_MAX_NESTING) {
        return vm_fail(vm, "listas demasiado anidadas para compararlas");
    }
    for (size_t i = 0; i < ca->len; ++i) {
        if (--*budget < 0) {
            return vm_fail(vm, "listas demasiado grandes para compararlas");
        }
        long j = ca->is_dict ? vm_dict_find(vm, cb, ca->keys[i]) : (long)i;
        if (j < 0) return 0;
        int same = vm_equal(vm, ca->vals[i], cb->vals[j], depth + 1, budget);
        if (same != 1) return same;
    }
    return 1;
}

#define VM_EQUAL_BUDGET 50000000L

/* --- Representacion como texto --- */

typedef struct {
    char *data;
    size_t len;
    size_t cap;
    int failed;      /* sin memoria o mas largo que un texto */
} VmBuffer;

static void vm_buffer_add(VmBuffer *b, const char *data, size_t len)
{
    if (b->failed) return;
    if (b->len + len > VM_MAX_TEXT_LEN) {
        b->failed = 1;
        return;
    }
    if (b->len + len + 1 > b->cap) {
        size_t cap = (b->len + len + 1) * 2;
        char *grown = (char *)realloc(b->data, cap);
        if (grown == NULL) {
            b->failed = 1;
            return;
        }
        b->data = grown;
        b->cap = cap;
    }
    memcpy(b->data + b->len, data, len);
    b->len += len;
    b->data[b->len] = '\0';
}

/* Los enteros salen completos; el resto, con 6 cifras como PRINT. */
static void vm_format_number(double value, char buf[64])
{
    if (fabs(value) < 1e15 && value == floor(value)) {
        snprintf(buf, 64, "%.0f", value + 0.0);
    } else {
        snprintf(buf, 64, "%g", value);
    }
}

static void vm_buffer_quoted(VmBuffer *b, const char *text)
{
    vm_buffer_add(b, "\"", 1);
    for (const char *p = text; *p != '\0' && !b->failed; ++p) {
        switch (*p) {
        case '\n': vm_buffer_add(b, "\\n", 2); break;
        case '\t': vm_buffer_add(b, "\\t", 2); break;
        case '"': vm_buffer_add(b, "\\\"", 2); break;
        case '\\': vm_buffer_add(b, "\\\\", 2); break;
        default: vm_buffer_add(b, p, 1); break;
        }
    }
    vm_buffer_add(b, "\"", 1);
}

/* Escribe un valor como en el codigo fuente: [1, "a"], {"k": 2}. */
static void vm_buffer_value(const Vm *vm, VmBuffer *b, double value, int depth)
{
    const VmText *text = vm_text_of(vm, value);
    const VmCollection *coll = vm_collection_of(vm, value);
    if (text != NULL) {
        vm_buffer_quoted(b, text->data);
    } else if (vm_is_null(value)) {
        vm_buffer_add(b, "nulo", 4);
    } else if (coll == NULL) {
        char num[64];
        vm_format_number(value, num);
        vm_buffer_add(b, num, strlen(num));
    } else if (depth >= VM_MAX_NESTING) {
        vm_buffer_add(b, "...", 3);
    } else {
        vm_buffer_add(b, coll->is_dict ? "{" : "[", 1);
        for (size_t i = 0; i < coll->len && !b->failed; ++i) {
            if (i > 0) vm_buffer_add(b, ", ", 2);
            if (coll->is_dict) {
                vm_buffer_value(vm, b, coll->keys[i], depth + 1);
                vm_buffer_add(b, ": ", 2);
            }
            vm_buffer_value(vm, b, coll->vals[i], depth + 1);
        }
        vm_buffer_add(b, coll->is_dict ? "}" : "]", 1);
    }
}

/* Texto (de malloc) de una coleccion, o NULL con el error puesto. */
static char *vm_collection_text(Vm *vm, double value, size_t *len)
{
    VmBuffer b = {NULL, 0, 0, 0};
    vm_buffer_value(vm, &b, value, 0);
    if (b.failed) {
        free(b.data);
        vm_fail(vm, "lista demasiado larga para escribirla (maximo 1 MiB)");
        return NULL;
    }
    *len = b.len;
    return b.data;
}

/* ADD con algun texto: une los dos del tope. */
static int vm_concat(Vm *vm)
{
    if (vm_is_null(vm->stack[vm->sp - 1]) || vm_is_null(vm->stack[vm->sp - 2])) {
        return vm_fail(vm, "no se puede sumar nulo");
    }
    if (!vm_is_text(vm->stack[vm->sp - 1]) ||
        !vm_is_text(vm->stack[vm->sp - 2])) {
        return vm_fail(vm, "no se puede sumar un texto y un numero "
                           "(convierte con texto(n) o numero(t))");
    }
    const char *a;
    const char *b;
    size_t la;
    size_t lb;
    if (vm_pop_text(vm, &b, &lb) != 0 || vm_pop_text(vm, &a, &la) != 0) {
        return -1;
    }
    char *joined = (char *)malloc(la + lb + 1);
    if (joined != NULL) {
        memcpy(joined, a, la);
        memcpy(joined + la, b, lb + 1);
    }
    return vm_push_text_owned(vm, joined, la + lb);
}

/* Comparacion. Entre textos es byte a byte y entre colecciones, por
 * contenido. Dos valores de distinto tipo nunca son iguales, y ordenarlos es
 * un error, igual que ordenar colecciones. */
static int vm_compare(Vm *vm, int op, double *out)
{
    double vb;
    double va;
    if (vm_pop_value(vm, &vb) != 0 || vm_pop_value(vm, &va) != 0) return -1;
    double x = va;
    double y = vb;
    if (vm_is_null(va) || vm_is_null(vb)) {
        if (op != VM_EQ && op != VM_NE) {
            return vm_fail(vm, "no se puede ordenar nulo con < o >");
        }
        int same = vm_is_null(va) && vm_is_null(vb);
        *out = (same == (op == VM_EQ)) ? 1.0 : 0.0;
        return 0;
    }
    if (vm_is_collection(va) || vm_is_collection(vb)) {
        if (op != VM_EQ && op != VM_NE) {
            return vm_fail(vm, "no se puede ordenar una lista o un "
                               "diccionario con < o >");
        }
        long budget = VM_EQUAL_BUDGET;
        int same = vm_equal(vm, va, vb, 0, &budget);
        if (same < 0) return -1;
        *out = (same == (op == VM_EQ)) ? 1.0 : 0.0;
        return 0;
    }
    if (vm_is_text(va) && vm_is_text(vb)) {
        const VmText *ta = vm_text_of(vm, va);
        const VmText *tb = vm_text_of(vm, vb);
        if (ta == NULL || tb == NULL) return vm_fail(vm, "texto no valido");
        x = (double)strcmp(ta->data, tb->data);
        y = 0.0;
    } else if (vm_is_text(va) || vm_is_text(vb)) {
        if (op != VM_EQ && op != VM_NE) {
            return vm_fail(vm, "no se puede ordenar un texto y un numero");
        }
        *out = (op == VM_NE) ? 1.0 : 0.0;
        return 0;
    }
    switch (op) {
    case VM_EQ: *out = (x == y) ? 1.0 : 0.0; break;
    case VM_NE: *out = (x != y) ? 1.0 : 0.0; break;
    case VM_LT: *out = (x < y) ? 1.0 : 0.0; break;
    case VM_LE: *out = (x <= y) ? 1.0 : 0.0; break;
    case VM_GT: *out = (x > y) ? 1.0 : 0.0; break;
    default: *out = (x >= y) ? 1.0 : 0.0; break;
    }
    return 0;
}

/* Numero decimal completo, con espacios alrededor. Ni hexadecimal, ni
 * "inf"/"nan", que strtod aceptaria. */
static int vm_parse_number(const char *text, double *out)
{
    while (isspace((unsigned char)*text)) text++;
    size_t len = strlen(text);
    while (len > 0 && isspace((unsigned char)text[len - 1])) len--;
    if (len == 0 || strspn(text, "0123456789+-.eE") < len) return -1;
    char *end = NULL;
    double value = strtod(text, &end);
    if (end != text + len || !isfinite(value)) return -1;
    *out = value;
    return 0;
}

/* --- Operaciones sobre colecciones ------------------------------------- */

/* pop indice/clave, pop coleccion o texto; push(elemento). */
static int vm_index(Vm *vm)
{
    double index;
    double container;
    if (vm_pop_value(vm, &index) != 0 || vm_pop_value(vm, &container) != 0) {
        return -1;
    }
    size_t pos;
    const VmText *text = vm_text_of(vm, container);
    if (text != NULL) {
        if (vm_position(vm, index, vm_text_chars(text), 0, &pos) != 0) {
            return -1;
        }
        const char *p = text->data;
        while (pos-- > 0) p += vm_char_len(p);
        return vm_push_text(vm, p, vm_char_len(p));
    }
    const VmCollection *coll = vm_collection_of(vm, container);
    if (coll == NULL) {
        return vm_fail(vm, "solo se puede indexar una lista, un diccionario "
                           "o un texto");
    }
    if (coll->is_dict) {
        if (vm_key_valid(vm, index) != 0) return -1;
        long found = vm_dict_find(vm, coll, index);
        if (found < 0) {
            return vm_fail(vm, "clave no encontrada en el diccionario "
                               "(compruebala con contiene o usa obtener)");
        }
        pos = (size_t)found;
    } else if (vm_position(vm, index, coll->len, 0, &pos) != 0) {
        return -1;
    }
    return vm_push_value(vm, coll->vals[pos]);
}

/* pop valor, pop indice/clave, pop coleccion; push(1). */
static int vm_set_index(Vm *vm)
{
    double value;
    double index;
    double container;
    if (vm_pop_value(vm, &value) != 0 || vm_pop_value(vm, &index) != 0 ||
        vm_pop_value(vm, &container) != 0) {
        return -1;
    }
    VmCollection *coll = vm_collection_of(vm, container);
    if (coll == NULL) {
        return vm_fail(vm, vm_is_text(container)
            ? "un texto no se puede modificar: crea otro"
            : "solo se puede asignar a un elemento de una lista o de un "
              "diccionario");
    }
    if (coll->is_dict) {
        if (vm_dict_set(vm, coll, index, value) != 0) return -1;
    } else {
        size_t pos;
        if (vm_position(vm, index, coll->len, 1, &pos) != 0) return -1;
        if (pos == coll->len) {
            if (vm_list_append(vm, coll, value) != 0) return -1;
        } else {
            coll->vals[pos] = value;
        }
    }
    return vm_push(vm, 1.0);
}

/* Cierto si los `n` valores del tope incluyen una coleccion. */
static int vm_top_has_collection(const Vm *vm, int n)
{
    for (int i = 1; i <= n && i <= vm->sp; ++i) {
        if (vm_is_collection(vm->stack[vm->sp - i])) return 1;
    }
    return 0;
}

/* ADD con alguna coleccion: une dos listas en una nueva. */
static int vm_concat_lists(Vm *vm)
{
    double vb;
    double va;
    if (vm_pop_value(vm, &vb) != 0 || vm_pop_value(vm, &va) != 0) return -1;
    const VmCollection *a = vm_collection_of(vm, va);
    const VmCollection *b = vm_collection_of(vm, vb);
    if (a == NULL || b == NULL || a->is_dict || b->is_dict) {
        return vm_fail(vm, "solo se pueden sumar dos listas (para anadir un "
                           "elemento usa agregar)");
    }
    double value;
    VmCollection *out = vm_new_collection(vm, 0, a->len + b->len, &value);
    if (out == NULL) return -1;
    if (a->len > 0) memcpy(out->vals, a->vals, a->len * sizeof(double));
    if (b->len > 0) {
        memcpy(out->vals + a->len, b->vals, b->len * sizeof(double));
    }
    out->len = a->len + b->len;
    return vm_push_value(vm, value);
}

/* Inicio o fin de un trozo: negativos desde el final y recortado. */
static int vm_slice_bound(Vm *vm, double v, size_t len, size_t *out)
{
    if (vm_is_text(v) || vm_is_collection(v) || v != floor(v)) {
        return vm_fail(vm, "los limites de trozo deben ser numeros enteros");
    }
    if (v < 0.0) v += (double)len;
    if (v < 0.0) v = 0.0;
    *out = (v > (double)len) ? len : (size_t)v;
    return 0;
}

static int vm_slice(Vm *vm, const double *args, long argc)
{
    const VmText *text = vm_text_of(vm, args[0]);
    const VmCollection *coll = vm_collection_of(vm, args[0]);
    if (text == NULL && (coll == NULL || coll->is_dict)) {
        return vm_fail(vm, "trozo necesita una lista o un texto");
    }
    size_t len = (text != NULL) ? vm_text_chars(text) : coll->len;
    size_t from;
    size_t to = len;
    if (vm_slice_bound(vm, args[1], len, &from) != 0 ||
        (argc == 3 && vm_slice_bound(vm, args[2], len, &to) != 0)) {
        return -1;
    }
    if (to < from) to = from;
    if (text != NULL) {
        const char *start = text->data;
        for (size_t i = 0; i < from; ++i) start += vm_char_len(start);
        const char *end = start;
        for (size_t i = from; i < to; ++i) end += vm_char_len(end);
        return vm_push_text(vm, start, (size_t)(end - start));
    }
    double value;
    VmCollection *out = vm_new_collection(vm, 0, to - from, &value);
    if (out == NULL) return -1;
    if (to > from) {
        memcpy(out->vals, coll->vals + from, (to - from) * sizeof(double));
    }
    out->len = to - from;
    return vm_push_value(vm, value);
}

static int vm_copy_collection(Vm *vm, const VmCollection *coll)
{
    double value;
    VmCollection *out = vm_new_collection(vm, coll->is_dict, coll->len,
                                          &value);
    if (out == NULL) return -1;
    for (size_t i = 0; i < coll->len; ++i) {
        if ((coll->is_dict
                 ? vm_dict_set(vm, out, coll->keys[i], coll->vals[i])
                 : vm_list_append(vm, out, coll->vals[i])) != 0) {
            return -1;
        }
    }
    return vm_push_value(vm, value);
}

/* quitar(lista, i) o quitar(dic, clave): saca el elemento y lo devuelve. */
static int vm_remove(Vm *vm, VmCollection *coll, double index)
{
    size_t pos;
    if (coll->is_dict) {
        if (vm_key_valid(vm, index) != 0) return -1;
        long found = vm_dict_find(vm, coll, index);
        if (found < 0) {
            return vm_fail(vm, "clave no encontrada en el diccionario");
        }
        pos = (size_t)found;
    } else if (vm_position(vm, index, coll->len, 0, &pos) != 0) {
        return -1;
    }
    double value = coll->vals[pos];
    if (coll->slots != NULL) vm_dict_unindex(vm, coll, pos);
    size_t after = (coll->len - pos - 1) * sizeof(double);
    memmove(coll->vals + pos, coll->vals + pos + 1, after);
    if (coll->is_dict) memmove(coll->keys + pos, coll->keys + pos + 1, after);
    coll->len--;
    return vm_push_value(vm, value);
}

typedef struct {
    double value;
    const char *text;
} VmSortItem;

static int vm_sort_cmp(const void *pa, const void *pb)
{
    const VmSortItem *a = (const VmSortItem *)pa;
    const VmSortItem *b = (const VmSortItem *)pb;
    if (a->text != NULL) return strcmp(a->text, b->text);
    if (isnan(a->value) || isnan(b->value)) { /* los NaN, al final */
        return (isnan(a->value) != 0) - (isnan(b->value) != 0);
    }
    return (a->value > b->value) - (a->value < b->value);
}

static int vm_sorted(Vm *vm, const VmCollection *coll)
{
    VmSortItem *items = (VmSortItem *)malloc(
        (coll->len + 1) * sizeof(VmSortItem));
    if (items == NULL) return vm_fail(vm, "sin memoria para ordenar");
    for (size_t i = 0; i < coll->len; ++i) {
        const VmText *text = vm_text_of(vm, coll->vals[i]);
        items[i].value = coll->vals[i];
        items[i].text = (text != NULL) ? text->data : NULL;
        if (vm_is_collection(coll->vals[i]) ||
            (items[i].text == NULL) != (items[0].text == NULL)) {
            free(items);
            return vm_fail(vm, "ordenar necesita una lista solo de numeros "
                               "o solo de textos");
        }
    }
    qsort(items, coll->len, sizeof(VmSortItem), vm_sort_cmp);
    double value;
    VmCollection *out = vm_new_collection(vm, 0, coll->len, &value);
    if (out == NULL) {
        free(items);
        return -1;
    }
    for (size_t i = 0; i < coll->len; ++i) out->vals[i] = items[i].value;
    out->len = coll->len;
    free(items);
    return vm_push_value(vm, value);
}

static int vm_join(Vm *vm, const VmCollection *coll, const VmText *sep)
{
    VmBuffer b = {NULL, 0, 0, 0};
    vm_buffer_add(&b, "", 0);
    for (size_t i = 0; i < coll->len; ++i) {
        const VmText *text = vm_text_of(vm, coll->vals[i]);
        if (text == NULL) {
            free(b.data);
            return vm_fail(vm, "unir necesita una lista de textos "
                               "(convierte los numeros con texto)");
        }
        if (i > 0) vm_buffer_add(&b, sep->data, sep->len);
        vm_buffer_add(&b, text->data, text->len);
    }
    if (b.failed) {
        free(b.data);
        return vm_fail(vm, "texto demasiado largo (maximo 1 MiB)");
    }
    return vm_push_text_owned(vm, b.data, b.len);
}

static int vm_append_piece(Vm *vm, VmCollection *out, const char *s, size_t n)
{
    double piece;
    return vm_new_text(vm, s, n, &piece) != 0 ||
                   vm_list_append(vm, out, piece) != 0
               ? -1 : 0;
}

/* Parte un texto: por `sep`, por espacios si es NULL, o en caracteres.
 * Crear cada trozo puede mover `vm->texts`: `text` y `sep` apuntan ahí, así
 * que se copian antes sus datos (los `data` no se mueven, los VmText sí). */
static int vm_split(Vm *vm, const VmText *text, const VmText *sep, int chars)
{
    const char *p = text->data;
    const char *sep_data = (sep != NULL) ? sep->data : NULL;
    size_t sep_len = (sep != NULL) ? sep->len : 0;
    double value;
    VmCollection *out = vm_new_collection(vm, 0, 0, &value);
    if (out == NULL) return -1;
    if (chars) {
        for (size_t n; (n = vm_char_len(p)) > 0; p += n) {
            if (vm_append_piece(vm, out, p, n) != 0) return -1;
        }
    } else if (sep_data == NULL) {
        static const char blanks[] = " \t\n\r\f\v";
        while (*(p += strspn(p, blanks)) != '\0') {
            size_t n = strcspn(p, blanks);
            if (vm_append_piece(vm, out, p, n) != 0) return -1;
            p += n;
        }
    } else {
        const char *end;
        while ((end = strstr(p, sep_data)) != NULL) {
            if (vm_append_piece(vm, out, p, (size_t)(end - p)) != 0) return -1;
            p = end + sep_len;
        }
        if (vm_append_piece(vm, out, p, strlen(p)) != 0) return -1;
    }
    return vm_push_value(vm, value);
}

/* Lista con las claves de un diccionario. */
static int vm_keys(Vm *vm, const VmCollection *coll)
{
    double value;
    VmCollection *out = vm_new_collection(vm, 0, coll->len, &value);
    if (out == NULL) return -1;
    if (coll->len > 0) {
        memcpy(out->vals, coll->keys, coll->len * sizeof(double));
    }
    out->len = coll->len;
    return vm_push_value(vm, value);
}

/* contiene(coleccion, x): elemento de una lista o clave de un diccionario. */
static int vm_contains(Vm *vm)
{
    double item;
    double container;
    if (vm_pop_value(vm, &item) != 0 || vm_pop_value(vm, &container) != 0) {
        return -1;
    }
    const VmCollection *coll = vm_collection_of(vm, container);
    if (coll == NULL) {
        return vm_fail(vm, "contiene necesita una lista, un diccionario o "
                           "dos textos");
    }
    if (coll->is_dict) {
        if (vm_key_valid(vm, item) != 0) return -1;
        return vm_push(vm, vm_dict_find(vm, coll, item) >= 0 ? 1.0 : 0.0);
    }
    long budget = VM_EQUAL_BUDGET;
    for (size_t i = 0; i < coll->len; ++i) {
        int same = vm_equal(vm, coll->vals[i], item, 0, &budget);
        if (same < 0) return -1;
        if (same) return vm_push(vm, 1.0);
    }
    return vm_push(vm, 0.0);
}

/* --- Red desde el programa y aprendizaje por recompensa ---------------- */

static int vm_neuron_index(Vm *vm, double value, int *out)
{
    if (!(value >= 0.0 && value < (double)vm->n_neurons) ||
        value != floor(value)) {
        return vm_fail(vm, "indice de neurona fuera de rango");
    }
    *out = (int)value;
    return 0;
}

/* Sinapsis quimica viva con ese numero (el que devuelve conectar). */
static int vm_synapse_index(Vm *vm, double value, int *out)
{
    if (!(value >= 0.0 && value < (double)vm->n_synapses) ||
        value != floor(value) || !vm->syn_active[(int)value]) {
        return vm_fail(vm, "no hay ninguna conexion con ese numero");
    }
    if (vm->syn_is_basic[(int)value] != 0) {
        return vm_fail(vm, "esa conexion no tiene peso (no es quimica)");
    }
    *out = (int)value;
    return 0;
}

/* Sinapsis viva de pre a post, o -1. */
static int vm_find_synapse(const Vm *vm, int pre, int post)
{
    for (int e = 0; e < vm->n_synapses; ++e) {
        if (vm->syn_active[e] && vm->syn_pre[e] == pre &&
            vm->syn_post[e] == post) {
            return e;
        }
    }
    return -1;
}

/* Crea una sinapsis quimica: excitadora si ns > 0 e inhibidora si ns < 0.
 * Devuelve su numero, o -1 con el error puesto. */
static int vm_connect(Vm *vm, int pre, int post, double ns, double delay)
{
    if (!isfinite(ns) || ns == 0.0) {
        return vm_fail(vm, "la conductancia de conectar no puede ser 0");
    }
    if (!(delay >= 0.0) || !isfinite(delay)) {
        return vm_fail(vm, "el retardo de conectar no puede ser negativo");
    }
    if (vm_find_synapse(vm, pre, post) >= 0) {
        return vm_fail(vm, "esas neuronas ya estan conectadas "
                           "(buscala con conexion)");
    }
    /* Reutiliza el hueco de una podada, mejor si unia a las mismas: en los
     * snapshots solo cabe una fila por pareja. */
    int e = -1;
    for (int i = 0; vm->n_dead > 0 && i < vm->n_synapses; ++i) {
        if (vm->syn_active[i] || vm->syn_is_basic[i] != 0) continue;
        int same = vm->syn_pre[i] == pre && vm->syn_post[i] == post;
        if (e < 0 || same) e = i;
        if (same) break;
    }
    if (e >= 0) {
        vm->n_dead--;
    } else {
        if (vm_reserve_synapses(vm, (size_t)vm->n_synapses + 1) != 0) {
            return -1;
        }
        e = vm->n_synapses++;
    }
    vm->topo_gen++;
    chemical_init(&vm->synapses[e], delay, fabs(ns), 0.5, 5.0,
                  ns > 0.0 ? 0.0 : VM_INHIBITORY_REVERSAL, post);
    vm->syn_is_basic[e] = 0;
    vm->syn_pre[e] = pre;
    vm->syn_post[e] = post;
    vm->syn_decay_g[e] = exp(-vm->dt_ms / 5.0);
    vm->syn_decay_rise[e] = exp(-vm->dt_ms / 0.5);
    vm->syn_peak[e] = chemical_normalization_peak(&vm->synapses[e]);
    vm->syn_active[e] = 1;
    vm->syn_elig[e] = 0.0;
    vm->syn_rigid[e] = 0.0;
    return e;
}

/* Con recompensa aprenden solo las sinapsis quimicas excitadoras: premiar
 * una inhibidora reforzaria lo que frena la respuesta premiada. */
static int vm_learns_by_reward(const Vm *vm, int e)
{
    return vm->syn_active[e] && vm->syn_is_basic[e] == 0 &&
           vm->synapses[e].reversal > -60.0;
}

/* R-STDP (§3.3): dw = r * traza. Gasta las trazas y devuelve cuanto han
 * cambiado los pesos en total. */
static double vm_reward(Vm *vm, double r)
{
    double total = 0.0;
    for (int e = 0; e < vm->n_synapses; ++e) {
        if (!vm_learns_by_reward(vm, e)) continue;
        ChemicalSynapse *syn = &vm->synapses[e];
        double before = syn->w;
        syn->w += r * (1.0 - vm->syn_rigid[e]) * vm_elig_now(vm, e);
        if (syn->w < syn->w_min) syn->w = syn->w_min;
        if (syn->w > syn->w_max) syn->w = syn->w_max;
        total += fabs(syn->w - before);
        vm->syn_elig[e] = 0.0;
    }
    return total;
}

/* --- Crecimiento de la red --------------------------------------------- */

/* Neurona nueva con el modelo y los parametros de `like` (o LIF con los de
 * defecto si es -1), en reposo y sin corriente propia. */
static int vm_create_neuron(Vm *vm, int like)
{
    if (vm_reserve_neurons(vm, (size_t)vm->n_neurons + 1) != 0) return -1;
    int i = vm->n_neurons;
    int kind = (like >= 0) ? vm->neuron_kind[like] : 0;
    LIF lif = {20.0, -70.0, -55.0, -75.0, 100.0, 0.0, 0.0, 0.0};
    if (like >= 0) {
        lif = vm->neurons[like];
        lif.v_thresh = vm->base_thresh[like]; /* sin ajuste homeostatico */
    }
    double v_thresh = lif.v_thresh;
    if (kind == 1) {
        const Izhikevich src = vm->izh_neurons[like];
        izh_init(&vm->izh_neurons[i], src.a, src.b, src.c, src.d);
        vm->izh_neurons[i].i_ext = 0.0;
    } else if (kind == 2) {
        const AdEx src = vm->adex_neurons[like];
        adex_init(&vm->adex_neurons[i], src.tau_m, src.v_rest, src.v_thresh,
                  src.v_reset, src.r_m, src.delta_t, src.tau_w, src.a, src.b);
        vm->adex_neurons[i].i_ext = 0.0;
    } else if (kind == 3) {
        hh_init(&vm->hh_neurons[i]);
        vm->hh_neurons[i].i_ext = 0.0;
    } else if (kind == 4) {
        const Multi2 src = vm->multi_neurons[like];
        multi2_init(&vm->multi_neurons[i], src.tau_m, src.v_rest_s,
                    src.v_thresh, src.v_reset, src.r_m, src.tau_d,
                    src.v_rest_d, src.r_d, src.g_c);
        vm->multi_neurons[i].i_soma = 0.0;
        vm->multi_neurons[i].i_dend = 0.0;
    }
    lif_init(&vm->neurons[i], lif.tau_m, lif.v_rest, lif.v_thresh,
             lif.v_reset, lif.r_m);
    vm->neurons[i].i_ext = 0.0;
    vm_reset_neuron_slot(vm, i, kind, 0.0, 0.0, v_thresh);
    vm->n_neurons++;
    return i;
}

typedef struct {
    int pre;
    int post;
    double score;
} VmSprout;

static int vm_sprout_cmp(const void *pa, const void *pb)
{
    const VmSprout *a = (const VmSprout *)pa;
    const VmSprout *b = (const VmSprout *)pb;
    if (a->score != b->score) return (a->score < b->score) ? 1 : -1;
    if (a->pre != b->pre) return (a->pre > b->pre) - (a->pre < b->pre);
    return (a->post > b->post) - (a->post < b->post);
}

/* Lista de indices de neurona en un array de malloc; NULL con el error. */
static int *vm_neuron_list(Vm *vm, double value, size_t *len)
{
    const VmCollection *coll = vm_collection_of(vm, value);
    if (coll == NULL || coll->is_dict) {
        vm_fail(vm, "brotar necesita dos listas de neuronas");
        return NULL;
    }
    int *out = (int *)malloc((coll->len + 1) * sizeof(int));
    if (out == NULL) {
        vm_fail(vm, "sin memoria al brotar");
        return NULL;
    }
    for (size_t i = 0; i < coll->len; ++i) {
        double v = coll->vals[i];
        if (vm_is_text(v) || vm_is_collection(v) ||
            vm_neuron_index(vm, v, &out[i]) != 0) {
            free(out);
            vm_fail(vm, "brotar: indice de neurona no valido en la lista");
            return NULL;
        }
    }
    *len = coll->len;
    return out;
}

/* Sinaptogenesis hebbiana: conecta hasta n parejas (desde -> hacia) aun no
 * conectadas, empezando por las que mas han disparado juntas hace poco
 * (producto de actividades, VM_ACTIVITY_TAU_MS). Si una de las dos ha estado
 * callada no brota nada. Apila la lista de conexiones creadas. */
static int vm_sprout(Vm *vm, const double args[4])
{
    if (!(args[2] >= 0.0) || args[2] != floor(args[2])) {
        return vm_fail(vm, "brotar: la cantidad debe ser un entero positivo");
    }
    if (!isfinite(args[3]) || args[3] == 0.0) {
        return vm_fail(vm, "la conductancia de brotar no puede ser 0");
    }
    size_t n_from = 0;
    size_t n_to = 0;
    int result = -1;
    size_t n = 0;
    size_t cap = 0;
    VmSprout *found = NULL;
    unsigned char *linked = NULL;
    int *from = vm_neuron_list(vm, args[0], &n_from);
    int *to = (from != NULL) ? vm_neuron_list(vm, args[1], &n_to) : NULL;
    if (to == NULL) goto done;
    linked = (unsigned char *)malloc((size_t)vm->n_neurons + 1);
    if (linked == NULL) {
        vm_fail(vm, "sin memoria al brotar");
        goto done;
    }
    for (size_t i = 0; i < n_from; ++i) {
        double pre_activity = vm_activity(vm, from[i]);
        if (pre_activity < VM_SPROUT_MIN_ACTIVITY) continue;
        memset(linked, 0, (size_t)vm->n_neurons);
        linked[from[i]] = 1; /* ni consigo misma */
        for (int e = 0; e < vm->n_synapses; ++e) {
            if (vm->syn_active[e] && vm->syn_pre[e] == from[i]) {
                linked[vm->syn_post[e]] = 1;
            }
        }
        for (size_t j = 0; j < n_to; ++j) {
            double post_activity = vm_activity(vm, to[j]);
            if (linked[to[j]] || post_activity < VM_SPROUT_MIN_ACTIVITY) {
                continue;
            }
            linked[to[j]] = 1; /* por si se repite en la lista */
            if (n == cap) {
                cap = (cap == 0) ? 32 : cap * 2;
                VmSprout *grown = (VmSprout *)realloc(
                    found, cap * sizeof(VmSprout));
                if (grown == NULL) {
                    vm_fail(vm, "sin memoria al brotar");
                    goto done;
                }
                found = grown;
            }
            found[n].pre = from[i];
            found[n].post = to[j];
            found[n++].score = pre_activity * post_activity;
        }
    }
    if (n > 1) qsort(found, n, sizeof(VmSprout), vm_sprout_cmp);
    double list;
    VmCollection *out = vm_new_collection(vm, 0, 0, &list);
    if (out == NULL) goto done;
    for (size_t i = 0; i < n && (double)out->len < args[2]; ++i) {
        /* Una neurona repetida en `desde` daria la pareja dos veces. */
        if (vm_find_synapse(vm, found[i].pre, found[i].post) >= 0) continue;
        int e = vm_connect(vm, found[i].pre, found[i].post, args[3], 1.0);
        if (e < 0 || vm_list_append(vm, out, (double)e) != 0) goto done;
    }
    result = vm_push_value(vm, list);
done:
    free(from);
    free(to);
    free(linked);
    free(found);
    return result;
}

/* Lista de [pre, post, peso] de las conexiones quimicas vivas. */
static int vm_list_connections(Vm *vm)
{
    double list;
    VmCollection *out = vm_new_collection(vm, 0, 0, &list);
    if (out == NULL) return -1;
    for (int e = 0; e < vm->n_synapses; ++e) {
        if (!vm->syn_active[e] || vm->syn_is_basic[e] != 0) continue;
        double item;
        VmCollection *row = vm_new_collection(vm, 0, 3, &item);
        if (row == NULL || vm_list_append(vm, out, item) != 0) return -1;
        row->vals[0] = (double)vm->syn_pre[e];
        row->vals[1] = (double)vm->syn_post[e];
        row->vals[2] = vm->synapses[e].w;
        row->len = 3;
    }
    return vm_push_value(vm, list);
}

/* Funciones nativas de crecimiento (indices 32..37 de NATIVE_CALL). */
static int vm_native_growth(Vm *vm, long fn, long argc)
{
    static const struct { int min; int max; } arity[] = {
        {0, 0}, {0, 0}, {0, 1}, {1, 1}, {1, 1}, {4, 4}
    };
    if (argc < arity[fn - 32].min || argc > arity[fn - 32].max) {
        return vm_fail(vm, "numero de argumentos no valido en funcion de red");
    }
    double args[4] = {0.0, 0.0, 0.0, 0.0};
    for (long i = argc - 1; i >= 0; --i) {
        int lists_allowed = fn == 37 && i < 2;
        if ((lists_allowed ? vm_pop_value(vm, &args[i])
                           : vm_pop(vm, &args[i])) != 0) {
            return -1;
        }
    }
    int a = -1;
    switch (fn) {
    case 32: return vm_push(vm, (double)vm->n_neurons);
    case 33: return vm_list_connections(vm);
    case 34: /* crear_neurona([modelo]) */
        if (argc == 1 && vm_neuron_index(vm, args[0], &a) != 0) return -1;
        a = vm_create_neuron(vm, a);
        return a < 0 ? -1 : vm_push(vm, (double)a);
    case 35: /* desconectar(conexion) */
        if (vm_synapse_index(vm, args[0], &a) != 0) return -1;
        vm_disconnect(vm, a);
        return vm_push(vm, 1.0);
    case 36: { /* podar(minimo): cuantas ha quitado */
        long removed = 0;
        for (int e = 0; e < vm->n_synapses; ++e) {
            if (vm->syn_active[e] && vm->syn_is_basic[e] == 0 &&
                vm->synapses[e].w < args[0]) {
                vm_disconnect(vm, e);
                removed++;
            }
        }
        return vm_push(vm, (double)removed);
    }
    default: return vm_sprout(vm, args);
    }
}

/* Funciones nativas sobre la red (indices 24..31 de NATIVE_CALL). */
static int vm_native_network(Vm *vm, long fn, long argc)
{
    static const struct { int min; int max; } arity[] = {
        {0, 0}, {1, 1}, {3, 4}, {2, 2}, {1, 1}, {2, 2}, {1, 1}, {1, 1}
    };
    if (argc < arity[fn - 24].min || argc > arity[fn - 24].max) {
        return vm_fail(vm, "numero de argumentos no valido en funcion de red");
    }
    double args[4] = {0.0, 0.0, 0.0, 1.0}; /* retardo por defecto: 1 ms */
    for (long i = argc - 1; i >= 0; --i) {
        if (vm_pop(vm, &args[i]) != 0) return -1;
    }
    int a;
    int b;
    switch (fn) {
    case 24: /* azar(): uniforme en [0, 1) */
        return vm_push(vm, vm_random(&vm->user_rng));
    case 25: /* semilla(n) */
        if (!isfinite(args[0])) return vm_fail(vm, "semilla no valida");
        vm_seed(&vm->user_rng, args[0]);
        return vm_push(vm, args[0]);
    case 26: /* conectar(pre, post, nS [, retardo]) */
        if (vm_neuron_index(vm, args[0], &a) != 0 ||
            vm_neuron_index(vm, args[1], &b) != 0) {
            return -1;
        }
        a = vm_connect(vm, a, b, args[2], args[3]);
        return a < 0 ? -1 : vm_push(vm, (double)a);
    case 27: /* conexion(pre, post): su numero, o -1 */
        if (vm_neuron_index(vm, args[0], &a) != 0 ||
            vm_neuron_index(vm, args[1], &b) != 0) {
            return -1;
        }
        return vm_push(vm, (double)vm_find_synapse(vm, a, b));
    case 28: /* peso(conexion) */
        if (vm_synapse_index(vm, args[0], &a) != 0) return -1;
        return vm_push(vm, vm->synapses[a].w);
    case 29: /* fijar_peso(conexion, w) */
        if (vm_synapse_index(vm, args[0], &a) != 0) return -1;
        if (!(args[1] >= 0.0 && args[1] <= vm->synapses[a].w_max)) {
            return vm_fail(vm, "el peso debe estar entre 0 y 1");
        }
        if (args[1] < vm->synapses[a].w_min) args[1] = vm->synapses[a].w_min;
        vm->synapses[a].w = args[1];
        return vm_push(vm, args[1]);
    case 30: /* aprender_con_recompensa(tau_ms) */
        if (!(args[0] > 0.0) || !isfinite(args[0])) {
            return vm_fail(vm, "el tiempo de aprender_con_recompensa debe "
                               "ser mayor que 0");
        }
        vm->plasticity_mode = VM_PLASTICITY_REWARD;
        vm->elig_tau_ms = args[0];
        for (int e = 0; e < vm->n_synapses; ++e) vm->syn_elig[e] = 0.0;
        return vm_push(vm, args[0]);
    default: /* 31: recompensar(r) */
        if (vm->plasticity_mode != VM_PLASTICITY_REWARD) {
            return vm_fail(vm, "llama antes a aprender_con_recompensa");
        }
        if (!isfinite(args[0])) return vm_fail(vm, "recompensa no valida");
        return vm_push(vm, vm_reward(vm, args[0]));
    }
}

/* --- Crecer segun lo que se espera ------------------------------------- */

#define VM_CALIBRATION_MS 500.0
#define VM_CALIBRATION_MARGIN 0.95
#define VM_CASE_RATE 0.2     /* media movil de la recompensa por caso */
#define VM_GROW_BELOW -0.5   /* el conjunto, peor que sus partes */
#define VM_DETECTOR_GAIN 4.0 /* sobre la conexion directa mas fuerte */
#define VM_DETECTOR_NS 60.0  /* si no hay conexiones directas */

/* Conexiones quimicas excitadoras que llegan a `post`, en `out` (memoria de
 * malloc con sitio para n_synapses + 1). Devuelve cuantas. */
static int vm_excitatory_inputs(const Vm *vm, int post, int *out)
{
    int n = 0;
    for (int e = 0; e < vm->n_synapses; ++e) {
        if (vm->syn_post[e] == post && vm_learns_by_reward(vm, e)) out[n++] = e;
    }
    return n;
}

/* Spikes que daria la neurona `like` en reposo si sus entradas `conns`
 * dispararan a la vez y siguieran a su ritmo (last_isi), con conductancia ns
 * en cada una y sin contar `skip`. Se simula aparte: no altera la red. -1
 * sin memoria. */
static long vm_probe(Vm *vm, int like, const int *conns, int n, int skip,
                     double ns)
{
    ChemicalSynapse *syn = (ChemicalSynapse *)malloc(
        (size_t)n * sizeof(ChemicalSynapse));
    double *next = (double *)malloc((size_t)n * sizeof(double));
    int probe = (syn != NULL && next != NULL) ? vm_create_neuron(vm, like) : -1;
    long spikes = -1;
    if (probe >= 0) {
        double dt = vm->dt_ms;
        long steps = (long)(VM_CALIBRATION_MS / dt);
        vm->base_ext[probe] = vm->base_ext[like];
        vm->base_dend_ext[probe] = vm->base_dend_ext[like];
        for (int i = 0; i < n; ++i) {
            const ChemicalSynapse *src = &vm->synapses[conns[i]];
            chemical_init(&syn[i], src->delay, ns, src->tau_rise,
                          src->tau_decay, src->reversal, probe);
            next[i] = dt;
        }
        spikes = 0;
        for (long s = 1; s <= steps; ++s) {
            double t = (double)s * dt;
            double current = 0.0;
            double v = vm_neuron_v(vm, probe);
            for (int i = 0; i < n; ++i) {
                if (i == skip) continue;
                chemical_decay(&syn[i], dt);
                chemical_deliver(&syn[i], t);
                current += chemical_current_pa(&syn[i], v);
                if (t >= next[i]) {
                    chemical_schedule(&syn[i], t);
                    next[i] += vm->last_isi[vm->syn_pre[conns[i]]];
                }
            }
            spikes += vm_step_neuron(vm, probe, current, t);
        }
        vm->n_neurons--; /* la neurona de prueba era la ultima */
    }
    free(syn);
    free(next);
    return spikes;
}

/* Ajusta las entradas de una neurona para que responda a todas juntas pero
 * no si falta alguna. Deja el peso al maximo y la conexion fija, para que
 * aprender no deshaga el ajuste. *out: conductancia (nS), o 0 si no hay
 * ninguna que sirva. */
static int vm_calibrate(Vm *vm, int neuron, double *out)
{
    *out = 0.0;
    int *conns = (int *)malloc(((size_t)vm->n_synapses + 1) * sizeof(int));
    if (conns == NULL) return vm_fail(vm, "sin memoria al calibrar");
    int n = vm_excitatory_inputs(vm, neuron, conns);
    int slowest = 0;
    int result = -1;
    if (n == 0) {
        vm_fail(vm, "calibrar: la neurona no tiene entradas excitadoras");
        goto done;
    }
    for (int i = 0; i < n; ++i) {
        double isi = vm->last_isi[vm->syn_pre[conns[i]]];
        if (isi <= 0.0) {
            vm_fail(vm, "calibrar: estimula antes sus entradas, para saber a "
                        "que ritmo disparan");
            goto done;
        }
        if (isi > vm->last_isi[vm->syn_pre[conns[slowest]]]) slowest = i;
    }
    /* Sin la mas lenta queda el grupo incompleto que mas empuja: si ese
     * calla, callan todos. Se busca el ns mas alto con el que calla,
     * subiendo desde abajo: con mucha corriente algunos modelos (HH) se
     * bloquean y callan tambien, y esa zona no sirve. */
    double low = 0.0;
    double high = 0.001;
    while (n > 1 && high < 1000.0) {
        long spikes = vm_probe(vm, neuron, conns, n, slowest, high);
        if (spikes < 0) goto done_memory;
        if (spikes > 0) break;
        low = high;
        high *= 1.5;
    }
    for (int k = 0; k < 20 && n > 1; ++k) {
        double middle = (low + high) / 2.0;
        long spikes = vm_probe(vm, neuron, conns, n, slowest, middle);
        if (spikes < 0) goto done_memory;
        if (spikes > 0) high = middle; else low = middle;
    }
    double ns = (n > 1) ? low * VM_CALIBRATION_MARGIN : 60.0;
    long together = vm_probe(vm, neuron, conns, n, -1, ns);
    if (together < 0) goto done_memory;
    if (together > 0) {
        for (int i = 0; i < n; ++i) {
            ChemicalSynapse *syn = &vm->synapses[conns[i]];
            syn->w = syn->w_max;
            syn->conductance = ns * 0.5 / syn->w_max; /* 0.5 = factor 1 */
            vm->syn_rigid[conns[i]] = 1.0;
        }
        *out = ns;
    }
    result = 0;
    goto done;
done_memory:
    vm_fail(vm, "sin memoria al calibrar");
done:
    free(conns);
    return result;
}

static int vm_int_cmp(const void *pa, const void *pb)
{
    int a = *(const int *)pa;
    int b = *(const int *)pb;
    return (a > b) - (a < b);
}

/* Neurona cuyas entradas excitadoras fijas son exactamente `inputs`
 * (ordenadas y sin repetir), o -1. Se mira en la propia red, asi que vale
 * tambien tras cargar un snapshot. -2 sin memoria. */
static int vm_find_detector(Vm *vm, const int *inputs, size_t n)
{
    int *hits = (int *)calloc((size_t)vm->n_neurons + 1, sizeof(int));
    if (hits == NULL) return -2;
    for (int e = 0; e < vm->n_synapses; ++e) {
        if (!vm_learns_by_reward(vm, e)) continue;
        int *hit = &hits[vm->syn_post[e]];
        int known = vm->syn_rigid[e] == 1.0 &&
                    bsearch(&vm->syn_pre[e], inputs, n, sizeof(int),
                            vm_int_cmp) != NULL;
        if (!known) *hit = -1;
        else if (*hit >= 0) (*hit)++;
    }
    int found = -1;
    for (int i = 0; i < vm->n_neurons && found < 0; ++i) {
        if (hits[i] == (int)n) found = i;
    }
    free(hits);
    return found;
}

/* Neurona para el caso `inputs`, calibrada y conectada a las salidas. -1 con
 * el error puesto, o -2 si no se puede calibrar (no deja nada creado). */
static int vm_grow_detector(Vm *vm, const int *inputs, size_t n,
                            const int *outputs, size_t n_out, double ns)
{
    int neuron = vm_create_neuron(vm, inputs[0]);
    if (neuron < 0) return -1;
    double found = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (vm_connect(vm, inputs[i], neuron, 1.0, 1.0) < 0) return -1;
    }
    if (vm_calibrate(vm, neuron, &found) != 0) return -1;
    if (found <= 0.0) {
        for (size_t i = 0; i < n; ++i) {
            vm_disconnect(vm, vm_find_synapse(vm, inputs[i], neuron));
        }
        vm->n_neurons--;
        return -2;
    }
    for (size_t i = 0; i < n_out; ++i) {
        if (vm_find_synapse(vm, neuron, outputs[i]) < 0 &&
            vm_connect(vm, neuron, outputs[i], ns, 1.0) < 0) {
            return -1;
        }
    }
    return neuron;
}

/* Clave de un caso: la lista de sus entradas escrita como texto. */
static int vm_case_key(Vm *vm, const int *inputs, size_t n, double *key)
{
    VmBuffer b = {NULL, 0, 0, 0};
    char num[32];
    vm_buffer_add(&b, "[", 1);
    for (size_t i = 0; i < n; ++i) {
        snprintf(num, sizeof(num), "%s%d", i > 0 ? ", " : "", inputs[i]);
        vm_buffer_add(&b, num, strlen(num));
    }
    vm_buffer_add(&b, "]", 1);
    if (b.failed) {
        free(b.data);
        return vm_fail(vm, "demasiadas entradas en el caso");
    }
    return vm_new_text_owned(vm, b.data, b.len, key);
}

static double vm_case_value(const Vm *vm, const VmCollection *cases,
                            double key)
{
    long pos = vm_dict_find(vm, cases, key);
    double v = (pos >= 0) ? cases->vals[pos] : 0.0;
    return (vm_is_text(v) || vm_is_collection(v) || !isfinite(v)) ? 0.0 : v;
}

/* aprender_caso(casos, entradas, salidas, r [, nS]): premia la sorpresa (r
 * menos lo que se esperaba del caso) y, si el conjunto va peor de lo que
 * prometen sus partes, crea una neurona para el. Cuando un caso tiene neurona
 * propia, practicarlo no cambia sus conexiones directas: asi lo nuevo no
 * estropea lo ya aprendido. No se congelan, porque entonces las señales
 * sueltas no podrian reaprender si cambian las reglas. Apila la neurona
 * creada, o -1. */
static int vm_learn_case(Vm *vm, const double args[5])
{
    VmCollection *cases = vm_collection_of(vm, args[0]);
    if (cases == NULL || !cases->is_dict) {
        return vm_fail(vm, "aprender_caso necesita un diccionario donde "
                           "apuntar lo que espera");
    }
    if (vm->plasticity_mode != VM_PLASTICITY_REWARD) {
        return vm_fail(vm, "llama antes a aprender_con_recompensa");
    }
    if (!isfinite(args[3]) || !isfinite(args[4])) {
        return vm_fail(vm, "aprender_caso: recompensa o conductancia no "
                           "validas");
    }
    size_t n = 0;
    size_t n_out = 0;
    int result = -1;
    int grown = -1;
    int *in = vm_neuron_list(vm, args[1], &n);
    int *out = (in != NULL) ? vm_neuron_list(vm, args[2], &n_out) : NULL;
    if (out == NULL) goto done;
    if (n == 0 || n_out == 0) {
        vm_fail(vm, "aprender_caso: faltan entradas o salidas");
        goto done;
    }
    qsort(in, n, sizeof(int), vm_int_cmp);
    size_t unique = 1;
    for (size_t i = 1; i < n; ++i) {
        if (in[i] != in[unique - 1]) in[unique++] = in[i];
    }
    n = unique;
    double key;
    double parts = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (vm_case_key(vm, &in[i], 1, &key) != 0) goto done;
        parts += vm_case_value(vm, cases, key) / (double)n;
    }
    if (vm_case_key(vm, in, n, &key) != 0) goto done;
    int detector = (n > 1) ? vm_find_detector(vm, in, n) : -1;
    if (detector == -2) {
        vm_fail(vm, "sin memoria en aprender_caso");
        goto done;
    }
    if (detector >= 0) {
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < n_out; ++j) {
                int e = vm_find_synapse(vm, in[i], out[j]);
                if (e >= 0) vm->syn_elig[e] = 0.0;
            }
        }
    }
    double expected = vm_case_value(vm, cases, key);
    vm_reward(vm, args[3] - expected);
    double mean = expected + VM_CASE_RATE * (args[3] - expected);
    if (vm_dict_set(vm, cases, key, mean) != 0) goto done;
    if (n > 1 && detector < 0 && args[3] <= 0.0 &&
        mean - parts < VM_GROW_BELOW) {
        /* La neurona nueva tiene que imponerse a las conexiones directas,
         * que empujan hacia la respuesta de las partes. */
        double ns = args[4];
        if (ns < 0.0) {
            double strongest = 0.0;
            for (size_t i = 0; i < n; ++i) {
                for (size_t j = 0; j < n_out; ++j) {
                    int e = vm_find_synapse(vm, in[i], out[j]);
                    if (e >= 0 && vm_learns_by_reward(vm, e) &&
                        vm->synapses[e].conductance > strongest) {
                        strongest = vm->synapses[e].conductance;
                    }
                }
            }
            ns = strongest > 0.0 ? strongest * VM_DETECTOR_GAIN
                                 : VM_DETECTOR_NS;
        }
        grown = vm_grow_detector(vm, in, n, out, n_out, ns);
        if (grown == -1) goto done;
        if (grown == -2) grown = -1;
    }
    result = vm_push(vm, (double)grown);
done:
    free(in);
    free(out);
    return result;
}

/* Funciones nativas de aprendizaje estable (indices 38..41). */
static int vm_native_stable(Vm *vm, long fn, long argc)
{
    static const struct { int min; int max; } arity[] = {
        {1, 1}, {2, 2}, {1, 1}, {4, 5}
    };
    if (argc < arity[fn - 38].min || argc > arity[fn - 38].max) {
        return vm_fail(vm, "numero de argumentos no valido en funcion de red");
    }
    double args[5] = {0.0, 0.0, 0.0, 0.0, -1.0}; /* -1: nS automatico */
    for (long i = argc - 1; i >= 0; --i) {
        int any = fn == 41 && i < 3;
        if ((any ? vm_pop_value(vm, &args[i]) : vm_pop(vm, &args[i])) != 0) {
            return -1;
        }
    }
    if (argc == 5 && args[4] <= 0.0) {
        return vm_fail(vm, "aprender_caso: la conductancia debe ser mayor "
                           "que 0");
    }
    int a;
    double ns;
    switch (fn) {
    case 38: /* plasticidad(conexion) */
        if (vm_synapse_index(vm, args[0], &a) != 0) return -1;
        return vm_push(vm, 1.0 - vm->syn_rigid[a]);
    case 39: /* fijar_plasticidad(conexion, f) */
        if (vm_synapse_index(vm, args[0], &a) != 0) return -1;
        if (!(args[1] >= 0.0 && args[1] <= 1.0)) {
            return vm_fail(vm, "la plasticidad debe estar entre 0 y 1");
        }
        vm->syn_rigid[a] = 1.0 - args[1];
        return vm_push(vm, args[1]);
    case 40: /* calibrar(neurona): nS hallados, o 0 si no es posible */
        if (vm_neuron_index(vm, args[0], &a) != 0 ||
            vm_calibrate(vm, a, &ns) != 0) {
            return -1;
        }
        return vm_push(vm, ns);
    default: return vm_learn_case(vm, args);
    }
}

/* Palabras con tilde diacritica: la tilde las hace otra palabra (como/cómo,
 * te/té) y el lexico, que compara sin tildes, las confundiria con formas de
 * otra («cómo» pasaria por «como», de comer). */
static int vm_is_diacritic_word(const char *text)
{
    static const char *const words[] = {
        "qué", "quién", "quiénes", "cuál", "cuáles", "cuánto", "cuánta",
        "cuántos", "cuántas", "cómo", "dónde", "adónde", "cuándo", "tú",
        "él", "mí", "sí", "té", "dé", "sé", "más", "aún", "sólo"
    };
    char *copy = vm_fold_case(text);
    if (copy == NULL) return 0;
    /* sin espacios alrededor */
    char *start = copy;
    while (*start == ' ') start++;
    size_t len = strlen(start);
    while (len > 0 && start[len - 1] == ' ') start[--len] = '\0';
    int found = 0;
    for (size_t i = 0; i < sizeof(words) / sizeof(words[0]); ++i) {
        if (strcmp(start, words[i]) == 0) found = 1;
    }
    free(copy);
    return found;
}

/* parecido(a, b): cuanto se relacionan dos palabras segun el lexico (ver
 * lex_query_match): 1 iguales, 0.9 la misma en otra forma, 0.7 raiz aparente
 * de palabras desconocidas, 0.6 sinonimos, 0 nada. Con varias palabras, el
 * mejor par. Es la misma relacion que usa recuperar_similar, salvo que una
 * palabra con tilde diacritica solo se parece a si misma. */
static int vm_native_similar(Vm *vm, long argc)
{
    if (argc != 2) {
        return vm_fail(vm, "parecido necesita dos textos");
    }
    const char *a;
    const char *b;
    if (vm_pop_text(vm, &b, NULL) != 0 || vm_pop_text(vm, &a, NULL) != 0) {
        return -1;
    }
    if (vm_is_diacritic_word(a) || vm_is_diacritic_word(b)) {
        char *x = vm_fold_case(a);
        char *y = vm_fold_case(b);
        int same = x != NULL && y != NULL && strcmp(x, y) == 0;
        free(x);
        free(y);
        return vm_push(vm, same ? 1.0 : 0.0);
    }
    if (vm->lexicon == NULL) vm->lexicon = lex_open();
    if (vm->lexicon == NULL) return vm_fail(vm, "sin memoria en parecido");
    LexQuery *lq = lex_query_new(vm->lexicon, a);
    char *words = lex_normalize(b);
    if (lq == NULL || words == NULL) {
        lex_query_free(lq);
        free(words);
        return vm_fail(vm, "sin memoria en parecido");
    }
    double best = 0.0;
    const char *p = words;
    const char *word;
    size_t len;
    while (lex_next_word(&p, &word, &len)) {
        double m = lex_query_match(lq, word, len, NULL);
        if (m > best) best = m;
    }
    lex_query_free(lq);
    free(words);
    return vm_push(vm, best);
}

/* Voz (nativas 43 y 44, ver voz.h).
 *   escuchar([wav]): texto dicho por el microfono (espera hasta 10 s a que
 *     se hable y graba hasta 30 s) o, con argumento, en ese WAV; "" si nadie
 *     habla o no se entiende nada.
 *   decir(texto [, wav]): lo dice por el altavoz o, con argumento, lo
 *     escribe en ese WAV; devuelve 1. */
static int vm_native_voice(Vm *vm, long fn, long argc)
{
    char err[512] = "";
    const char *path = NULL;
    if (fn == 43) {
        if (argc > 1) return vm_fail(vm, "escuchar admite como mucho un WAV");
        if (argc == 1 && vm_pop_text(vm, &path, NULL) != 0) return -1;
        float *pcm = NULL;
        size_t n = 0;
        int rc = path != NULL
            ? voz_leer_wav(path, &pcm, &n, err, sizeof(err))
            : voz_grabar(10.0, 30.0, &pcm, &n, err, sizeof(err));
        char *texto = NULL;
        if (rc == 0 && n > 0) {
            rc = voz_transcribir(pcm, n, &texto, err, sizeof(err));
        }
        free(pcm);
        if (rc != 0) {
            snprintf(vm->error, sizeof(vm->error), "escuchar: %.110s", err);
            return -1;
        }
        if (texto == NULL) return vm_push_text(vm, "", 0);
        return vm_push_text_owned(vm, texto, strlen(texto));
    }
    if (argc < 1 || argc > 2) {
        return vm_fail(vm, "decir necesita un texto y, si acaso, un WAV");
    }
    if (argc == 2 && vm_pop_text(vm, &path, NULL) != 0) return -1;
    double value;
    if (vm_pop_value(vm, &value) != 0) return -1;
    /* como imprimir: un numero se dice tal cual */
    char num[64];
    const char *texto = num;
    if (vm_is_text(value)) {
        const VmText *t = vm_text_of(vm, value);
        if (t == NULL) return vm_fail(vm, "texto no valido");
        texto = t->data;
    } else if (vm_is_collection(value)) {
        return vm_fail(vm, "decir necesita un texto o un numero");
    } else {
        snprintf(num, sizeof(num), "%g", value);
    }
    float *pcm = NULL;
    size_t n = 0;
    int rate = 0;
    int rc = voz_sintetizar(texto, &pcm, &n, &rate, err, sizeof(err));
    if (rc == 0) {
        rc = path != NULL
            ? voz_escribir_wav(path, pcm, n, rate, err, sizeof(err))
            : voz_reproducir(pcm, n, rate, err, sizeof(err));
    }
    free(pcm);
    if (rc != 0) {
        snprintf(vm->error, sizeof(vm->error), "decir: %.110s", err);
        return -1;
    }
    return vm_push(vm, 1.0);
}

/* configurar_voz(voz [, velocidad [, tono]]) (nativa 45): la voz de
 * espeak-ng, las palabras por minuto y el tono (0-99) de decir. voz "",
 * velocidad 0 y tono -1 dejan la de antes. Se comprueba ya: una voz que
 * espeak-ng no tiene es error en esta llamada. push(1). */
static int vm_native_configure_voice(Vm *vm, long argc)
{
    if (argc < 1 || argc > 3) {
        return vm_fail(vm, "configurar_voz necesita una voz y, si acaso, "
                           "velocidad y tono");
    }
    double vel = 0.0, tono = -1.0;
    if (argc == 3 && vm_pop(vm, &tono) != 0) return -1;
    if (argc >= 2 && vm_pop(vm, &vel) != 0) return -1;
    const char *voz;
    if (vm_pop_text(vm, &voz, NULL) != 0) return -1;
    char err[256] = "";
    if (voz_configurar(voz[0] != '\0' ? voz : NULL, (int)vel, (int)tono,
                       err, sizeof(err)) != 0) {
        snprintf(vm->error, sizeof(vm->error), "configurar_voz: %.110s", err);
        return -1;
    }
    return vm_push(vm, 1.0);
}

/* Fuente y fecha de los recuerdos (nativas 46..50). Las fechas de
 * engrams.creado_en son UTC ISO 8601; SQLite las pasa a la hora local del
 * equipo ('localtime'). Las filas de antes de diciembre de 2026 guardaban
 * tiempo simulado y no casan con el LIKE: no tienen fecha.
 *   46 fuente([nombre]): con nombre, fija la fuente de lo que se recuerde
 *      despues ("" = ninguna) y devuelve 1; sin el, devuelve la actual.
 *   47 recuerdos_de(fuente, desde, hasta): lista de contenidos del cuerpo,
 *      del mas reciente al mas antiguo (hasta 100). fuente "" = cualquiera;
 *      desde/hasta: fechas locales "AAAA-MM-DD" incluidas, "" = sin limite.
 *   48 fuente_de(texto): la fuente del recuerdo mas reciente con ese
 *      contenido exacto, o "".
 *   49 fecha_de(texto): su fecha local "AAAA-MM-DD HH:MM", o "".
 *   50 fecha_local([dias]): la fecha local de hoy mas `dias`, "AAAA-MM-DD"
 *      (no necesita base de datos). */
#define VM_ISO_LIKE " creado_en LIKE '____-__-__T%'"

static int vm_native_memory_source(Vm *vm, long fn, long argc)
{
    if (fn == 46) {
        if (argc > 1) return vm_fail(vm, "fuente admite un nombre");
        if (argc == 0) {
            const char *f = vm->fuente != NULL ? vm->fuente : "";
            return vm_push_text(vm, f, strlen(f));
        }
        const char *f;
        if (vm_pop_text(vm, &f, NULL) != 0) return -1;
        char *copy = NULL;
        if (f[0] != '\0') {
            copy = (char *)malloc(strlen(f) + 1);
            if (copy == NULL) return vm_fail(vm, "sin memoria");
            strcpy(copy, f);
        }
        free(vm->fuente);
        vm->fuente = copy;
        return vm_push(vm, 1.0);
    }
    if (fn == 50) {
        if (argc > 1) return vm_fail(vm, "fecha_local admite un numero de dias");
        double dias = 0.0;
        if (argc == 1 && vm_pop(vm, &dias) != 0) return -1;
        time_t t = time(NULL) + (time_t)(dias * 86400.0);
        struct tm tm_local;
        char buf[32];
        if (localtime_r(&t, &tm_local) == NULL ||
            strftime(buf, sizeof(buf), "%Y-%m-%d", &tm_local) == 0) {
            return vm_fail(vm, "fecha_local: fecha no valida");
        }
        return vm_push_text(vm, buf, strlen(buf));
    }
    if (vm->db == NULL) return vm_fail(vm, "memoria sin base de datos");
    if (fn == 47) {
        if (argc != 3) {
            return vm_fail(vm, "recuerdos_de necesita fuente, desde y hasta");
        }
        const char *fuente, *desde, *hasta;
        if (vm_pop_text(vm, &hasta, NULL) != 0 ||
            vm_pop_text(vm, &desde, NULL) != 0 ||
            vm_pop_text(vm, &fuente, NULL) != 0) {
            return -1;
        }
        static const char sql[] =
            "SELECT contenido FROM engrams WHERE brain_id=?1"
            " AND (?2 = '' OR quien = ?2)"
            " AND (?3 = '' OR (" VM_ISO_LIKE
            " AND date(creado_en, 'localtime') >= ?3))"
            " AND (?4 = '' OR (" VM_ISO_LIKE
            " AND date(creado_en, 'localtime') <= ?4))"
            " ORDER BY id DESC LIMIT 100;";
        sqlite3_stmt *stmt = NULL;
        if (sqlite3_prepare_v2(vm->db, sql, -1, &stmt, NULL) != VM_SQLITE_OK ||
            stmt == NULL) {
            return vm_fail(vm, "sqlite: recuerdos_de");
        }
        sqlite3_bind_text(stmt, 1, vm_brain(vm), -1, VM_SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 2, fuente, -1, VM_SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 3, desde, -1, VM_SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 4, hasta, -1, VM_SQLITE_TRANSIENT);
        double value;
        VmCollection *out = vm_new_collection(vm, 0, 0, &value);
        if (out == NULL) {
            sqlite3_finalize(stmt);
            return -1;
        }
        while (sqlite3_step(stmt) == VM_SQLITE_ROW) {
            const char *t = sqlite3_column_text(stmt, 0);
            if (t == NULL) continue;
            if (vm_append_piece(vm, out, t, strlen(t)) != 0) {
                sqlite3_finalize(stmt);
                return -1;
            }
        }
        sqlite3_finalize(stmt);
        return vm_push_value(vm, value);
    }
    if (argc != 1) {
        return vm_fail(vm, fn == 48 ? "fuente_de necesita un texto"
                                    : "fecha_de necesita un texto");
    }
    const char *texto;
    if (vm_pop_text(vm, &texto, NULL) != 0) return -1;
    sqlite3_stmt *stmt = NULL;
    const char *sql = fn == 48
        ? "SELECT quien FROM engrams WHERE brain_id=?1 AND contenido=?2"
          " ORDER BY id DESC LIMIT 1;"
        : "SELECT strftime('%Y-%m-%d %H:%M', creado_en, 'localtime')"
          " FROM engrams WHERE brain_id=?1 AND contenido=?2"
          " AND" VM_ISO_LIKE " ORDER BY id DESC LIMIT 1;";
    if (sqlite3_prepare_v2(vm->db, sql, -1, &stmt, NULL) != VM_SQLITE_OK ||
        stmt == NULL) {
        return vm_fail(vm, "sqlite: fuente o fecha de un recuerdo");
    }
    sqlite3_bind_text(stmt, 1, vm_brain(vm), -1, VM_SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 2, texto, -1, VM_SQLITE_TRANSIENT);
    const char *t = NULL;
    if (sqlite3_step(stmt) == VM_SQLITE_ROW) t = sqlite3_column_text(stmt, 0);
    int rc = vm_push_text(vm, t != NULL ? t : "", t != NULL ? strlen(t) : 0);
    sqlite3_finalize(stmt);
    return rc;
}

/* --- JSON: listas y diccionarios como texto ---------------------------
 * a_json(valor) (nativa 52) y de_json(texto) (nativa 53). La memoria guarda
 * textos; con esto guarda tambien listas y diccionarios (recordar
 * a_json(x)) y los recupera (de_json(recuperar_texto(...))).
 *   numeros <-> numeros (sin perder precision), textos <-> textos,
 *   listas <-> arrays, diccionarios <-> objetos, nulo <-> null;
 *   true/false -> 1/0. Las claves numericas se escriben como texto (JSON
 *   solo tiene claves de texto), igual que en Python: al leer son textos.
 * Un numero infinito o NaN, o una coleccion que se contiene a si misma, es
 * un error. */

static void vm_json_text(VmBuffer *b, const char *p, size_t len)
{
    vm_buffer_add(b, "\"", 1);
    for (size_t i = 0; i < len && !b->failed; ++i) {
        unsigned char c = (unsigned char)p[i];
        switch (c) {
        case '"': vm_buffer_add(b, "\\\"", 2); break;
        case '\\': vm_buffer_add(b, "\\\\", 2); break;
        case '\n': vm_buffer_add(b, "\\n", 2); break;
        case '\t': vm_buffer_add(b, "\\t", 2); break;
        case '\r': vm_buffer_add(b, "\\r", 2); break;
        default:
            if (c < 0x20) {
                char esc[8];
                snprintf(esc, sizeof(esc), "\\u%04x", c);
                vm_buffer_add(b, esc, 6);
            } else {
                vm_buffer_add(b, p + i, 1);
            }
        }
    }
    vm_buffer_add(b, "\"", 1);
}

/* 0 bien; -1 con el error puesto. */
static int vm_json_write(Vm *vm, VmBuffer *b, double value, int depth)
{
    const VmText *text = vm_text_of(vm, value);
    const VmCollection *coll = vm_collection_of(vm, value);
    if (text != NULL) {
        vm_json_text(b, text->data, text->len);
        return 0;
    }
    if (vm_is_null(value)) {
        vm_buffer_add(b, "null", 4);
        return 0;
    }
    if (coll == NULL) {
        if (!isfinite(value)) {
            return vm_fail(vm, "a_json: un numero infinito o NaN no cabe en JSON");
        }
        char num[64];
        if (value == floor(value) && fabs(value) < 1e15) {
            snprintf(num, sizeof(num), "%.0f", value + 0.0);
        } else {
            /* el texto mas corto que vuelve al mismo numero */
            for (int prec = 15; prec <= 17; ++prec) {
                snprintf(num, sizeof(num), "%.*g", prec, value);
                if (strtod(num, NULL) == value) break;
            }
        }
        vm_buffer_add(b, num, strlen(num));
        return 0;
    }
    if (depth >= VM_MAX_NESTING) {
        return vm_fail(vm, "a_json: listas demasiado anidadas (o que se "
                           "contienen a si mismas)");
    }
    vm_buffer_add(b, coll->is_dict ? "{" : "[", 1);
    for (size_t i = 0; i < coll->len && !b->failed; ++i) {
        if (i > 0) vm_buffer_add(b, ", ", 2);
        if (coll->is_dict) {
            const VmText *k = vm_text_of(vm, coll->keys[i]);
            if (k != NULL) {
                vm_json_text(b, k->data, k->len);
            } else {
                char num[64];
                vm_format_number(coll->keys[i], num);
                vm_json_text(b, num, strlen(num));
            }
            vm_buffer_add(b, ": ", 2);
        }
        if (vm_json_write(vm, b, coll->vals[i], depth + 1) != 0) return -1;
    }
    vm_buffer_add(b, coll->is_dict ? "}" : "]", 1);
    return 0;
}

typedef struct {
    const char *start;
    const char *p;
} VmJsonIn;

static int vm_json_fail(Vm *vm, const VmJsonIn *in, const char *what)
{
    snprintf(vm->error, sizeof(vm->error),
             "de_json: %s en la posicion %ld", what,
             (long)(in->p - in->start));
    return -1;
}

static void vm_json_space(VmJsonIn *in)
{
    while (*in->p == ' ' || *in->p == '\t' || *in->p == '\n' ||
           *in->p == '\r') {
        in->p++;
    }
}

/* Un codigo de \uXXXX en UTF-8. */
static size_t vm_utf8(unsigned long cp, char out[4])
{
    if (cp < 0x80) { out[0] = (char)cp; return 1; }
    if (cp < 0x800) {
        out[0] = (char)(0xC0 | (cp >> 6));
        out[1] = (char)(0x80 | (cp & 0x3F));
        return 2;
    }
    if (cp < 0x10000) {
        out[0] = (char)(0xE0 | (cp >> 12));
        out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (char)(0x80 | (cp & 0x3F));
        return 3;
    }
    out[0] = (char)(0xF0 | (cp >> 18));
    out[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
    out[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
    out[3] = (char)(0x80 | (cp & 0x3F));
    return 4;
}

static int vm_json_hex4(const char *p, unsigned long *out)
{
    unsigned long v = 0;
    for (int i = 0; i < 4; ++i) {
        char c = p[i];
        int d = (c >= '0' && c <= '9') ? c - '0'
              : (c >= 'a' && c <= 'f') ? c - 'a' + 10
              : (c >= 'A' && c <= 'F') ? c - 'A' + 10 : -1;
        if (d < 0) return -1;
        v = v * 16 + (unsigned long)d;
    }
    *out = v;
    return 0;
}

/* Lee un texto JSON (in->p en la comilla) y deja en *out un texto de la VM. */
static int vm_json_read_text(Vm *vm, VmJsonIn *in, double *out)
{
    VmBuffer b = {NULL, 0, 0, 0};
    in->p++;
    while (*in->p != '"') {
        if (*in->p == '\0' || (unsigned char)*in->p < 0x20) {
            free(b.data);
            return vm_json_fail(vm, in, "texto sin cerrar");
        }
        if (*in->p != '\\') {
            vm_buffer_add(&b, in->p++, 1);
            continue;
        }
        in->p++;
        char c = *in->p++;
        const char *simple = NULL;
        switch (c) {
        case '"': simple = "\""; break;
        case '\\': simple = "\\"; break;
        case '/': simple = "/"; break;
        case 'n': simple = "\n"; break;
        case 't': simple = "\t"; break;
        case 'r': simple = "\r"; break;
        case 'b': simple = "\b"; break;
        case 'f': simple = "\f"; break;
        case 'u': {
            unsigned long cp, lo;
            if (vm_json_hex4(in->p, &cp) != 0) {
                free(b.data);
                return vm_json_fail(vm, in, "\\u no valido");
            }
            in->p += 4;
            if (cp >= 0xD800 && cp <= 0xDBFF && in->p[0] == '\\' &&
                in->p[1] == 'u' && vm_json_hex4(in->p + 2, &lo) == 0 &&
                lo >= 0xDC00 && lo <= 0xDFFF) {
                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                in->p += 6;
            }
            if (cp == 0) {
                free(b.data);
                return vm_json_fail(vm, in, "un texto no puede tener \\u0000");
            }
            char enc[4];
            vm_buffer_add(&b, enc, vm_utf8(cp, enc));
            break;
        }
        default:
            free(b.data);
            return vm_json_fail(vm, in, "escape no valido");
        }
        if (simple != NULL) vm_buffer_add(&b, simple, 1);
    }
    in->p++;
    if (b.failed) {
        free(b.data);
        return vm_fail(vm, "de_json: texto demasiado largo");
    }
    if (b.data == NULL) return vm_new_text(vm, "", 0, out);
    int rc = vm_new_text(vm, b.data, b.len, out);
    free(b.data);
    return rc;
}

static int vm_json_read(Vm *vm, VmJsonIn *in, double *out, int depth)
{
    vm_json_space(in);
    char c = *in->p;
    if (depth >= VM_MAX_NESTING) {
        return vm_json_fail(vm, in, "demasiado anidado");
    }
    if (c == '"') return vm_json_read_text(vm, in, out);
    if (c == '[' || c == '{') {
        int is_dict = (c == '{');
        in->p++;
        VmCollection *coll = vm_new_collection(vm, is_dict, 0, out);
        if (coll == NULL) return -1;
        vm_json_space(in);
        if (*in->p == (is_dict ? '}' : ']')) {
            in->p++;
            return 0;
        }
        for (;;) {
            double key = 0.0, value;
            if (is_dict) {
                vm_json_space(in);
                if (*in->p != '"') return vm_json_fail(vm, in, "se esperaba una clave");
                if (vm_json_read_text(vm, in, &key) != 0) return -1;
                vm_json_space(in);
                if (*in->p != ':') return vm_json_fail(vm, in, "se esperaba ':'");
                in->p++;
            }
            if (vm_json_read(vm, in, &value, depth + 1) != 0) return -1;
            if (is_dict ? vm_dict_set(vm, coll, key, value) != 0
                        : vm_list_append(vm, coll, value) != 0) {
                return -1;
            }
            vm_json_space(in);
            if (*in->p == ',') {
                in->p++;
                continue;
            }
            if (*in->p == (is_dict ? '}' : ']')) {
                in->p++;
                return 0;
            }
            return vm_json_fail(vm, in, is_dict ? "se esperaba ',' o '}'"
                                                : "se esperaba ',' o ']'");
        }
    }
    if (strncmp(in->p, "true", 4) == 0) { in->p += 4; *out = 1.0; return 0; }
    if (strncmp(in->p, "false", 5) == 0) { in->p += 5; *out = 0.0; return 0; }
    if (strncmp(in->p, "null", 4) == 0) { in->p += 4; *out = vm_null(); return 0; }
    if (c == '-' || (c >= '0' && c <= '9')) {
        char *end;
        double v = strtod(in->p, &end);
        if (end == in->p || !isfinite(v)) {
            return vm_json_fail(vm, in, "numero no valido");
        }
        in->p = end;
        *out = v;
        return 0;
    }
    return vm_json_fail(vm, in, "valor no valido");
}

static int vm_native_json(Vm *vm, long fn, long argc)
{
    if (argc != 1) {
        return vm_fail(vm, fn == 52 ? "a_json necesita un valor"
                                    : "de_json necesita un texto");
    }
    if (fn == 52) {
        double value;
        if (vm_pop_value(vm, &value) != 0) return -1;
        VmBuffer b = {NULL, 0, 0, 0};
        if (vm_json_write(vm, &b, value, 0) != 0) {
            free(b.data);
            return -1;
        }
        if (b.failed) {
            free(b.data);
            return vm_fail(vm, "a_json: demasiado largo (maximo 1 MiB)");
        }
        if (b.data == NULL) return vm_push_text(vm, "", 0);
        return vm_push_text_owned(vm, b.data, b.len);
    }
    const char *text;
    if (vm_pop_text(vm, &text, NULL) != 0) return -1;
    VmJsonIn in = {text, text};
    double value;
    if (vm_json_read(vm, &in, &value, 0) != 0) return -1;
    vm_json_space(&in);
    if (*in.p != '\0') return vm_json_fail(vm, &in, "sobra texto");
    return vm_push_value(vm, value);
}

/* Pregunta por la terminal (/dev/tty, no la entrada estandar, que es del
 * programa) si se permite usar una herramienta. Sin terminal: no. */
static int vm_tool_confirm(const char *nombre, const char *descripcion,
                           char *const *argv)
{
    FILE *tty = fopen("/dev/tty", "r+");
    if (tty == NULL) return 0;
    fprintf(tty, "Soma quiere ejecutar \"%s\"", nombre);
    if (descripcion != NULL) fprintf(tty, " (%s)", descripcion);
    fprintf(tty, ":");
    for (char *const *a = argv; *a != NULL; ++a) fprintf(tty, " %s", *a);
    fprintf(tty, "\n¿Permitir? (s/n) ");
    fflush(tty);
    char line[32];
    int ok = 0;
    if (fgets(line, sizeof(line), tty) != NULL) {
        line[strcspn(line, "\r\n")] = '\0';
        ok = strcmp(line, "s") == 0 || strcmp(line, "S") == 0 ||
             strcmp(line, "si") == 0 || strcmp(line, "sí") == 0 ||
             strcmp(line, "Si") == 0 || strcmp(line, "Sí") == 0;
    }
    fclose(tty);
    return ok;
}

/* Diccionario {"ok": codigo == 0, "salida": texto, "codigo": codigo}. */
static int vm_push_tool_result(Vm *vm, int codigo, const char *salida)
{
    double dict, k, v;
    VmCollection *out = vm_new_collection(vm, 1, 3, &dict);
    if (out == NULL) return -1;
    if (vm_new_text(vm, "ok", 2, &k) != 0 ||
        vm_dict_set(vm, out, k, codigo == 0 ? 1.0 : 0.0) != 0 ||
        vm_new_text(vm, "salida", 6, &k) != 0 ||
        vm_new_text(vm, salida, strlen(salida), &v) != 0 ||
        vm_dict_set(vm, out, k, v) != 0 ||
        vm_new_text(vm, "codigo", 6, &k) != 0 ||
        vm_dict_set(vm, out, k, (double)codigo) != 0) {
        return -1;
    }
    return vm_push_value(vm, dict);
}

/* proceso(cmd, args, permiso, tiempo [, descripcion]) (nativa 51):
 * ejecuta cmd (partido por espacios) con los elementos de la lista args
 * como argumentos sueltos, sin shell (`;` o `$(...)` llegan literales).
 * permiso: "libre" o "confirmar" (pregunta antes por la terminal; sin
 * terminal, no se permite). tiempo: segundos de CPU como maximo. Devuelve
 * {"ok", "salida", "codigo"}: codigo es el de salida del programa, 127 si
 * no existe, -1 si no se permitio y -2 si se acabo el tiempo. La salida se
 * recorta a 64 KB. Cada llamada va a audit_log, y un script del sandbox
 * (BD de solo lectura) no puede ejecutar procesos. Una lista blanca de
 * programas se escribe en Soma: lib/herramientas.soma. */
#define VM_TOOL_MAX_ARGS 64

static int vm_native_tool(Vm *vm, long argc)
{
    if (argc < 4 || argc > 5) {
        return vm_fail(vm, "proceso necesita cmd, args, permiso, tiempo y, "
                           "si acaso, una descripcion");
    }
    double desc_v = 0.0, tiempo, permiso_v, args_v, cmd_v;
    if (argc == 5 && vm_pop_value(vm, &desc_v) != 0) return -1;
    if (vm_pop(vm, &tiempo) != 0 || vm_pop_value(vm, &permiso_v) != 0 ||
        vm_pop_value(vm, &args_v) != 0 || vm_pop_value(vm, &cmd_v) != 0) {
        return -1;
    }
    if (vm->readonly) {
        return vm_fail(vm, "un script del sandbox no puede ejecutar procesos");
    }
    const VmText *cmd = vm_text_of(vm, cmd_v);
    const VmText *permiso = vm_text_of(vm, permiso_v);
    const VmText *desc = argc == 5 ? vm_text_of(vm, desc_v) : NULL;
    if (cmd == NULL || cmd->len == 0) {
        return vm_fail(vm, "proceso: cmd debe ser un texto no vacio");
    }
    if (permiso == NULL || (strcmp(permiso->data, "libre") != 0 &&
                            strcmp(permiso->data, "confirmar") != 0)) {
        return vm_fail(vm, "proceso: permiso es \"libre\" o \"confirmar\"");
    }
    if (!(tiempo > 0.0)) return vm_fail(vm, "proceso: tiempo debe ser > 0");
    if (desc != NULL && desc->len == 0) desc = NULL;
    const VmCollection *args = vm_collection_of(vm, args_v);
    if (args == NULL || args->is_dict) {
        return vm_fail(vm, "proceso: los argumentos van en una lista");
    }

    /* argv: las palabras de cmd y luego cada argumento, sin shell. */
    char *cmd_copy = (char *)malloc(cmd->len + 1);
    if (cmd_copy == NULL) return vm_fail(vm, "sin memoria");
    memcpy(cmd_copy, cmd->data, cmd->len + 1);
    char *argv[VM_TOOL_MAX_ARGS + 1];
    char nums[VM_TOOL_MAX_ARGS][32];
    int n = 0;
    char *save = NULL;
    for (char *w = strtok_r(cmd_copy, " \t", &save); w != NULL;
         w = strtok_r(NULL, " \t", &save)) {
        if (n == VM_TOOL_MAX_ARGS) break;
        argv[n++] = w;
    }
    for (size_t i = 0; args != NULL && i < args->len; ++i) {
        if (n == VM_TOOL_MAX_ARGS) {
            free(cmd_copy);
            return vm_fail(vm, "proceso: demasiados argumentos");
        }
        const VmText *t = vm_text_of(vm, args->vals[i]);
        if (t != NULL) {
            argv[n++] = t->data;
        } else if (!vm_is_collection(args->vals[i])) {
            snprintf(nums[n], sizeof(nums[n]), "%g", args->vals[i]);
            argv[n] = nums[n];
            n++;
        } else {
            free(cmd_copy);
            return vm_fail(vm, "proceso: cada argumento es un texto o un numero");
        }
    }
    argv[n] = NULL;

    int codigo;
    size_t cap = 65536;
    char *buf = (char *)malloc(cap);
    if (buf == NULL) {
        free(cmd_copy);
        return vm_fail(vm, "sin memoria");
    }
    buf[0] = '\0';
    int permitido = strcmp(permiso->data, "libre") == 0 ||
                    vm_tool_confirm(argv[0],
                                    desc != NULL ? desc->data : NULL, argv);
    int pipefd[2];
    if (!permitido) {
        codigo = -1;
    } else if (pipe(pipefd) != 0) {
        free(buf);
        free(cmd_copy);
        return vm_fail(vm, "proceso: no se pudo crear el tubo");
    } else {
        fflush(stdout);
        pid_t pid = fork();
        if (pid == 0) {
            struct rlimit lim;
            lim.rlim_cur = lim.rlim_max = (rlim_t)(tiempo + 1.0);
            setrlimit(RLIMIT_CPU, &lim);
            lim.rlim_cur = lim.rlim_max = 0;
            setrlimit(RLIMIT_CORE, &lim);
            int null_fd = open("/dev/null", O_RDONLY);
            if (null_fd >= 0) {
                dup2(null_fd, STDIN_FILENO);
                close(null_fd);
            }
            dup2(pipefd[1], STDOUT_FILENO);
            close(pipefd[0]);
            close(pipefd[1]);
            execvp(argv[0], argv);
            _exit(127);
        }
        close(pipefd[1]);
        if (pid < 0) {
            close(pipefd[0]);
            free(buf);
            free(cmd_copy);
            return vm_fail(vm, "proceso: no se pudo lanzar el programa");
        }
        int status = 0;
        int timed_out = vm_child_collect(pid, pipefd[0], tiempo, buf, cap,
                                         &status);
        close(pipefd[0]);
        codigo = timed_out ? -2
               : WIFEXITED(status) ? WEXITSTATUS(status) : -2;
    }
    free(cmd_copy);
    /* como una linea de leer_texto: sin el salto final */
    size_t len = strlen(buf);
    while (len > 0 && (buf[len - 1] == '\n' || buf[len - 1] == '\r')) {
        buf[--len] = '\0';
    }
    {
        char detalle[96];
        snprintf(detalle, sizeof(detalle),
                 "{\"permitido\":%d,\"codigo\":%d}", permitido, codigo);
        vm_audit_event(vm, "vm", "proceso", cmd->data, detalle);
    }
    int rc = vm_push_tool_result(vm, codigo, buf);
    free(buf);
    return rc;
}

/* Funciones nativas sobre colecciones (indices 14..23 de NATIVE_CALL). */
static int vm_native_collection(Vm *vm, long fn, long argc)
{
    static const struct { int min; int max; } arity[] = {
        {2, 2}, {2, 2}, {1, 1}, {1, 1}, {2, 2},
        {1, 2}, {2, 3}, {1, 1}, {3, 3}, {1, 1}
    };
    if (argc < arity[fn - 14].min || argc > arity[fn - 14].max) {
        return vm_fail(vm, "numero de argumentos no valido en funcion de "
                           "listas");
    }
    double args[3] = {0.0, 0.0, 0.0};
    for (long i = argc - 1; i >= 0; --i) {
        if (vm_pop_value(vm, &args[i]) != 0) return -1;
    }
    VmCollection *coll = vm_collection_of(vm, args[0]);
    const VmText *text = vm_text_of(vm, args[0]);
    int is_list = coll != NULL && !coll->is_dict;
    switch (fn) {
    case 14: /* agregar(lista, x): devuelve la misma lista */
        if (!is_list) return vm_fail(vm, "agregar necesita una lista");
        if (vm_list_append(vm, coll, args[1]) != 0) return -1;
        return vm_push_value(vm, args[0]);
    case 15:
        if (coll == NULL) {
            return vm_fail(vm, "quitar necesita una lista o un diccionario");
        }
        return vm_remove(vm, coll, args[1]);
    case 16:
        if (coll == NULL || is_list) {
            return vm_fail(vm, "claves necesita un diccionario");
        }
        return vm_keys(vm, coll);
    case 17:
        if (!is_list) return vm_fail(vm, "ordenar necesita una lista");
        return vm_sorted(vm, coll);
    case 18: {
        const VmText *sep = vm_text_of(vm, args[1]);
        if (!is_list || sep == NULL) {
            return vm_fail(vm, "unir necesita una lista y un texto");
        }
        return vm_join(vm, coll, sep);
    }
    case 19: {
        const VmText *sep = vm_text_of(vm, args[1]);
        if (text == NULL || (argc == 2 && sep == NULL)) {
            return vm_fail(vm, "dividir necesita un texto y, si se indica, "
                               "un separador de texto");
        }
        if (sep != NULL && sep->len == 0) {
            return vm_fail(vm, "el separador de dividir no puede estar vacio");
        }
        return vm_split(vm, text, sep, 0);
    }
    case 20:
        return vm_slice(vm, args, argc);
    case 21:
        if (coll == NULL) {
            return vm_fail(vm, "copiar necesita una lista o un diccionario");
        }
        return vm_copy_collection(vm, coll);
    case 22: { /* obtener(dic, clave, si_falta) */
        if (coll == NULL || is_list) {
            return vm_fail(vm, "obtener necesita un diccionario");
        }
        if (vm_key_valid(vm, args[1]) != 0) return -1;
        long pos = vm_dict_find(vm, coll, args[1]);
        return vm_push_value(vm, pos >= 0 ? coll->vals[pos] : args[2]);
    }
    default: /* 23: lo que recorre `para x en ...`, siempre una lista */
        if (is_list) return vm_push_value(vm, args[0]);
        if (coll != NULL) return vm_keys(vm, coll);
        if (text != NULL) return vm_split(vm, text, NULL, 1);
        return vm_fail(vm, "para necesita rango(...), una lista, un "
                           "diccionario o un texto");
    }
}

/* Funciones nativas sobre textos (indices 8..13 de NATIVE_CALL). */
static int vm_native_text(Vm *vm, long fn, long argc)
{
    if (argc != ((fn == 12) ? 2 : 1)) {
        return vm_fail(vm, "numero de argumentos no valido en funcion de texto");
    }
    const char *text;
    size_t len;
    if (fn != 13 && vm_top_has_collection(vm, (int)argc)) {
        double value;
        if (fn == 12) return vm_contains(vm);
        if (vm_pop_value(vm, &value) != 0) return -1;
        if (fn == 8) {
            char *written = vm_collection_text(vm, value, &len);
            return written != NULL ? vm_push_text_owned(vm, written, len) : -1;
        }
        if (fn == 10) return vm_push(vm, 0.0);
        if (fn == 11) {
            return vm_push(vm, (double)vm_collection_of(vm, value)->len);
        }
        return vm_fail(vm, "una lista o un diccionario no es un numero");
    }
    if (fn <= 10) { /* texto, numero y es_numero aceptan ambos tipos */
        double value;
        if (vm_pop_value(vm, &value) != 0) return -1;
        if (vm_is_null(value)) {
            if (fn == 8) return vm_push_text(vm, "nulo", 4);
            if (fn == 10) return vm_push(vm, 0.0);
            return vm_fail(vm, "nulo no es un numero");
        }
        if (!vm_is_text(value)) {
            if (fn == 9) return vm_push(vm, value);
            if (fn == 10) return vm_push(vm, 1.0);
            char buf[64];
            vm_format_number(value, buf);
            return vm_push_text(vm, buf, strlen(buf));
        }
        if (fn == 8) return vm_push_value(vm, value);
        const VmText *source = vm_text_of(vm, value);
        double number = 0.0;
        int ok = source != NULL && vm_parse_number(source->data, &number) == 0;
        if (fn == 10) return vm_push(vm, ok ? 1.0 : 0.0);
        if (!ok) return vm_fail(vm, "el texto no es un numero");
        return vm_push(vm, number);
    }
    if (vm_pop_text(vm, &text, &len) != 0) return -1;
    if (fn == 11) { /* longitud en caracteres UTF-8, no en bytes */
        size_t chars = 0;
        for (size_t i = 0; i < len; ++i) {
            if (((unsigned char)text[i] & 0xC0) != 0x80) chars++;
        }
        return vm_push(vm, (double)chars);
    }
    if (fn == 12) { /* contiene(donde, que) */
        const char *where;
        if (vm_pop_text(vm, &where, NULL) != 0) return -1;
        return vm_push(vm, strstr(where, text) != NULL ? 1.0 : 0.0);
    }
    char *copy = (char *)malloc(len + 1);
    if (copy != NULL) {
        memcpy(copy, text, len + 1);
        lex_lowercase(copy);
    }
    return vm_push_text_owned(vm, copy, len);
}

/* Lee una linea de stdin sin su salto (ni el \r de Windows). Vacia antes
 * stdout, para que la pregunta se vea aunque la salida vaya a un tubo.
 * Devuelve memoria de malloc, o NULL con el error puesto. */
static char *vm_read_line(Vm *vm, const char *eof_message, size_t *out_len)
{
    fflush(stdout);
    size_t cap = 128;
    size_t len = 0;
    char *line = (char *)malloc(cap);
    int c = EOF;
    while (line != NULL && (c = getc(stdin)) != EOF && c != '\n') {
        if (c == '\0' || len >= VM_MAX_TEXT_LEN) {
            free(line);
            vm_fail(vm, c == '\0' ? "la entrada contiene un byte nulo"
                                  : "texto demasiado largo (maximo 1 MiB)");
            return NULL;
        }
        if (len + 1 == cap) {
            char *grown = (char *)realloc(line, cap * 2);
            if (grown == NULL) {
                free(line);
                line = NULL;
                break;
            }
            line = grown;
            cap *= 2;
        }
        line[len++] = (char)c;
    }
    if (line == NULL) {
        vm_fail(vm, "sin memoria para la entrada");
        return NULL;
    }
    if (c == EOF && len == 0) {
        free(line);
        vm_fail(vm, eof_message);
        return NULL;
    }
    if (len > 0 && line[len - 1] == '\r') len--;
    line[len] = '\0';
    *out_len = len;
    return line;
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
        vm->error_line = in->line;
        vm->error_column = in->column;
        vm->error_file = in->file;
        if (vm->heap_bytes > vm->heap_gc_at) {
            vm_collect(vm);
            if (vm->heap_bytes > VM_MAX_HEAP_BYTES) {
                return vm_fail(vm, "memoria de textos y listas agotada (64 MiB)");
            }
        }
        if (vm->trace_enabled) {
            fprintf(stderr, "[trace] pc=%zu op=%d sp=%d depth=%d\n",
                    pc, in->op, vm->sp, vm->call_depth);
        }
        double a;
        double b;
        switch (in->op) {
        case VM_HALT:
            return 0;
        case VM_PUSH_CONST:
            if (vm_push(vm, in->num) != 0) return -1;
            break;
        case VM_POP:
            if (vm_pop_value(vm, &a) != 0) return -1;
            break;
        case VM_PUSH_NULL:
            if (vm_push_value(vm, vm_null()) != 0) return -1;
            break;
        case VM_PUSH_TEXT:
            if (in->text == NULL) return vm_fail(vm, "PUSH_TEXT sin texto");
            if (vm_push_text(vm, in->text, strlen(in->text)) != 0) return -1;
            break;
        case VM_ADD:
            if (vm->sp >= 2 && vm_top_has_collection(vm, 2)) {
                if (vm_concat_lists(vm) != 0) return -1;
                break;
            }
            if (vm->sp >= 2 && (vm_is_text(vm->stack[vm->sp - 1]) ||
                                vm_is_text(vm->stack[vm->sp - 2]))) {
                if (vm_concat(vm) != 0) return -1;
                break;
            }
            /* fallthrough */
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
            if (vm_reserve_neurons(vm, (size_t)vm->n_neurons + 1) != 0) {
                return -1;
            }
            LIF *n = &vm->neurons[vm->n_neurons];
            lif_init(n, 20.0, -70.0, -55.0, -75.0, 100.0);
            n->i_ext = i_ext;
            vm_reset_neuron_slot(vm, vm->n_neurons, 0, i_ext, 0.0, -55.0);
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
            vm->base_ext[idx] += amount;
            switch (vm->neuron_kind[idx]) {
            case 1: vm->izh_neurons[idx].i_ext = vm->base_ext[idx]; break;
            case 2: vm->adex_neurons[idx].i_ext = vm->base_ext[idx]; break;
            case 3: vm->hh_neurons[idx].i_ext = vm->base_ext[idx]; break;
            case 4: vm->multi_neurons[idx].i_soma = vm->base_ext[idx]; break;
            default: vm->neurons[idx].i_ext = vm->base_ext[idx]; break;
            }
            break;
        }
        case VM_TICK: {
            double steps_d;
            if (vm_pop(vm, &steps_d) != 0) return -1;
            long steps = (long)steps_d;
            if (steps < 0) return vm_fail(vm, "TICK con pasos negativos");
            if (vm_do_tick(vm, steps, -1) != 0) return -1;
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
        case VM_MEM_STORE: {
            const char *text = in->text;
            if (text == NULL && vm_pop_text(vm, &text, NULL) != 0) return -1;
            /* Operando opcional: codigo de tipo (0..5, ver VM_ENGRAM_TIPOS). */
            long tipo_code = (long)in->num;
            if (in->num != (double)tipo_code || tipo_code < 0 ||
                tipo_code > 5) {
                return vm_fail(vm, "MEM_STORE con tipo invalido");
            }
            if (vm_pop(vm, &a) != 0) return -1;
            if (vm_mem_store(vm, text, a, VM_ENGRAM_TIPOS[tipo_code]) != 0) {
                return -1;
            }
            break;
        }
        case VM_MEM_RECALL:
        case VM_MEM_RECALL_TEXT: {
            const char *text = in->text;
            if (text == NULL && vm_pop_text(vm, &text, NULL) != 0) return -1;
            long long id = -1;
            if (vm_mem_recall(vm, text, &a, &id) != 0) return -1;
            if (in->op == VM_MEM_RECALL_TEXT) {
                if (vm_push_engram_text(vm, id) != 0) return -1;
            } else if (vm_push(vm, a) != 0) {
                return -1;
            }
            break;
        }
        case VM_MEM_RECALL_SIMILAR: {
            const char *text = in->text;
            if (text == NULL && vm_pop_text(vm, &text, NULL) != 0) return -1;
            long long id = -1;
            if (vm_mem_recall_similar(vm, text, &id) != 0 ||
                vm_push_engram_text(vm, id) != 0) {
                return -1;
            }
            break;
        }
        case VM_PRINT:
            if (vm_pop_value(vm, &a) != 0) return -1;
            if (vm_is_text(a)) {
                const VmText *text = vm_text_of(vm, a);
                if (text == NULL) return vm_fail(vm, "texto no valido");
                printf("%s\n", text->data);
            } else if (vm_is_collection(a)) {
                size_t written_len;
                char *written = vm_collection_text(vm, a, &written_len);
                if (written == NULL) return -1;
                printf("%s\n", written);
                free(written);
            } else if (vm_is_null(a)) {
                printf("nulo\n");
            } else {
                printf("%g\n", a);
            }
            break;
        case VM_MEM_FORGET: {
            if (vm_pop(vm, &a) != 0) return -1;
            sqlite3_stmt *stmt = NULL;
            int rc = sqlite3_prepare_v2(vm->db,
                "DELETE FROM engrams WHERE saliencia < ?1 AND brain_id=?2;",
                -1, &stmt, NULL);
            if (rc != VM_SQLITE_OK || stmt == NULL) {
                return vm_fail(vm, "sqlite: prepare FORGET");
            }
            sqlite3_bind_double(stmt, 1, a);
            sqlite3_bind_text(stmt, 2, vm_brain(vm), -1, VM_SQLITE_TRANSIENT);
            rc = sqlite3_step(stmt);
            long deleted = (long)sqlite3_changes(vm->db);
            sqlite3_finalize(stmt);
            if (rc != VM_SQLITE_DONE) {
                return vm_fail(vm, "sqlite: FORGET");
            }
            vm_exec_quiet(vm->db,
                "DELETE FROM engram_vec WHERE rowid NOT IN"
                " (SELECT id FROM engrams);");
            if (vm_audit(vm, 0, deleted) != 0) return -1;
            if (vm_push(vm, (double)deleted) != 0) return -1;
            break;
        }
        case VM_MEM_CONSOLIDATE: {
            long merged = 0;
            if (vm_exec_count(vm,
                    "DELETE FROM engrams WHERE id NOT IN "
                    "(SELECT MAX(id) FROM engrams GROUP BY brain_id, contenido);",
                    &merged) != 0) {
                return -1;
            }
            vm_exec_quiet(vm->db,
                "DELETE FROM engram_vec WHERE rowid NOT IN"
                " (SELECT id FROM engrams);");
            if (vm_audit(vm, merged, 0) != 0) return -1;
            if (vm_push(vm, (double)merged) != 0) return -1;
            break;
        }
        case VM_DUP:
            if (vm->sp <= 0) return vm_fail(vm, "stack underflow");
            if (vm_push_value(vm, vm->stack[vm->sp - 1]) != 0) return -1;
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
            if (vm_reserve_synapses(vm, (size_t)vm->n_synapses + 1) != 0) {
                return -1;
            }
            int e = vm->n_synapses;
            chemical_init(&vm->synapses[e], delay_d, cond_d, 0.5, 5.0,
                          0.0, post);
            vm->syn_pre[e] = pre;
            vm->syn_post[e] = post;
            vm->syn_decay_g[e] = exp(-vm->dt_ms / 5.0);
            vm->syn_decay_rise[e] = exp(-vm->dt_ms / 0.5);
            vm->syn_peak[e] = chemical_normalization_peak(&vm->synapses[e]);
            vm->syn_active[e] = 1;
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
            if (vm_reserve_synapses(vm, (size_t)vm->n_synapses + 1) != 0) {
                return -1;
            }
            int e = vm->n_synapses;
            chemical_init(&vm->synapses[e], delay_d, cond_d, rise_d,
                          decay_d, 0.0, post);
            vm->syn_pre[e] = pre;
            vm->syn_post[e] = post;
            vm->syn_decay_g[e] = exp(-vm->dt_ms / decay_d);
            vm->syn_decay_rise[e] = exp(-vm->dt_ms / rise_d);
            vm->syn_peak[e] = chemical_normalization_peak(&vm->synapses[e]);
            vm->syn_active[e] = 1;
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
            int truth;
            if (vm_pop_truth(vm, &truth) != 0) return -1;
            if (!truth) {
                long target = (long)in->num;
                if (target < 0 || (size_t)target >= len) {
                    return vm_fail(vm, "destino de salto fuera de rango");
                }
                pc = (size_t)target;
                continue;
            }
            break;
        }
        case VM_CALL: {
            long target = (long)in->num;
            if (in->num != (double)target || target < 0 ||
                (size_t)target >= len) {
                return vm_fail(vm, "destino de CALL fuera de rango");
            }
            if (vm->call_depth >= VM_CALL_MAX_DEPTH) {
                return vm_fail(vm, "profundidad de llamadas excedida");
            }
            vm->call_stack[vm->call_depth].return_pc = (long)(pc + 1);
            vm->call_depth++;
            pc = (size_t)target;
            continue;
        }
        case VM_RETURN:
            if (vm->call_depth <= 0) {
                return vm_fail(vm, "RETURN sin CALL");
            }
            vm->call_depth--;
            pc = (size_t)vm->call_stack[vm->call_depth].return_pc;
            continue;
        case VM_LOOP: {
            long target = (long)in->num;
            if (in->num != (double)target || target < 0 ||
                (size_t)target >= len) {
                return vm_fail(vm, "destino de LOOP fuera de rango");
            }
            if (vm->sp <= 0) return vm_fail(vm, "stack underflow");
            if (vm_is_text(vm->stack[vm->sp - 1]) ||
                vm_top_has_collection(vm, 1)) {
                return vm_fail(vm, "LOOP necesita un numero como contador");
            }
            double counter = vm->stack[vm->sp - 1] - 1.0;
            if (counter > 0.0) {
                vm->stack[vm->sp - 1] = counter;
                pc = (size_t)target;
                continue;
            }
            vm->sp--;
            break;
        }
        case VM_LOAD: {
            long slot = (long)in->num;
            if (in->num != (double)slot || slot < 0 ||
                slot >= VM_LOCALS_PER_FRAME) {
                return vm_fail(vm, "slot local fuera de rango");
            }
            int eff = vm->call_depth * VM_LOCALS_PER_FRAME + (int)slot;
            if (vm_push_value(vm, vm->locals[eff]) != 0) return -1;
            break;
        }
        case VM_STORE: {
            long slot = (long)in->num;
            if (in->num != (double)slot || slot < 0 ||
                slot >= VM_LOCALS_PER_FRAME) {
                return vm_fail(vm, "slot local fuera de rango");
            }
            if (vm_pop_value(vm, &a) != 0) return -1;
            int eff = vm->call_depth * VM_LOCALS_PER_FRAME + (int)slot;
            vm->locals[eff] = a;
            break;
        }
        case VM_MEM_FORGET_ID: {
            if (vm_pop(vm, &a) != 0) return -1;
            sqlite3_stmt *stmt = NULL;
            int rc = sqlite3_prepare_v2(vm->db,
                "DELETE FROM engrams WHERE id=?1;", -1, &stmt, NULL);
            if (rc != VM_SQLITE_OK || stmt == NULL) {
                return vm_fail(vm, "sqlite: prepare FORGET_ID");
            }
            sqlite3_bind_double(stmt, 1, a);
            rc = sqlite3_step(stmt);
            long deleted = (long)sqlite3_changes(vm->db);
            sqlite3_finalize(stmt);
            if (rc != VM_SQLITE_DONE) {
                return vm_fail(vm, "sqlite: FORGET_ID");
            }
            vm_exec_quiet(vm->db,
                "DELETE FROM engram_vec WHERE rowid NOT IN"
                " (SELECT id FROM engrams);");
            if (vm_audit(vm, 0, deleted) != 0) return -1;
            if (vm_push(vm, (double)deleted) != 0) return -1;
            break;
        }
        case VM_MEM_LIST: {
            const char *text = in->text;
            if (text == NULL && vm_pop_text(vm, &text, NULL) != 0) return -1;
            long k = (long)in->num;
            if (k <= 0 || k > 10000) {
                return vm_fail(vm, "MEM_LIST con limite invalido");
            }
            double *scores = (double *)malloc((size_t)k * sizeof(double));
            if (scores == NULL) return vm_fail(vm, "sin memoria en LIST");
            long found = vm_find_literal(vm, text, k, scores, NULL);
            for (long i = 0; i < found; ++i) printf("%g\n", scores[i]);
            free(scores);
            if (found < 0) return -1;
            if (vm_push(vm, (double)found) != 0) return -1;
            break;
        }
        case VM_SNAPSHOT_SAVE:
            if (in->text == NULL) return vm_fail(vm, "SNAPSHOT_SAVE sin nombre");
            if (vm_snapshot_save(vm, in->text) != 0) return -1;
            break;
        case VM_SNAPSHOT_LOAD:
            if (in->text == NULL) return vm_fail(vm, "SNAPSHOT_LOAD sin nombre");
            if (vm_snapshot_load(vm, in->text) != 0) return -1;
            break;
        case VM_SESSION_OPEN:
            if (in->text == NULL) return vm_fail(vm, "SESSION_OPEN sin cuerpo");
            if (vm_session_open(vm, in->text) != 0) return -1;
            break;
        case VM_SESSION_CLOSE:
            if (vm_session_close(vm) != 0) return -1;
            break;
        case VM_TX_BEGIN:
            if (vm->in_tx) return vm_fail(vm, "TX_BEGIN anidado");
            if (vm_exec_sql(vm, "BEGIN;") != 0) return -1;
            vm->in_tx = 1;
            break;
        case VM_TX_COMMIT: {
            if (!vm->in_tx) return vm_fail(vm, "TX_COMMIT sin transaccion");
            if (vm->session_id != 0) {
                /* Optimista: solo avanza la version si sigue siendo la
                 * leida al abrir; si otro proceso commiteo antes, abortar. */
                sqlite3_stmt *stmt = NULL;
                int rc = sqlite3_prepare_v2(vm->db,
                    "UPDATE brains SET version=version+1,"
                    " actualizado_en=?3 WHERE id=?1 AND version=?2;",
                    -1, &stmt, NULL);
                if (rc != VM_SQLITE_OK || stmt == NULL) {
                    return vm_fail(vm, "sqlite: prepare version");
                }
                sqlite3_bind_text(stmt, 1, vm->session_brain, -1,
                                  VM_SQLITE_TRANSIENT);
                sqlite3_bind_double(stmt, 2, (double)vm->session_version);
                {
                    char tbuf[64];
                    vm_now_text(tbuf, sizeof(tbuf));
                    sqlite3_bind_text(stmt, 3, tbuf, -1,
                                      VM_SQLITE_TRANSIENT);
                }
                rc = sqlite3_step(stmt);
                long changed = (long)sqlite3_changes(vm->db);
                sqlite3_finalize(stmt);
                if (rc != VM_SQLITE_DONE) {
                    return vm_fail(vm, "sqlite: version");
                }
                if (changed == 0) {
                    vm_exec_sql(vm, "ROLLBACK;");
                    vm->in_tx = 0;
                    return vm_fail(vm, "conflicto de version optimista");
                }
                vm->session_version++;
            }
            if (vm_exec_sql(vm, "COMMIT;") != 0) return -1;
            vm->in_tx = 0;
            break;
        }
        case VM_TX_ROLLBACK:
            if (!vm->in_tx) return vm_fail(vm, "TX_ROLLBACK sin transaccion");
            if (vm_exec_sql(vm, "ROLLBACK;") != 0) return -1;
            vm->in_tx = 0;
            break;
        case VM_NEW_NEURON_PARAMS: {
            double rm_d;
            double vreset_d;
            double vthresh_d;
            double vrest_d;
            double tau_d;
            double i_ext;
            if (vm_pop(vm, &rm_d) != 0 || vm_pop(vm, &vreset_d) != 0 ||
                vm_pop(vm, &vthresh_d) != 0 || vm_pop(vm, &vrest_d) != 0 ||
                vm_pop(vm, &tau_d) != 0 || vm_pop(vm, &i_ext) != 0) {
                return -1;
            }
            if (tau_d <= 0.0 || rm_d <= 0.0) {
                return vm_fail(vm, "NEW_NEURON_PARAMS con tau/r no positivos");
            }
            if (vm_reserve_neurons(vm, (size_t)vm->n_neurons + 1) != 0) {
                return -1;
            }
            int idx = vm->n_neurons;
            lif_init(&vm->neurons[idx], tau_d, vrest_d, vthresh_d, vreset_d, rm_d);
            vm->neurons[idx].i_ext = i_ext;
            vm_reset_neuron_slot(vm, idx, 0, i_ext, 0.0, vthresh_d);
            if (vm_push(vm, (double)idx) != 0) return -1;
            vm->n_neurons++;
            break;
        }
        case VM_NEW_NEURON_IZH: {
            double i_ext;
            double d_d;
            double c_d;
            double b_d;
            double a_d;
            double v0_d;
            if (vm_pop(vm, &i_ext) != 0 || vm_pop(vm, &d_d) != 0 ||
                vm_pop(vm, &c_d) != 0 || vm_pop(vm, &b_d) != 0 ||
                vm_pop(vm, &a_d) != 0 || vm_pop(vm, &v0_d) != 0) {
                return -1;
            }
            if (vm_reserve_neurons(vm, (size_t)vm->n_neurons + 1) != 0) {
                return -1;
            }
            int idx = vm->n_neurons;
            izh_init(&vm->izh_neurons[idx], a_d, b_d, c_d, d_d);
            vm->izh_neurons[idx].v = v0_d;
            vm->izh_neurons[idx].u = b_d * v0_d;
            vm->izh_neurons[idx].i_ext = i_ext;
            lif_init(&vm->neurons[idx], 20.0, -70.0, -55.0, -75.0, 100.0);
            vm->neurons[idx].i_ext = i_ext;
            vm_reset_neuron_slot(vm, idx, 1, i_ext, 0.0, -55.0);
            if (vm_push(vm, (double)idx) != 0) return -1;
            vm->n_neurons++;
            break;
        }
        case VM_NEW_SYNAPSE_BASIC: {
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
                return vm_fail(vm, "NEW_SYNAPSE_BASIC con valores negativos");
            }
            if (vm_reserve_synapses(vm, (size_t)vm->n_synapses + 1) != 0) {
                return -1;
            }
            int e = vm->n_synapses;
            synapse_init(&vm->basics[e], delay_d, cond_d, 0.0, post);
            vm->syn_is_basic[e] = 1;
            vm->syn_pre[e] = pre;
            vm->syn_post[e] = post;
            vm->syn_active[e] = 1;
            vm->n_synapses++;
            break;
        }
        case VM_RUN_SCRIPT: {
            if (in->text == NULL) return vm_fail(vm, "RUN_SCRIPT sin nombre");
            if (vm->db_path == NULL) {
                return vm_fail(vm, "RUN_SCRIPT sin base de datos de fichero");
            }
            size_t cap = 65536;
            char *buf = (char *)malloc(cap);
            if (buf == NULL) return vm_fail(vm, "sin memoria para sandbox");
            int rc = vm_sandbox_run(vm->db_path, in->text, 5.0, 0, buf, cap);
            fputs(buf, stdout);
            free(buf);
            if (vm_push(vm, (double)rc) != 0) return -1;
            break;
        }
        case VM_NEW_SYNAPSE_BASIC_REV: {
            double rev_d;
            double delay_d;
            double cond_d;
            double post_d;
            double pre_d;
            if (vm_pop(vm, &rev_d) != 0 || vm_pop(vm, &delay_d) != 0 ||
                vm_pop(vm, &cond_d) != 0 || vm_pop(vm, &post_d) != 0 ||
                vm_pop(vm, &pre_d) != 0) {
                return -1;
            }
            int pre = (int)pre_d;
            int post = (int)post_d;
            if (pre < 0 || pre >= vm->n_neurons ||
                post < 0 || post >= vm->n_neurons) {
                return vm_fail(vm, "indice de neurona fuera de rango");
            }
            if (delay_d < 0.0 || cond_d < 0.0) {
                return vm_fail(vm, "NEW_SYNAPSE_BASIC_REV con valores negativos");
            }
            if (vm_reserve_synapses(vm, (size_t)vm->n_synapses + 1) != 0) {
                return -1;
            }
            int e = vm->n_synapses;
            synapse_init(&vm->basics[e], delay_d, cond_d, rev_d, post);
            vm->syn_is_basic[e] = 1;
            vm->syn_pre[e] = pre;
            vm->syn_post[e] = post;
            vm->syn_active[e] = 1;
            vm->n_synapses++;
            break;
        }
        case VM_NEW_SYNAPSE_TAUS_REV: {
            double rev_d;
            double decay_d;
            double rise_d;
            double delay_d;
            double cond_d;
            double post_d;
            double pre_d;
            if (vm_pop(vm, &rev_d) != 0 || vm_pop(vm, &decay_d) != 0 ||
                vm_pop(vm, &rise_d) != 0 || vm_pop(vm, &delay_d) != 0 ||
                vm_pop(vm, &cond_d) != 0 || vm_pop(vm, &post_d) != 0 ||
                vm_pop(vm, &pre_d) != 0) {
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
                return vm_fail(vm, "NEW_SYNAPSE_TAUS_REV con valores invalidos");
            }
            if (vm_reserve_synapses(vm, (size_t)vm->n_synapses + 1) != 0) {
                return -1;
            }
            int e = vm->n_synapses;
            chemical_init(&vm->synapses[e], delay_d, cond_d, rise_d,
                          decay_d, rev_d, post);
            vm->syn_is_basic[e] = 0;
            vm->syn_pre[e] = pre;
            vm->syn_post[e] = post;
            vm->syn_decay_g[e] = exp(-vm->dt_ms / decay_d);
            vm->syn_decay_rise[e] = exp(-vm->dt_ms / rise_d);
            vm->syn_peak[e] = chemical_normalization_peak(&vm->synapses[e]);
            vm->syn_active[e] = 1;
            vm->n_synapses++;
            break;
        }
        case VM_NEW_SYNAPSE_GAP: {
            double cond_d;
            double post_d;
            double pre_d;
            if (vm_pop(vm, &cond_d) != 0 || vm_pop(vm, &post_d) != 0 ||
                vm_pop(vm, &pre_d) != 0) {
                return -1;
            }
            int pre = (int)pre_d;
            int post = (int)post_d;
            if (pre < 0 || pre >= vm->n_neurons ||
                post < 0 || post >= vm->n_neurons) {
                return vm_fail(vm, "indice de neurona fuera de rango");
            }
            if (cond_d < 0.0) {
                return vm_fail(vm, "NEW_SYNAPSE_GAP con conductancia negativa");
            }
            if (vm_reserve_synapses(vm, (size_t)vm->n_synapses + 1) != 0) {
                return -1;
            }
            int e = vm->n_synapses;
            synapse_init(&vm->basics[e], 0.0, cond_d, 0.0, post);
            vm->syn_is_basic[e] = 2;
            vm->syn_pre[e] = pre;
            vm->syn_post[e] = post;
            vm->syn_active[e] = 1;
            vm->n_synapses++;
            break;
        }
        case VM_NEW_SYNAPSE_NMDA_REV: {
            double rev_d;
            double decay_d;
            double rise_d;
            double delay_d;
            double cond_d;
            double post_d;
            double pre_d;
            if (vm_pop(vm, &rev_d) != 0 || vm_pop(vm, &decay_d) != 0 ||
                vm_pop(vm, &rise_d) != 0 || vm_pop(vm, &delay_d) != 0 ||
                vm_pop(vm, &cond_d) != 0 || vm_pop(vm, &post_d) != 0 ||
                vm_pop(vm, &pre_d) != 0) {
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
                return vm_fail(vm, "NEW_SYNAPSE_NMDA_REV con valores invalidos");
            }
            if (vm_reserve_synapses(vm, (size_t)vm->n_synapses + 1) != 0) {
                return -1;
            }
            int e = vm->n_synapses;
            chemical_init(&vm->synapses[e], delay_d, cond_d, rise_d,
                          decay_d, rev_d, post);
            vm->synapses[e].nmda = 1;
            vm->syn_is_basic[e] = 0;
            vm->syn_pre[e] = pre;
            vm->syn_post[e] = post;
            vm->syn_decay_g[e] = exp(-vm->dt_ms / decay_d);
            vm->syn_decay_rise[e] = exp(-vm->dt_ms / rise_d);
            vm->syn_peak[e] = chemical_normalization_peak(&vm->synapses[e]);
            vm->syn_active[e] = 1;
            vm->n_synapses++;
            break;
        }
        case VM_SET_DOPAMINE:
            if (vm_pop(vm, &a) != 0) return -1;
            vm->dopamine = a;
            break;
        case VM_SET_DT:
            if (vm_pop(vm, &a) != 0) return -1;
            if (!(a > 0.0)) return vm_fail(vm, "SET_DT con dt no positivo");
            vm->dt_ms = a;
            break;
        case VM_NEW_NEURON_ADEX: {
            double b_d, a_d, tauw_d, delta_d, rm_d, vreset_d, vthresh_d;
            double vrest_d, tau_d, i_ext;
            if (vm_pop(vm, &b_d) != 0 || vm_pop(vm, &a_d) != 0 ||
                vm_pop(vm, &tauw_d) != 0 || vm_pop(vm, &delta_d) != 0 ||
                vm_pop(vm, &rm_d) != 0 || vm_pop(vm, &vreset_d) != 0 ||
                vm_pop(vm, &vthresh_d) != 0 || vm_pop(vm, &vrest_d) != 0 ||
                vm_pop(vm, &tau_d) != 0 || vm_pop(vm, &i_ext) != 0) {
                return -1;
            }
            if (tau_d <= 0.0 || rm_d <= 0.0 || delta_d <= 0.0 ||
                tauw_d < 0.0) {
                return vm_fail(vm, "NEW_NEURON_ADEX con parametros invalidos");
            }
            if (vm_reserve_neurons(vm, (size_t)vm->n_neurons + 1) != 0) {
                return -1;
            }
            int idx = vm->n_neurons;
            adex_init(&vm->adex_neurons[idx], tau_d, vrest_d, vthresh_d,
                      vreset_d, rm_d, delta_d, tauw_d, a_d, b_d);
            vm->adex_neurons[idx].i_ext = i_ext;
            lif_init(&vm->neurons[idx], tau_d, vrest_d, vthresh_d, vreset_d, rm_d);
            vm->neurons[idx].i_ext = i_ext;
            vm_reset_neuron_slot(vm, idx, 2, i_ext, 0.0, vthresh_d);
            if (vm_push(vm, (double)idx) != 0) return -1;
            vm->n_neurons++;
            break;
        }
        case VM_NEW_NEURON_HH: {
            double i_ext;
            if (vm_pop(vm, &i_ext) != 0) return -1;
            if (vm_reserve_neurons(vm, (size_t)vm->n_neurons + 1) != 0) {
                return -1;
            }
            int idx = vm->n_neurons;
            hh_init(&vm->hh_neurons[idx]);
            vm->hh_neurons[idx].i_ext = i_ext;
            lif_init(&vm->neurons[idx], 20.0, -70.0, -55.0, -75.0, 100.0);
            vm->neurons[idx].i_ext = i_ext;
            vm_reset_neuron_slot(vm, idx, 3, i_ext, 0.0, -55.0);
            if (vm_push(vm, (double)idx) != 0) return -1;
            vm->n_neurons++;
            break;
        }
        case VM_NEW_NEURON_MULTI2: {
            double gc_d, rd_d, vrestd_d, taud_d, rm_d, vreset_d, vthresh_d;
            double vrest_d, tau_d, i_dend, i_soma;
            if (vm_pop(vm, &gc_d) != 0 || vm_pop(vm, &rd_d) != 0 ||
                vm_pop(vm, &vrestd_d) != 0 || vm_pop(vm, &taud_d) != 0 ||
                vm_pop(vm, &rm_d) != 0 || vm_pop(vm, &vreset_d) != 0 ||
                vm_pop(vm, &vthresh_d) != 0 || vm_pop(vm, &vrest_d) != 0 ||
                vm_pop(vm, &tau_d) != 0 || vm_pop(vm, &i_dend) != 0 ||
                vm_pop(vm, &i_soma) != 0) {
                return -1;
            }
            if (tau_d <= 0.0 || taud_d <= 0.0 || rm_d <= 0.0 || rd_d <= 0.0 ||
                gc_d < 0.0) {
                return vm_fail(vm, "NEW_NEURON_MULTI2 con parametros invalidos");
            }
            if (vm_reserve_neurons(vm, (size_t)vm->n_neurons + 1) != 0) {
                return -1;
            }
            int idx = vm->n_neurons;
            multi2_init(&vm->multi_neurons[idx], tau_d, vrest_d, vthresh_d,
                        vreset_d, rm_d, taud_d, vrestd_d, rd_d, gc_d);
            vm->multi_neurons[idx].i_soma = i_soma;
            vm->multi_neurons[idx].i_dend = i_dend;
            lif_init(&vm->neurons[idx], tau_d, vrest_d, vthresh_d, vreset_d, rm_d);
            vm->neurons[idx].i_ext = i_soma;
            vm_reset_neuron_slot(vm, idx, 4, i_soma, i_dend, vthresh_d);
            if (vm_push(vm, (double)idx) != 0) return -1;
            vm->n_neurons++;
            break;
        }
        case VM_SET_PLASTICITY: {
            if (vm_pop(vm, &a) != 0) return -1;
            if (a != (double)(int)a || a < 0.0 || a > 3.0) {
                return vm_fail(vm, "SET_PLASTICITY con modo invalido");
            }
            vm->plasticity_mode = (int)a;
            break;
        }
        case VM_SET_HOMEOSTASIS: {
            double tau_d, eta_d, target_d;
            if (vm_pop(vm, &tau_d) != 0 || vm_pop(vm, &eta_d) != 0 ||
                vm_pop(vm, &target_d) != 0) {
                return -1;
            }
            if (target_d < 0.0 || eta_d < 0.0 ||
                (target_d > 0.0 && tau_d <= 0.0)) {
                return vm_fail(vm, "SET_HOMEOSTASIS con valores invalidos");
            }
            vm->homeo_target_hz = target_d;
            vm->homeo_eta = eta_d;
            vm->homeo_tau_ms = tau_d;
            break;
        }
        case VM_SET_PRUNING: {
            double thr_d, period_d;
            if (vm_pop(vm, &thr_d) != 0 || vm_pop(vm, &period_d) != 0) {
                return -1;
            }
            if (thr_d < 0.0 || period_d < 0.0 ||
                period_d != (double)(long)period_d) {
                return vm_fail(vm, "SET_PRUNING con valores invalidos");
            }
            vm->prune_period_steps = (long)period_d;
            vm->prune_w_threshold = thr_d;
            break;
        }
        case VM_EQ:
        case VM_NE:
        case VM_LT:
        case VM_LE:
        case VM_GT:
        case VM_GE:
            if (vm_compare(vm, in->op, &a) != 0 || vm_push(vm, a) != 0) {
                return -1;
            }
            break;
        case VM_AND:
        case VM_OR: {
            int tb;
            int ta;
            if (vm_pop_truth(vm, &tb) != 0 || vm_pop_truth(vm, &ta) != 0) {
                return -1;
            }
            int r = (in->op == VM_AND) ? (ta && tb) : (ta || tb);
            if (vm_push(vm, r ? 1.0 : 0.0) != 0) return -1;
            break;
        }
        case VM_MOD:
        case VM_POW: {
            double b_d, a_d;
            if (vm_pop(vm, &b_d) != 0 || vm_pop(vm, &a_d) != 0) return -1;
            double r;
            if (in->op == VM_MOD) {
                if (b_d == 0.0) return vm_fail(vm, "MOD por cero");
                r = fmod(a_d, b_d);
            } else {
                r = pow(a_d, b_d);
            }
            if (vm_push(vm, r) != 0) return -1;
            break;
        }
        case VM_NEG:
            if (vm_pop(vm, &a) != 0) return -1;
            if (vm_push(vm, -a) != 0) return -1;
            break;
        case VM_NOT: {
            int truth;
            if (vm_pop_truth(vm, &truth) != 0) return -1;
            if (vm_push(vm, truth ? 0.0 : 1.0) != 0) return -1;
            break;
        }
        case VM_BUILD_VECTOR: {
            long n = (long)in->num;
            double list;
            if (in->num != (double)n || n < 0 || n > vm->sp) {
                return vm_fail(vm, "BUILD_VECTOR con tamano invalido");
            }
            VmCollection *coll = vm_new_collection(vm, 0, (size_t)n, &list);
            if (coll == NULL) return -1;
            vm->sp -= (int)n;
            if (n > 0) {
                memcpy(coll->vals, vm->stack + vm->sp,
                       (size_t)n * sizeof(double));
            }
            coll->len = (size_t)n;
            if (vm_push_value(vm, list) != 0) return -1;
            break;
        }
        case VM_BUILD_DICT: {
            long pairs = (long)in->num;
            double dict;
            if (in->num != (double)pairs || pairs < 0 || pairs > vm->sp / 2) {
                return vm_fail(vm, "BUILD_DICT con tamano invalido");
            }
            VmCollection *coll = vm_new_collection(vm, 1, (size_t)pairs,
                                                   &dict);
            if (coll == NULL) return -1;
            vm->sp -= (int)pairs * 2;
            /* En orden original; clave repetida: gana la ultima. */
            for (long i = 0; i < pairs; ++i) {
                const double *pair = vm->stack + vm->sp + i * 2;
                if (vm_dict_set(vm, coll, pair[0], pair[1]) != 0) return -1;
            }
            if (vm_push_value(vm, dict) != 0) return -1;
            break;
        }
        case VM_INDEX:
            if (vm_index(vm) != 0) return -1;
            break;
        case VM_SET_INDEX:
            if (vm_set_index(vm) != 0) return -1;
            break;
        case VM_COLLECTION_LEN: {
            if (vm_pop_value(vm, &a) != 0) return -1;
            const VmCollection *coll = vm_collection_of(vm, a);
            if (coll == NULL) {
                return vm_fail(vm, "COLLECTION_LEN con coleccion invalida");
            }
            if (vm_push(vm, (double)coll->len) != 0) return -1;
            break;
        }
        case VM_STORE_GLOBAL: {
            if (in->text == NULL) {
                return vm_fail(vm, "STORE_GLOBAL sin nombre");
            }
            if (vm_pop_value(vm, &a) != 0) return -1;
            if (vm_set_global(vm, in->text, a) != 0) {
                return vm_fail(vm, "sin espacio para globales");
            }
            break;
        }
        case VM_LOAD_GLOBAL: {
            if (in->text == NULL) {
                return vm_fail(vm, "LOAD_GLOBAL sin nombre");
            }
            int idx = vm_find_global(vm, in->text);
            if (idx < 0) return vm_fail(vm, "variable no definida");
            if (vm_push_value(vm, vm->global_values[idx]) != 0) return -1;
            break;
        }
        case VM_VOLTAGE: {
            double idx_d;
            if (vm_pop(vm, &idx_d) != 0) return -1;
            int idx = (int)idx_d;
            if (idx_d != (double)idx || idx < 0 || idx >= vm->n_neurons) {
                return vm_fail(vm, "indice de neurona fuera de rango");
            }
            if (vm_push(vm, vm_neuron_v(vm, idx)) != 0) return -1;
            break;
        }
        case VM_RECORD_TICK: {
            double idx_d, steps_d;
            if (vm_pop(vm, &idx_d) != 0 || vm_pop(vm, &steps_d) != 0) {
                return -1;
            }
            int idx = (int)idx_d;
            long steps = (long)steps_d;
            if (idx_d != (double)idx || idx < 0 || idx >= vm->n_neurons ||
                steps_d != (double)steps || steps < 0) {
                return vm_fail(vm, "RECORD_TICK con argumentos invalidos");
            }
            printf("time_ms,v_mv\n");
            if (vm_do_tick(vm, steps, idx) != 0) return -1;
            break;
        }
        case VM_READ_LAYER: {
            double idx_d;
            if (vm_pop(vm, &idx_d) != 0) return -1;
            int idx = (int)idx_d;
            if (idx_d != (double)idx || idx < 0 || idx >= vm->n_neurons) {
                return vm_fail(vm, "indice de neurona fuera de rango");
            }
            long count = 0;
            for (int i = 0; i < vm->n_neurons; ++i) {
                if (vm->neuron_kind[i] == vm->neuron_kind[idx]) count++;
            }
            if (vm_push(vm, (double)count) != 0) return -1;
            break;
        }
        case VM_SET_PARAM: {
            double value, param_d, idx_d;
            if (vm_pop(vm, &value) != 0 || vm_pop(vm, &param_d) != 0 ||
                vm_pop(vm, &idx_d) != 0) {
                return -1;
            }
            int idx = (int)idx_d;
            int param = (int)param_d;
            if (idx_d != (double)idx || param_d != (double)param ||
                idx < 0 || idx >= vm->n_neurons || param < 0 || param > 3) {
                return vm_fail(vm, "SET_PARAM con argumentos invalidos");
            }
            int kind = vm->neuron_kind[idx];
            int ok = 1;
            switch (param) {
            case 0: /* i_ext: fija la corriente base */
                vm->base_ext[idx] = value;
                switch (kind) {
                case 1: vm->izh_neurons[idx].i_ext = value; break;
                case 2: vm->adex_neurons[idx].i_ext = value; break;
                case 3: vm->hh_neurons[idx].i_ext = value; break;
                case 4: vm->multi_neurons[idx].i_soma = value; break;
                default: vm->neurons[idx].i_ext = value; break;
                }
                break;
            case 1: /* v_thresh (LIF/AdEx/Multi2) */
                if (kind == 1 || kind == 3) {
                    ok = 0;
                } else {
                    vm->base_thresh[idx] = value;
                    if (kind == 2) {
                        vm->adex_neurons[idx].v_thresh = value;
                    } else if (kind == 4) {
                        vm->multi_neurons[idx].v_thresh = value;
                    } else {
                        vm->neurons[idx].v_thresh = value;
                    }
                }
                break;
            case 2: /* tau_m (LIF/AdEx/Multi2), > 0 */
                if (value <= 0.0 || kind == 1 || kind == 3) {
                    ok = 0;
                } else if (kind == 2) {
                    vm->adex_neurons[idx].tau_m = value;
                } else if (kind == 4) {
                    vm->multi_neurons[idx].tau_m = value;
                } else {
                    vm->neurons[idx].tau_m = value;
                }
                break;
            default: /* 3: i_dend (solo Multi2) */
                if (kind != 4) {
                    ok = 0;
                } else {
                    vm->base_dend_ext[idx] = value;
                    vm->multi_neurons[idx].i_dend = value;
                }
                break;
            }
            if (!ok) {
                return vm_fail(vm, "SET_PARAM no soportado para este modelo");
            }
            if (vm_push(vm, 1.0) != 0) return -1;
            break;
        }
        case VM_INPUT: {
            size_t line_len = 0;
            char *line = vm_read_line(vm, "INPUT sin datos (EOF)", &line_len);
            if (line == NULL) return -1;
            char *end = NULL;
            double v = strtod(line, &end);
            int numeric = (end != line);
            free(line);
            if (!numeric) {
                return vm_fail(vm, "INPUT no numerico");
            }
            if (vm_push(vm, v) != 0) return -1;
            break;
        }
        case VM_INPUT_TEXT: {
            size_t line_len = 0;
            char *line = vm_read_line(vm, "no queda entrada que leer (EOF)",
                                      &line_len);
            if (line == NULL) return -1;
            if (vm_push_text_owned(vm, line, line_len) != 0) return -1;
            break;
        }
        case VM_INPUT_READY: {
            fflush(stdout);
            int c = getc(stdin);
            if (c != EOF) ungetc(c, stdin);
            if (vm_push(vm, c != EOF ? 1.0 : 0.0) != 0) return -1;
            break;
        }
        case VM_ACT: {
            double value, idx_d;
            if (vm_pop(vm, &value) != 0 || vm_pop(vm, &idx_d) != 0) {
                return -1;
            }
            int idx = (int)idx_d;
            if (idx_d != (double)idx || idx < 0 || idx >= vm->n_neurons) {
                return vm_fail(vm, "indice de neurona fuera de rango");
            }
            vm->base_ext[idx] = value;
            switch (vm->neuron_kind[idx]) {
            case 1: vm->izh_neurons[idx].i_ext = value; break;
            case 2: vm->adex_neurons[idx].i_ext = value; break;
            case 3: vm->hh_neurons[idx].i_ext = value; break;
            case 4: vm->multi_neurons[idx].i_soma = value; break;
            default: vm->neurons[idx].i_ext = value; break;
            }
            if (vm_push(vm, 1.0) != 0) return -1;
            break;
        }
        case VM_NATIVE_CALL: {
            /* Operando empaquetado por el ensamblador: idx*10000+argc. */
            long packed = (long)in->num;
            long fn = packed / 10000;
            long argc = packed % 10000;
            if (packed < 0 || argc < 0 || argc > 8) {
                return vm_fail(vm, "NATIVE_CALL con argumentos invalidos");
            }
            if (fn >= 8 && fn <= 13) {
                if (vm_native_text(vm, fn, argc) != 0) return -1;
                break;
            }
            if (fn >= 14 && fn <= 23) {
                if (vm_native_collection(vm, fn, argc) != 0) return -1;
                break;
            }
            if (fn >= 38 && fn <= 41) {
                if (vm_native_stable(vm, fn, argc) != 0) return -1;
                break;
            }
            if (fn == 42) {
                if (vm_native_similar(vm, argc) != 0) return -1;
                break;
            }
            if (fn == 43 || fn == 44) {
                if (vm_native_voice(vm, fn, argc) != 0) return -1;
                break;
            }
            if (fn == 45) {
                if (vm_native_configure_voice(vm, argc) != 0) return -1;
                break;
            }
            if (fn >= 46 && fn <= 50) {
                if (vm_native_memory_source(vm, fn, argc) != 0) return -1;
                break;
            }
            if (fn == 51) {
                if (vm_native_tool(vm, argc) != 0) return -1;
                break;
            }
            if (fn == 52 || fn == 53) {
                if (vm_native_json(vm, fn, argc) != 0) return -1;
                break;
            }
            if (fn >= 32 && fn <= 37) {
                if (vm_native_growth(vm, fn, argc) != 0) return -1;
                break;
            }
            if (fn >= 24 && fn <= 31) {
                if (vm_native_network(vm, fn, argc) != 0) return -1;
                break;
            }
            double args[8];
            for (long i = argc - 1; i >= 0; --i) {
                if (vm_pop(vm, &args[i]) != 0) return -1;
            }
            double r;
            switch (fn) {
            case 0:
                if (argc != 1) return vm_fail(vm, "sin espera 1 argumento");
                r = sin(args[0]);
                break;
            case 1:
                if (argc != 1) return vm_fail(vm, "cos espera 1 argumento");
                r = cos(args[0]);
                break;
            case 2:
                if (argc != 1) return vm_fail(vm, "sqrt espera 1 argumento");
                if (args[0] < 0.0) return vm_fail(vm, "sqrt de negativo");
                r = sqrt(args[0]);
                break;
            case 3:
                if (argc != 1) return vm_fail(vm, "exp espera 1 argumento");
                r = exp(args[0]);
                break;
            case 4:
                if (argc != 1) return vm_fail(vm, "log espera 1 argumento");
                if (args[0] <= 0.0) return vm_fail(vm, "log de no positivo");
                r = log(args[0]);
                break;
            case 5:
                if (argc != 1) return vm_fail(vm, "abs espera 1 argumento");
                r = fabs(args[0]);
                break;
            case 6:
                if (argc != 2) return vm_fail(vm, "min espera 2 argumentos");
                r = args[0] < args[1] ? args[0] : args[1];
                break;
            case 7:
                if (argc != 2) return vm_fail(vm, "max espera 2 argumentos");
                r = args[0] > args[1] ? args[0] : args[1];
                break;
            default:
                return vm_fail(vm, "funcion nativa desconocida");
            }
            if (vm_push(vm, r) != 0) return -1;
            break;
        }
        case VM_TRACE:
            vm->trace_enabled = (in->num != 0.0);
            break;
        case VM_BREAK:
            return 0;
        case VM_MEM_LINK: {
            double weight;
            double e2_d;
            double e1_d;
            if (vm_pop(vm, &weight) != 0 || vm_pop(vm, &e2_d) != 0 ||
                vm_pop(vm, &e1_d) != 0) {
                return -1;
            }
            sqlite3_stmt *stmt = NULL;
            int rc = sqlite3_prepare_v2(vm->db,
                "INSERT INTO engram_links(e1, e2, weight) VALUES(?1, ?2, ?3);",
                -1, &stmt, NULL);
            if (rc != VM_SQLITE_OK || stmt == NULL) {
                return vm_fail(vm, "sqlite: prepare LINK");
            }
            sqlite3_bind_double(stmt, 1, e1_d);
            sqlite3_bind_double(stmt, 2, e2_d);
            sqlite3_bind_double(stmt, 3, weight);
            rc = sqlite3_step(stmt);
            sqlite3_finalize(stmt);
            if (rc != VM_SQLITE_DONE) {
                return vm_fail(vm, "sqlite: LINK");
            }
            if (vm_push(vm, 1.0) != 0) return -1;
            break;
        }
        case VM_MEM_RECALL_HYBRID: {
            const char *text = in->text;
            if (text == NULL && vm_pop_text(vm, &text, NULL) != 0) return -1;
            long k = (long)in->num;
            if (k <= 0 || k > 10000) {
                return vm_fail(vm, "MEM_RECALL_HYBRID con limite invalido");
            }
            long found = 0;
            if (vm_mem_recall_hybrid(vm, text, k, &found) != 0) {
                return -1;
            }
            if (vm_push(vm, (double)found) != 0) return -1;
            break;
        }
        case VM_MEM_REPLAY: {
            /* Replay muestreado (§5.5): se refuerza una muestra de los
             * engramas recuperados, ponderada por su nº de recuperaciones
             * y sin reemplazo. Operando opcional = tamaño de la muestra;
             * sin operando, el 10% de los distintos (minimo 1). */
            long requested = (long)in->num;
            if (in->num != 0.0 &&
                (in->num != (double)requested || requested <= 0 ||
                 requested > 10000)) {
                return vm_fail(vm, "MEM_REPLAY con limite invalido");
            }
            sqlite3_stmt *stmt = NULL;
            int rc = sqlite3_prepare_v2(vm->db,
                "SELECT CAST(j.value AS INTEGER), COUNT(*) FROM recalls r,"
                " json_each(r.elegidos_json) j"
                " GROUP BY CAST(j.value AS INTEGER)"
                " ORDER BY CAST(j.value AS INTEGER);",
                -1, &stmt, NULL);
            if (rc != VM_SQLITE_OK || stmt == NULL) {
                return vm_fail(vm, "sqlite: prepare REPLAY");
            }
            long long *ids = NULL;
            double *weights = NULL;
            size_t n_ids = 0;
            size_t cap_ids = 0;
            rc = sqlite3_step(stmt);
            while (rc == VM_SQLITE_ROW) {
                if (n_ids == cap_ids) {
                    size_t new_cap = (cap_ids == 0) ? 16 : cap_ids * 2;
                    long long *new_ids = (long long *)realloc(
                        ids, new_cap * sizeof(long long));
                    double *new_w = (double *)realloc(
                        weights, new_cap * sizeof(double));
                    if (new_ids == NULL || new_w == NULL) {
                        free(new_ids != NULL ? new_ids : ids);
                        free(new_w != NULL ? new_w : weights);
                        sqlite3_finalize(stmt);
                        return vm_fail(vm, "sin memoria en REPLAY");
                    }
                    ids = new_ids;
                    weights = new_w;
                    cap_ids = new_cap;
                }
                ids[n_ids] = sqlite3_column_int64(stmt, 0);
                weights[n_ids] = (double)sqlite3_column_int64(stmt, 1);
                n_ids++;
                rc = sqlite3_step(stmt);
            }
            sqlite3_finalize(stmt);

            long cap = 0;
            if (n_ids > 0) {
                cap = (requested > 0)
                    ? (requested < (long)n_ids ? requested : (long)n_ids)
                    : (long)((n_ids + 9) / 10);
                if (cap < 1) cap = 1;
                if (cap > (long)n_ids) cap = (long)n_ids;
            }
            long long *sel_ids = NULL;
            double *sel_w = NULL;
            if (cap > 0) {
                sel_ids = (long long *)malloc((size_t)cap * sizeof(long long));
                sel_w = (double *)malloc((size_t)cap * sizeof(double));
                if (sel_ids == NULL || sel_w == NULL) {
                    free(sel_ids);
                    free(sel_w);
                    free(ids);
                    free(weights);
                    return vm_fail(vm, "sin memoria en REPLAY");
                }
            }
            double total_w = 0.0;
            for (size_t i = 0; i < n_ids; ++i) total_w += weights[i];
            size_t remaining = n_ids;
            for (long pick = 0; pick < cap && remaining > 0; ++pick) {
                double r = vm_rng_uniform(vm) * total_w;
                size_t chosen = remaining - 1;
                double cum = 0.0;
                for (size_t i = 0; i < remaining; ++i) {
                    cum += weights[i];
                    if (r < cum) { chosen = i; break; }
                }
                sel_ids[pick] = ids[chosen];
                sel_w[pick] = weights[chosen];
                total_w -= weights[chosen];
                remaining--;
                ids[chosen] = ids[remaining];
                weights[chosen] = weights[remaining];
            }
            free(ids);
            free(weights);

            long reinforced = 0;
            if (cap > 0) {
                sqlite3_stmt *upd = NULL;
                rc = sqlite3_prepare_v2(vm->db,
                    "UPDATE engrams SET saliencia=MIN(1.0, saliencia + 0.05 * ?2) "
                    "WHERE id=?1;", -1, &upd, NULL);
                if (rc != VM_SQLITE_OK || upd == NULL) {
                    free(sel_ids);
                    free(sel_w);
                    return vm_fail(vm, "sqlite: prepare REPLAY update");
                }
                for (long i = 0; i < cap; ++i) {
                    sqlite3_bind_double(upd, 1, (double)sel_ids[i]);
                    sqlite3_bind_double(upd, 2, sel_w[i]);
                    rc = sqlite3_step(upd);
                    if (rc != VM_SQLITE_DONE) {
                        sqlite3_finalize(upd);
                        free(sel_ids);
                        free(sel_w);
                        return vm_fail(vm, "sqlite: REPLAY update");
                    }
                    reinforced += (long)sqlite3_changes(vm->db);
                    sqlite3_reset(upd);
                }
                sqlite3_finalize(upd);
            }
            free(sel_ids);
            free(sel_w);
            if (vm_audit2(vm, 0, 0, reinforced) != 0) return -1;
            if (vm_push(vm, (double)reinforced) != 0) return -1;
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
    {"PUSH_TEXT", VM_PUSH_TEXT},
    {"PUSH_NULL", VM_PUSH_NULL},
    {"INPUT_TEXT", VM_INPUT_TEXT},
    {"INPUT_READY", VM_INPUT_READY},
    {"MEM_RECALL_TEXT", VM_MEM_RECALL_TEXT},
    {"MEM_RECALL_SIMILAR", VM_MEM_RECALL_SIMILAR},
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
    {"MEM_FORGET", VM_MEM_FORGET},
    {"MEM_CONSOLIDATE", VM_MEM_CONSOLIDATE},
    {"MEM_FORGET_ID", VM_MEM_FORGET_ID},
    {"MEM_LIST", VM_MEM_LIST},
    {"SNAPSHOT_SAVE", VM_SNAPSHOT_SAVE},
    {"SNAPSHOT_LOAD", VM_SNAPSHOT_LOAD},
    {"SESSION_OPEN", VM_SESSION_OPEN},
    {"SESSION_CLOSE", VM_SESSION_CLOSE},
    {"TX_BEGIN", VM_TX_BEGIN},
    {"TX_COMMIT", VM_TX_COMMIT},
    {"TX_ROLLBACK", VM_TX_ROLLBACK},
    {"NEW_NEURON_PARAMS", VM_NEW_NEURON_PARAMS},
    {"NEW_NEURON_IZH", VM_NEW_NEURON_IZH},
    {"NEW_SYNAPSE_BASIC", VM_NEW_SYNAPSE_BASIC},
    {"RUN_SCRIPT", VM_RUN_SCRIPT},
    {"MEM_LINK", VM_MEM_LINK},
    {"MEM_RECALL_HYBRID", VM_MEM_RECALL_HYBRID},
    {"MEM_REPLAY", VM_MEM_REPLAY},
    {"NEW_SYNAPSE_BASIC_REV", VM_NEW_SYNAPSE_BASIC_REV},
    {"NEW_SYNAPSE_TAUS_REV", VM_NEW_SYNAPSE_TAUS_REV},
    {"NEW_SYNAPSE_GAP", VM_NEW_SYNAPSE_GAP},
    {"NEW_SYNAPSE_NMDA_REV", VM_NEW_SYNAPSE_NMDA_REV},
    {"SET_DOPAMINE", VM_SET_DOPAMINE},
    {"SET_DT", VM_SET_DT},
    {"NEW_NEURON_ADEX", VM_NEW_NEURON_ADEX},
    {"NEW_NEURON_HH", VM_NEW_NEURON_HH},
    {"NEW_NEURON_MULTI2", VM_NEW_NEURON_MULTI2},
    {"SET_PLASTICITY", VM_SET_PLASTICITY},
    {"SET_HOMEOSTASIS", VM_SET_HOMEOSTASIS},
    {"SET_PRUNING", VM_SET_PRUNING},
    {"MOD", VM_MOD},
    {"NEG", VM_NEG},
    {"POW", VM_POW},
    {"EQ", VM_EQ},
    {"NE", VM_NE},
    {"LT", VM_LT},
    {"LE", VM_LE},
    {"GT", VM_GT},
    {"GE", VM_GE},
    {"AND", VM_AND},
    {"OR", VM_OR},
    {"NOT", VM_NOT},
    {"BUILD_VECTOR", VM_BUILD_VECTOR},
    {"BUILD_DICT", VM_BUILD_DICT},
    {"INDEX", VM_INDEX},
    {"SET_INDEX", VM_SET_INDEX},
    {"COLLECTION_LEN", VM_COLLECTION_LEN},
    {"STORE_GLOBAL", VM_STORE_GLOBAL},
    {"LOAD_GLOBAL", VM_LOAD_GLOBAL},
    {"VOLTAGE", VM_VOLTAGE},
    {"RECORD_TICK", VM_RECORD_TICK},
    {"CALL", VM_CALL},
    {"RETURN", VM_RETURN},
    {"LOOP", VM_LOOP},
    {"LOAD", VM_LOAD},
    {"STORE", VM_STORE},
    {"READ_LAYER", VM_READ_LAYER},
    {"SET_PARAM", VM_SET_PARAM},
    {"INPUT", VM_INPUT},
    {"ACT", VM_ACT},
    {"NATIVE_CALL", VM_NATIVE_CALL},
    {"TRACE", VM_TRACE},
    {"BREAK", VM_BREAK},
};

static int vm_takes_stack_text(int op)
{
    return op == VM_MEM_STORE || op == VM_MEM_RECALL || op == VM_MEM_LIST ||
           op == VM_MEM_RECALL_HYBRID || op == VM_MEM_RECALL_TEXT ||
           op == VM_MEM_RECALL_SIMILAR;
}

/* Cadena entre comillas con escapes \n \t \r \" \\ y nada detras.
 * Devuelve memoria de malloc, o NULL si esta mal formada. */
static char *vm_unescape(const char *arg)
{
    if (*arg != '"') return NULL;
    char *out = (char *)malloc(strlen(arg) + 1);
    if (out == NULL) return NULL;
    size_t len = 0;
    const char *p = arg + 1;
    while (*p != '\0' && *p != '"') {
        char c = *p++;
        if (c == '\\') {
            switch (*p++) {
            case 'n': c = '\n'; break;
            case 't': c = '\t'; break;
            case 'r': c = '\r'; break;
            case '"': c = '"'; break;
            case '\\': c = '\\'; break;
            default:
                free(out);
                return NULL;
            }
        }
        out[len++] = c;
    }
    if (*p != '"' || p[1] != '\0') {
        free(out);
        return NULL;
    }
    out[len] = '\0';
    return out;
}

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
    char *src_file = NULL; /* modulo de la linea en curso, hasta guardarla */
    while (line != NULL && !failed) {
        /* Comentario: recortar desde el primer '#' fuera de comillas. */
        char *hash = NULL;
        int quoted = 0;
        /* Solo PUSH_TEXT tiene escapes; en el resto la barra es literal. */
        int escapes = strncmp(line + strspn(line, " \t"), "PUSH_TEXT", 9) == 0;
        for (char *c = line; *c != '\0' && hash == NULL; ++c) {
            if (escapes && quoted && *c == '\\' && c[1] != '\0') {
                ++c;
                continue;
            }
            if (*c == '"') quoted = !quoted;
            if (*c == '#' && !quoted) hash = c;
        }
        int src_line = 0;
        int src_column = 0;
        if (hash != NULL) {
            /* #@linea:columna, o #@linea:columna@modulo.soma si la
             * instruccion viene de un fichero importado */
            int used = 0;
            if (sscanf(hash, "#@%d:%d%n", &src_line, &src_column, &used) != 2) {
                src_line = 0;
                src_column = 0;
            } else if (hash[used] == '@' && hash[used + 1] != '\0') {
                const char *name = hash + used + 1;
                size_t nl = strcspn(name, " \t\r\n");
                src_file = (char *)malloc(nl + 1);
                if (src_file == NULL) { failed = 1; break; }
                memcpy(src_file, name, nl);
                src_file[nl] = '\0';
            }
            *hash = '\0';
        }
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
            instr.line = src_line;
            instr.column = src_column;
            instr.file = NULL; /* src_file pasa al guardar la instruccion */
            if (op_found == VM_PUSH_TEXT) {
                instr.text = vm_unescape(arg);
                if (instr.text == NULL) { failed = 1; break; }
            } else if (vm_takes_stack_text(op_found) && *arg != '"') {
                /* Sin cadena: el texto vendra de la pila. El operando
                 * numerico (tipo o limite) es opcional, pero no basura. */
                char *end = NULL;
                instr.num = strtod(arg, &end);
                if (*end != '\0') { failed = 1; break; }
            } else if (op_found == VM_MEM_LIST ||
                       op_found == VM_MEM_RECALL_HYBRID) {
                /* MEM_LIST / MEM_RECALL_HYBRID "texto" k */
                if (*arg != '"') { failed = 1; break; }
                const char *closeq = strchr(arg + 1, '"');
                if (closeq == NULL) { failed = 1; break; }
                size_t tlen = (size_t)(closeq - (arg + 1));
                char *t = (char *)malloc(tlen + 1);
                if (t == NULL) { failed = 1; break; }
                memcpy(t, arg + 1, tlen);
                t[tlen] = '\0';
                instr.text = t;
                const char *rest = closeq + 1;
                instr.num = strtod(rest, NULL);
            } else if (op_found == VM_MEM_REPLAY) {
                /* Operando opcional: tamano de la muestra (0 = defecto). */
                if (*arg != '\0') instr.num = strtod(arg, NULL);
            } else if (op_found == VM_NATIVE_CALL) {
                /* "NATIVE_CALL idx argc": se empaqueta idx*10000+argc. */
                char *end1 = NULL;
                char *end2 = NULL;
                long fn = strtol(arg, &end1, 10);
                long na = (end1 != arg) ? strtol(end1, &end2, 10) : 0;
                if (end1 == arg || end2 == end1) { failed = 1; break; }
                instr.num = (double)(fn * 10000 + na);
            } else if (op_found == VM_PUSH_CONST || op_found == VM_JUMP ||
                op_found == VM_JUMP_IF_FALSE ||
                op_found == VM_BUILD_VECTOR || op_found == VM_BUILD_DICT ||
                op_found == VM_CALL || op_found == VM_LOOP ||
                op_found == VM_LOAD || op_found == VM_STORE ||
                op_found == VM_TRACE) {
                if (*arg == '\0') { failed = 1; break; }
                instr.num = strtod(arg, NULL);
            } else if (op_found == VM_MEM_STORE || op_found == VM_MEM_RECALL ||
                       op_found == VM_MEM_RECALL_TEXT ||
                       op_found == VM_MEM_RECALL_SIMILAR ||
                       op_found == VM_SNAPSHOT_SAVE ||
                       op_found == VM_SNAPSHOT_LOAD ||
                       op_found == VM_SESSION_OPEN ||
                       op_found == VM_RUN_SCRIPT ||
                       op_found == VM_STORE_GLOBAL ||
                       op_found == VM_LOAD_GLOBAL) {
                if (*arg != '"') { failed = 1; break; }
                const char *closeq = strchr(arg + 1, '"');
                if (closeq == NULL) { failed = 1; break; }
                size_t tlen = (size_t)(closeq - (arg + 1));
                char *t = (char *)malloc(tlen + 1);
                if (t == NULL) { failed = 1; break; }
                memcpy(t, arg + 1, tlen);
                t[tlen] = '\0';
                instr.text = t;
                if (op_found == VM_MEM_STORE) {
                    /* Tipo opcional tras la cadena: MEM_STORE "txt" 2 */
                    instr.num = strtod(closeq + 1, NULL);
                }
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
            instr.file = src_file;
            src_file = NULL;
            (*out_code)[(*out_len)++] = instr;
        }
        free(src_file); /* linea sin instruccion, o un fallo */
        src_file = NULL;
        line = strtok_r(NULL, "\n", &save);
    }
    free(copy);
    free(src_file);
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
        free((void *)code[i].file);
    }
    free(code);
}
