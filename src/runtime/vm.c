#define _POSIX_C_SOURCE 200809L /* strtok_r con -std=c11 estricto */

#include "vm.h"

#include "neuron.h"
#include "synapse.h"

#include <ctype.h>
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

#define VM_MAX_NEURONS 1024
#define VM_MAX_SYNAPSES 4096
#define VM_STACK_MAX 256
#define VM_DT_MS 0.1
#define VM_MAX_COLLECTIONS 64
#define VM_MAX_COLLECTION_ELEMS 4096
#define VM_MAX_GLOBALS 128
/* Textos: limite por texto y total vivo (tras recolectar). */
#define VM_MAX_TEXT_LEN ((size_t)1 << 20)
#define VM_MAX_TEXT_BYTES ((size_t)64 << 20)
#define VM_TEXT_GC_MIN ((size_t)1 << 20)
#define VM_CALL_MAX_DEPTH 64
#define VM_LOCALS_PER_FRAME 32
/* +1: el marco principal (profundidad 0) tambien tiene locales. */
#define VM_MAX_LOCALS ((VM_CALL_MAX_DEPTH + 1) * VM_LOCALS_PER_FRAME)

/* Coleccion de la VM (§4.7): vector (keys = indices 0..len-1, sin uso)
 * o diccionario (keys numericas -> vals). Los ids de coleccion viajan
 * por la pila como doubles, igual que los indices de neurona. */
typedef struct {
    int kind; /* 0 = vector, 1 = dict */
    double *keys;
    double *vals;
    size_t len;
    size_t cap;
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
    LIF neurons[VM_MAX_NEURONS];
    Izhikevich izh_neurons[VM_MAX_NEURONS];
    AdEx adex_neurons[VM_MAX_NEURONS];
    HodgkinHuxley hh_neurons[VM_MAX_NEURONS];
    Multi2 multi_neurons[VM_MAX_NEURONS];
    int neuron_kind[VM_MAX_NEURONS];
    /* 0 = LIF, 1 = Izhikevich, 2 = AdEx, 3 = Hodgkin-Huxley, 4 = Multi2 */
    double base_ext[VM_MAX_NEURONS]; /* i_ext propia (sin sinapsis) */
    double base_dend_ext[VM_MAX_NEURONS]; /* i_dend propia (solo Multi2) */
    double base_thresh[VM_MAX_NEURONS]; /* v_thresh base (homeostasis) */
    double rate_est[VM_MAX_NEURONS];    /* estimador EMA de tasa (Hz) */
    double thresh_off[VM_MAX_NEURONS];  /* offset homeostatico (mV) */
    double post_act[VM_MAX_NEURONS];    /* actividad post filtrada (BCM) */
    double theta_arr[VM_MAX_NEURONS];   /* umbral deslizante (BCM) */
    long spike_counts[VM_MAX_NEURONS];
    int n_neurons;
    ChemicalSynapse synapses[VM_MAX_SYNAPSES];
    Synapse basics[VM_MAX_SYNAPSES];
    int syn_is_basic[VM_MAX_SYNAPSES];
    int syn_pre[VM_MAX_SYNAPSES];
    int syn_post[VM_MAX_SYNAPSES];
    double syn_decay_g[VM_MAX_SYNAPSES];
    double syn_decay_rise[VM_MAX_SYNAPSES];
    double syn_peak[VM_MAX_SYNAPSES];
    unsigned char syn_active[VM_MAX_SYNAPSES]; /* 0 = podada */
    int n_synapses;
    double i_syn[VM_MAX_NEURONS];
    unsigned char spiked[VM_MAX_NEURONS];
    double last_pre[VM_MAX_NEURONS];
    double last_post[VM_MAX_NEURONS];
    long session_id;
    int session_version;
    char *session_brain;
    char *db_path;
    double dopamine;
    double dt_ms;
    int plasticity_mode; /* 0 pairwise, 1 triplet, 2 BCM */
    double homeo_target_hz;
    double homeo_eta;
    double homeo_tau_ms;
    long prune_period_steps;
    double prune_w_threshold;
    long tick_count; /* pasos desde la creacion (para la poda) */
    unsigned long long replay_rng;
    VmCollection collections[VM_MAX_COLLECTIONS];
    int n_collections;
    char *global_names[VM_MAX_GLOBALS];
    double global_values[VM_MAX_GLOBALS];
    int n_globals;
    int vec0_loaded;
    /* Textos vivos; un valor los referencia por indice (vm_text_value). */
    VmText *texts;
    size_t n_texts;
    size_t cap_texts;
    long free_text;      /* primer hueco libre, -1 si no hay */
    size_t text_bytes;
    size_t text_gc_at;   /* al pasar de aqui se recolecta */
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
};

static int vm_fail(Vm *vm, const char *message)
{
    snprintf(vm->error, sizeof(vm->error), "%s", message);
    return -1;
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
static unsigned long long vm_rng_u64(Vm *vm)
{
    unsigned long long x = vm->replay_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    vm->replay_rng = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static double vm_rng_uniform(Vm *vm)
{
    return (double)(vm_rng_u64(vm) >> 11) * (1.0 / 9007199254740992.0);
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
}

static int vm_collection_reserve(VmCollection *coll, size_t needed)
{
    if (needed <= coll->cap) return 0;
    size_t new_cap = (coll->cap == 0) ? 8 : coll->cap * 2;
    while (new_cap < needed) new_cap *= 2;
    double *new_keys = (double *)realloc(coll->keys,
                                         new_cap * sizeof(double));
    if (new_keys == NULL) return -1;
    coll->keys = new_keys;
    double *new_vals = (double *)realloc(coll->vals,
                                         new_cap * sizeof(double));
    if (new_vals == NULL) return -1;
    coll->vals = new_vals;
    coll->cap = new_cap;
    return 0;
}

/* Devuelve el id de la coleccion nueva o -1 (llena). */
static int vm_collection_new(Vm *vm, int kind)
{
    if (vm->n_collections >= VM_MAX_COLLECTIONS) return -1;
    int id = vm->n_collections++;
    vm->collections[id].kind = kind;
    vm->collections[id].keys = NULL;
    vm->collections[id].vals = NULL;
    vm->collections[id].len = 0;
    vm->collections[id].cap = 0;
    return id;
}

static VmCollection *vm_get_collection(Vm *vm, double id_d)
{
    if (id_d != (double)(int)id_d) return NULL;
    int id = (int)id_d;
    if (id < 0 || id >= vm->n_collections) return NULL;
    return &vm->collections[id];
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
 * vm_normalize_words; la v2 las partia en las letras con tilde) suma +/-1 en un
 * bucket de 64 dims segun FNV-1a, y cada trigrama de caracteres del
 * token suma +/-0.5 (robustez morfologica: gato~gatos). Sin dependencias
 * externas; sigue sin ser semantica de lenguaje natural — es el
 * vectorizador local del prototipo, detras de la misma interfaz que un
 * Embedder externo futuro (§5.3). Las dimensiones no nulas se persisten
 * en engram_dims como indice invertido para la recuperacion en dos
 * etapas (§5.5): candidatos por indice, reordenamiento por score. */
#define VM_EMB_DIM 64
#define VM_EMB_ALGO_VERSION "3"

/* Minusculas en ASCII y en las letras latinas con tilde, dieresis o ene
 * (U+00C0..U+00DE, dos bytes en UTF-8); el resto queda igual. */
static void vm_lowercase(char *text)
{
    for (unsigned char *p = (unsigned char *)text; *p != '\0'; ++p) {
        if (*p >= 'A' && *p <= 'Z') {
            *p = (unsigned char)(*p + 32);
        } else if (*p == 0xC3 && p[1] >= 0x80 && p[1] <= 0x9E &&
                   p[1] != 0x97) { /* 0x97 es el signo de multiplicar */
            p[1] = (unsigned char)(p[1] + 0x20);
            ++p;
        }
    }
}

/* Copia sin distincion de mayusculas (ver vm_lowercase), o NULL. */
static char *vm_fold_case(const char *text)
{
    size_t len = strlen(text);
    char *copy = (char *)malloc(len + 1);
    if (copy == NULL) return NULL;
    memcpy(copy, text, len + 1);
    vm_lowercase(copy);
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

/* Byte que forma parte de una palabra en la salida de vm_normalize_words. */
static int vm_is_word_byte(unsigned char c)
{
    return isalnum(c) || c >= 0x80;
}

/* Copia de `text` para comparar palabras: minusculas, sin tildes ni
 * dieresis (la enye pasa a n, como en el indice FTS5) y con un espacio por
 * cada signo, incluidos los de fuera de ASCII. Fuera del latin basico las
 * letras quedan como estan. Memoria de malloc, o NULL. */
static char *vm_normalize_words(const char *text)
{
    /* U+00C0..U+00DF; U+00E0..U+00FF son sus minusculas. '.' = se copia. */
    static const char base[33] = "aaaaaa.ceeeeiiii.nooooo .uuuuy..";
    static const unsigned char latin_words[] = { /* U+0080..U+00BF */
        0xAA, 0xB2, 0xB3, 0xB5, 0xB9, 0xBA, 0xBC, 0xBD, 0xBE, 0
    };
    char *out = (char *)malloc(strlen(text) + 1);
    if (out == NULL) return NULL;
    size_t n = 0;
    const unsigned char *p = (const unsigned char *)text;
    while (*p != '\0') {
        unsigned char c = *p;
        unsigned char next = p[1];
        if (c < 0x80) {
            out[n++] = isalnum(c) ? (char)tolower(c) : ' ';
            p++;
        } else if (c == 0xC2 && (next & 0xC0) == 0x80) {
            if (strchr((const char *)latin_words, next) != NULL) {
                out[n++] = (char)c;
                out[n++] = (char)next;
            } else {
                out[n++] = ' ';
            }
            p += 2;
        } else if (c == 0xC3 && (next & 0xC0) == 0x80) {
            char plain = base[next & 0x1F];
            if (next == 0xBF) plain = 'y'; /* y con dieresis */
            if (plain == '.') {
                out[n++] = (char)c;
                /* 0x9F es la eszett, sin mayuscula en este bloque. */
                out[n++] = (char)(next < 0x9F ? next + 0x20 : next);
            } else {
                out[n++] = plain;
            }
            p += 2;
        } else if ((c == 0xCC && (next & 0xC0) == 0x80) ||
                   (c == 0xCD && next >= 0x80 && next <= 0xAF)) {
            p += 2; /* tilde suelta (texto descompuesto): no separa */
        } else if ((c == 0xE2 && next >= 0x80 && next <= 0xAF) ||
                   (c == 0xE3 && next == 0x80) ||
                   (c == 0xF0 && next == 0x9F)) {
            out[n++] = ' '; /* comillas, rayas, simbolos y emojis */
            p++;
            while ((*p & 0xC0) == 0x80) p++;
        } else {
            out[n++] = (char)c;
            p++;
        }
    }
    out[n] = '\0';
    return out;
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
    char *words = vm_normalize_words(text);
    if (words == NULL) return 0;
    unsigned long long h = 1469598103934665603ULL;
    int in_token = 0;
    int tok_len = 0;
    unsigned char prev1 = 0;
    unsigned char prev2 = 0;
    for (const unsigned char *p = (const unsigned char *)words; ; ++p) {
        if (vm_is_word_byte(*p)) {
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
    vm->text_gc_at = VM_TEXT_GC_MIN;
    vm->dt_ms = VM_DT_MS;
    vm->homeo_eta = 0.1;
    vm->homeo_tau_ms = 1000.0;
    vm->prune_w_threshold = 0.05;
    vm->replay_rng = 0x9E3779B97F4A7C15ULL;
    const char *path = (db_path != NULL) ? db_path : ":memory:";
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
            " creado_en TEXT NOT NULL DEFAULT '');"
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
            " PRIMARY KEY(brain, pre_idx, post_idx));"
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
            vm_migrate_aplicada_en(vm->db) != 0) {
            sqlite3_close(vm->db);
            free(vm);
            return NULL;
        }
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
            double now = vm->time_ms;
            char sqlbuf[256];
            snprintf(sqlbuf, sizeof(sqlbuf),
                     "INSERT OR IGNORE INTO schema_migrations(version,"
                     " aplicada_en) VALUES(1, %f), (2, %f);", now, now);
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
        sqlite3_close(vm->db);
    }
    for (int i = 0; i < vm->n_collections; ++i) {
        free(vm->collections[i].keys);
        free(vm->collections[i].vals);
    }
    for (int i = 0; i < vm->n_globals; ++i) {
        free(vm->global_names[i]);
    }
    for (size_t i = 0; i < vm->n_texts; ++i) {
        free(vm->texts[i].data);
    }
    free(vm->texts);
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

/* --- Valores de la pila ------------------------------------------------
 * Un valor es un double. Los textos viajan como un NaN con etiqueta propia
 * en los 16 bits altos y el indice en vm->texts en los 32 bajos; ningun
 * calculo produce esa etiqueta y vm_push normaliza los NaN que llegan de
 * fuera (strtod acepta "nan(...)"), asi que no se puede falsificar un texto.
 *
 * vm_pop solo entrega numeros: una operacion numerica que reciba un texto
 * falla con un mensaje claro. Las que aceptan ambos usan vm_pop_value. */
#define VM_TEXT_TAG 0x7FFCULL

static int vm_is_text(double value)
{
    unsigned long long bits;
    memcpy(&bits, &value, sizeof(bits));
    return (bits >> 48) == VM_TEXT_TAG;
}

static double vm_text_value(size_t index)
{
    unsigned long long bits = (VM_TEXT_TAG << 48) | (unsigned long long)index;
    double value;
    memcpy(&value, &bits, sizeof(value));
    return value;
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
    return vm_push_value(vm, vm_is_text(value) ? (double)NAN : value);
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
    return 0;
}

/* El puntero vale hasta la siguiente instruccion (alli puede recolectarse). */
static int vm_pop_text(Vm *vm, const char **out, size_t *out_len)
{
    double value;
    if (vm_pop_value(vm, &value) != 0) return -1;
    if (!vm_is_text(value)) {
        return vm_fail(vm, "se esperaba un texto y se recibio un numero");
    }
    VmText *text = vm_text_of(vm, value);
    if (text == NULL) return vm_fail(vm, "texto no valido");
    *out = text->data;
    if (out_len != NULL) *out_len = text->len;
    return 0;
}

/* Verdad de un valor: 0 y el texto vacio son falsos. */
static int vm_pop_truth(Vm *vm, int *out)
{
    double value;
    if (vm_pop_value(vm, &value) != 0) return -1;
    if (vm_is_text(value)) {
        const VmText *text = vm_text_of(vm, value);
        *out = (text != NULL && text->len > 0);
    } else {
        *out = (value != 0.0);
    }
    return 0;
}

/* Apila un texto y se queda con `data` (de malloc), tambien si falla. */
static int vm_push_text_owned(Vm *vm, char *data, size_t len)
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
    vm->text_bytes += len + 1 + sizeof(VmText);
    /* Si la pila esta llena queda sin referencias: lo libera el recolector. */
    return vm_push_value(vm, vm_text_value(index));
}

static int vm_push_text(Vm *vm, const char *text, size_t len)
{
    char *copy = (char *)malloc(len + 1);
    if (copy != NULL) {
        memcpy(copy, text, len);
        copy[len] = '\0';
    }
    return vm_push_text_owned(vm, copy, len);
}

static void vm_mark_texts(Vm *vm, const double *values, size_t n)
{
    for (size_t i = 0; i < n; ++i) {
        VmText *text = vm_text_of(vm, values[i]);
        if (text != NULL) text->marked = 1;
    }
}

/* Marcado y barrido. Solo se llama entre instrucciones, cuando todo valor
 * vivo esta en la pila, los locales o las globales (las colecciones solo
 * guardan numeros). Los locales de marcos ya cerrados se marcan tambien:
 * retienen algun texto de mas, pero nunca apuntan a uno reciclado. */
static void vm_collect_texts(Vm *vm)
{
    vm_mark_texts(vm, vm->stack, (size_t)vm->sp);
    vm_mark_texts(vm, vm->locals, VM_MAX_LOCALS);
    vm_mark_texts(vm, vm->global_values, (size_t)vm->n_globals);
    for (size_t i = 0; i < vm->n_texts; ++i) {
        VmText *text = &vm->texts[i];
        if (text->data == NULL) continue;
        if (text->marked) {
            text->marked = 0;
            continue;
        }
        vm->text_bytes -= text->len + 1 + sizeof(VmText);
        free(text->data);
        text->data = NULL;
        text->next_free = vm->free_text;
        vm->free_text = (long)i;
    }
    vm->text_gc_at = vm->text_bytes * 2;
    if (vm->text_gc_at < VM_TEXT_GC_MIN) vm->text_gc_at = VM_TEXT_GC_MIN;
    if (vm->text_gc_at > VM_MAX_TEXT_BYTES) {
        vm->text_gc_at = VM_MAX_TEXT_BYTES;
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
        vm_is_text(vm->stack[vm->sp - 1])) {
        return -1;
    }
    *out = vm->stack[vm->sp - 1];
    return 0;
}

static const char *const VM_ENGRAM_TIPOS[6] = {
    "episodica", "semantica", "procedimental",
    "asociativa", "identidad", "emocional"
};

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
        " veces_acceso, creado_en) VALUES(?1, ?2, ?3, ?4, ?5, 0, ?6);",
        -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) {
        return vm_fail(vm, "sqlite: prepare INSERT");
    }
    sqlite3_bind_text(stmt, 1, text, -1, VM_SQLITE_TRANSIENT);
    sqlite3_bind_double(stmt, 2, score);
    sqlite3_bind_text(stmt, 3,
                      vm->session_brain != NULL ? vm->session_brain
                                                : "default",
                      -1, VM_SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 4, tipo, -1, VM_SQLITE_TRANSIENT);
    if (proc != NULL) {
        sqlite3_bind_text(stmt, 5, proc, -1, VM_SQLITE_TRANSIENT);
    } else {
        sqlite3_bind_null(stmt, 5);
    }
    {
        char tbuf[64];
        snprintf(tbuf, sizeof(tbuf), "%.6f", vm->time_ms);
        sqlite3_bind_text(stmt, 6, tbuf, -1, VM_SQLITE_TRANSIENT);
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
        snprintf(tbuf, sizeof(tbuf), "%.6f", vm->time_ms);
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
    snprintf(tbuf, sizeof(tbuf), "%.6f", vm->time_ms);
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
            "SELECT id, saliencia, contenido FROM engrams ORDER BY id DESC;",
            -1, &stmt, NULL) != VM_SQLITE_OK || stmt == NULL) {
        free(folded);
        return vm_fail(vm, "sqlite: prepare SELECT");
    }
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
    snprintf(tbuf, sizeof(tbuf), "%.6f", vm->time_ms);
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
        snprintf(tbuf, sizeof(tbuf), "%.6f", vm->time_ms);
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
        snprintf(tbuf, sizeof(tbuf), "%.6f", vm->time_ms);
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
        snprintf(tbuf, sizeof(tbuf), "%.6f", vm->time_ms);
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
        char *words = vm_normalize_words(query);
        if (words == NULL) return vm_fail(vm, "sin memoria en hibrida");
        /* Cada palabra va entre comillas: asi FTS5 no toma por operador
         * un NOT u OR de la consulta. */
        char tok[64];
        size_t tlen = 0;
        size_t tok_chars = 0;
        int truncated = 0;
        for (const unsigned char *p = (const unsigned char *)words; ; ++p) {
            int is_word = vm_is_word_byte(*p);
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
                "SELECT rowid FROM engrams_fts "
                "WHERE engrams_fts MATCH ?1 ORDER BY rank LIMIT 1000;",
                -1, &stmt, NULL);
            if (rc != VM_SQLITE_OK || stmt == NULL) {
                indexed_ok = 0;
                if (stmt != NULL) sqlite3_finalize(stmt);
            } else {
                sqlite3_bind_text(stmt, 1, match, -1, VM_SQLITE_TRANSIENT);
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
            "SELECT id FROM engrams ORDER BY id;", -1, &stmt, NULL);
        if (rc != VM_SQLITE_OK || stmt == NULL) {
            return vm_fail(vm, "sqlite: prepare hibrida");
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

    /* --- Etapa 2: reordenamiento de candidatos con el score completo  */
    sqlite3_stmt *stmt = NULL;
    int rc = sqlite3_prepare_v2(vm->db,
        "SELECT e.contenido, v.vec FROM engrams e "
        "LEFT JOIN engram_vectors v ON v.engram_id=e.id WHERE e.id=?1;",
        -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) {
        free(cand);
        return vm_fail(vm, "sqlite: prepare hibrida");
    }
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

#define VM_QUERY_WORDS 32
#define VM_SIMILAR_MIN_COS 0.5

typedef struct {
    const char *s;
    size_t len;
} VmWord;

/* Siguiente palabra de un texto normalizado; 0 si no quedan. */
static int vm_next_word(const char **p, VmWord *out)
{
    while (**p != '\0' && !vm_is_word_byte((unsigned char)**p)) ++*p;
    out->s = *p;
    while (vm_is_word_byte((unsigned char)**p)) ++*p;
    out->len = (size_t)(*p - out->s);
    return out->len > 0;
}

/* Palabras (normalizadas) tan comunes que compartirlas no relaciona dos
 * frases: articulos, pronombres, preposiciones, interrogativos, auxiliares. */
static int vm_is_stopword(VmWord w)
{
    static const char list[] =
        " a al algo alguien algun alguna algunas alguno algunos ante aquel"
        " aquella aquellas aquello aquellos aqui asi aun aunque cada como con"
        " contra cual cuales cualquier cuando cuanta cuantas cuanto cuantos"
        " de del desde donde durante e el ella ellas ello ellos en entre era"
        " eran eras eres es esa esas ese eso esos esta estaba estaban estan"
        " estar estas este esto estos estoy fue fueron fui ha habia hace"
        " hacia han has hasta hay he la las le les lo los mas me mi mia mias"
        " mio mios mis mucha muchas mucho muchos muy nada ni no nos nosotros"
        " nuestra nuestras nuestro nuestros o os otra otras otro otros para"
        " pero poco por porque pues que quien quienes se sea ser si sido sin"
        " sobre solo somos son soy su sus suya suyo tal tambien tampoco tan"
        " tanto te tengo ti tiene tienen tienes toda todas todo todos tu tus"
        " tuya tuyo u un una unas uno unos usted ustedes va y ya yo ";
    char key[16];
    if (w.len + 3 > sizeof(key)) return 0;
    key[0] = ' ';
    memcpy(key + 1, w.s, w.len);
    key[w.len + 1] = ' ';
    key[w.len + 2] = '\0';
    return strstr(list, key) != NULL;
}

/* Parecido entre dos palabras: 1 iguales, 0.9 singular y plural, 0.7 misma
 * raiz aparente (4 letras comunes y terminaciones de hasta 2), 0 si nada.
 * Las que llevan cifras solo se parecen a si mismas. */
static double vm_word_match(VmWord a, VmWord b)
{
    if (a.len > b.len) {
        VmWord t = a;
        a = b;
        b = t;
    }
    size_t common = 0;
    size_t letters = 0;
    while (common < a.len && a.s[common] == b.s[common]) {
        if (((unsigned char)a.s[common] & 0xC0) != 0x80) letters++;
        common++;
    }
    if (common == a.len && a.len == b.len) return 1.0;
    if (letters < 3) return 0.0;
    for (size_t i = 0; i < b.len; ++i) {
        if (isdigit((unsigned char)b.s[i]) ||
            (i < a.len && isdigit((unsigned char)a.s[i]))) return 0.0;
    }
    size_t rest = b.len - common;
    if (common == a.len && b.s[b.len - 1] == 's' &&
        (rest == 1 || (rest == 2 && b.s[common] == 'e'))) {
        return 0.9;
    }
    return (letters >= 4 && rest <= 2) ? 0.7 : 0.0;
}

/* Palabras distintas de la consulta que cuentan: las que tienen contenido
 * o, si no hay ninguna ("quien soy"), todas. */
static size_t vm_query_words(const char *normalized, VmWord *out)
{
    for (int keep_common = 0; keep_common <= 1; ++keep_common) {
        size_t n = 0;
        const char *p = normalized;
        VmWord w;
        while (n < VM_QUERY_WORDS && vm_next_word(&p, &w)) {
            if (!keep_common && vm_is_stopword(w)) continue;
            size_t i = 0;
            while (i < n && (out[i].len != w.len ||
                             memcmp(out[i].s, w.s, w.len) != 0)) {
                i++;
            }
            if (i == n) out[n++] = w;
        }
        if (n > 0) return n;
    }
    return 0;
}

/* Consulta FTS5 con todo lo que vm_word_match puede dar por parecido (y
 * algo mas: despues se comprueba). Memoria de malloc, o NULL. */
static char *vm_words_fts_query(const VmWord *words, size_t n)
{
    size_t cap = 1;
    for (size_t i = 0; i < n; ++i) cap += 6 * (words[i].len + 16);
    char *out = (char *)malloc(cap);
    if (out == NULL) return NULL;
    size_t len = 0;
    out[0] = '\0';
    for (size_t i = 0; i < n; ++i) {
        const char *s = words[i].s;
        int wl = (int)words[i].len;
        len += (size_t)snprintf(out + len, cap - len,
                                "%s\"%.*s\" OR \"%.*ss\" OR \"%.*ses\"",
                                (i > 0) ? " OR " : "", wl, s, wl, s, wl, s);
        if (wl > 2 && s[wl - 1] == 's') {
            len += (size_t)snprintf(out + len, cap - len, " OR \"%.*s\"",
                                    wl - 1, s);
            if (wl > 3 && s[wl - 2] == 'e') {
                len += (size_t)snprintf(out + len, cap - len,
                                        " OR \"%.*s\"", wl - 2, s);
            }
        }
        /* Raiz: lo comun tiene al menos 4 letras y deja fuera hasta 2. */
        int letters = 0;
        int stem = 0;
        while (stem < wl && (letters < 4 || stem < wl - 2 ||
                             ((unsigned char)s[stem] & 0xC0) == 0x80)) {
            if (((unsigned char)s[stem] & 0xC0) != 0x80) letters++;
            stem++;
        }
        if (letters >= 4) {
            len += (size_t)snprintf(out + len, cap - len, " OR \"%.*s\"*",
                                    stem, s);
        }
    }
    return out;
}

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

/* Id del engrama mas relacionado con query, o -1 si ninguno lo esta. Hay
 * relacion si comparten alguna palabra con contenido (vm_word_match) o, solo
 * con embedder externo, si el coseno llega al minimo: el coseno del hashing
 * interno es demasiado ruidoso para decidirlo. Gana el que cubre mas
 * palabras de la consulta; el coseno desempata, y luego el mas reciente. */
static int vm_mem_recall_similar(Vm *vm, const char *query, long long *best)
{
    *best = -1;
    float qv[VM_EMB_DIM];
    int external = vm_embed_text(query, qv);
    double min_cos = vm_similar_min_cos();
    char *norm = vm_normalize_words(query);
    if (norm == NULL) return vm_fail(vm, "sin memoria al recuperar");
    VmWord words[VM_QUERY_WORDS];
    size_t n_words = vm_query_words(norm, words);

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
        char *match = vm_words_fts_query(words, n_words);
        if (match == NULL) goto fail;
        int rc = vm_cand_sql(vm,
            "SELECT rowid FROM engrams_fts WHERE engrams_fts MATCH ?1"
            " ORDER BY rank LIMIT 1000;", match, &cand, &n_cand, &cap_cand);
        free(match);
        if (rc < 0) goto fail;
        if (rc > 0) scan = 1; /* BD antigua de solo lectura, sin indice */
    }
    if (external && !scan &&
        vm_cand_knn(vm, qv, &cand, &n_cand, &cap_cand) != 0) {
        goto fail;
    }
    if (scan) {
        n_cand = 0;
        int rc = vm_cand_sql(vm, "SELECT id FROM engrams;", NULL,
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
            "LEFT JOIN engram_vectors v ON v.engram_id=e.id WHERE e.id=?1;",
            -1, &stmt, NULL) != VM_SQLITE_OK || stmt == NULL) {
        error = "sqlite: prepare SELECT";
        goto fail;
    }
    for (size_t ci = 0; ci < n_cand; ++ci) {
        if (ci > 0 && cand[ci] == cand[ci - 1]) continue;
        sqlite3_bind_int64(stmt, 1, cand[ci]);
        if (sqlite3_step(stmt) == VM_SQLITE_ROW) {
            const char *text = sqlite3_column_text(stmt, 0);
            char *doc = vm_normalize_words(text != NULL ? text : "");
            if (doc == NULL) goto fail;
            double per_word[VM_QUERY_WORDS] = {0.0};
            const char *p = doc;
            VmWord w;
            while (vm_next_word(&p, &w)) {
                for (size_t i = 0; i < n_words; ++i) {
                    double m = vm_word_match(words[i], w);
                    if (m > per_word[i]) per_word[i] = m;
                }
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
                /* 0.01: menos que la minima diferencia entre palabras. */
                hits[n_hits].hybrid = lexical +
                                      (external ? 1.0 : 0.01) * cosine;
                n_hits++;
            }
        }
        sqlite3_reset(stmt);
    }
    sqlite3_finalize(stmt);
    stmt = NULL;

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
    free(norm);
    return 0;

fail:
    if (stmt != NULL) sqlite3_finalize(stmt);
    free(hits);
    free(cand);
    free(norm);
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
        snprintf(tbuf, sizeof(tbuf), "%.6f", vm->time_ms);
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
    int flags = fcntl(pipefd[0], F_GETFL, 0);
    if (flags >= 0) fcntl(pipefd[0], F_SETFL, flags | O_NONBLOCK);

    struct timespec start_ts;
    clock_gettime(CLOCK_MONOTONIC, &start_ts);
    size_t total = 0;
    int status = 0;
    int timed_out = 0;
    for (;;) {
        if (total + 1 < out_cap) {
            ssize_t r = read(pipefd[0], out_buf + total, out_cap - 1 - total);
            if (r > 0) {
                total += (size_t)r;
                out_buf[total] = '\0';
            }
        }
        pid_t done = waitpid(pid, &status, WNOHANG);
        if (done == pid) break;
        struct timespec now_ts;
        clock_gettime(CLOCK_MONOTONIC, &now_ts);
        double elapsed = (double)(now_ts.tv_sec - start_ts.tv_sec) +
                         (double)(now_ts.tv_nsec - start_ts.tv_nsec) / 1e9;
        if (elapsed > timeout_sec) {
            kill(pid, SIGKILL);
            waitpid(pid, &status, 0);
            timed_out = 1;
            break;
        }
        struct timespec pause_ts;
        pause_ts.tv_sec = 0;
        pause_ts.tv_nsec = 10000000L; /* 10 ms */
        nanosleep(&pause_ts, NULL);
    }
    /* Drenar lo que quede en el pipe. */
    for (;;) {
        if (total + 1 >= out_cap) break;
        ssize_t r = read(pipefd[0], out_buf + total, out_cap - 1 - total);
        if (r <= 0) break;
        total += (size_t)r;
        out_buf[total] = '\0';
    }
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
    static const char *mode_names[3] = {"pairwise", "triplet", "bcm"};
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
        snprintf(tbuf, sizeof(tbuf), "%.6f", vm->time_ms);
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

    /* synapses: pre/post como filas de neurons (FK, invariante I1). */
    rc = sqlite3_prepare_v2(vm->db,
        "INSERT INTO synapses(brain_id, pre, post, peso, retardo_ms,"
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
        "INSERT INTO snapshot_synapses VALUES"
        "(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14);",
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
        "reversal,w,g,g_rise,is_basic,active,nmda "
        "FROM snapshot_synapses WHERE brain=?1 "
        "ORDER BY pre_idx,post_idx;",
        -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) {
        return vm_fail(vm, "sqlite: prepare carga");
    }
    sqlite3_bind_text(stmt, 1, brain, -1, VM_SQLITE_TRANSIENT);
    vm->n_synapses = 0;
    rc = sqlite3_step(stmt);
    while (rc == VM_SQLITE_ROW) {
        int e = vm->n_synapses;
        if (e >= VM_MAX_SYNAPSES) {
            sqlite3_finalize(stmt);
            return vm_fail(vm, "snapshot corrupto: demasiadas sinapsis");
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

static int vm_session_open(Vm *vm, const char *brain)
{
    if (vm->session_id != 0) {
        return vm_fail(vm, "ya hay una sesion abierta");
    }
    /* Conflicto tambien al abrir: otra sesion (VM/proceso) con este
     * cuerpo sigue abierta (estado='abierta'); se falla antes de nada.
     * El bloqueo optimista al commitear sigue protegiendo la carrera
     * entre la apertura y el commit. */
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
    snprintf(time_text, sizeof(time_text), "%.6f", vm->time_ms);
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
        snprintf(fin_text, sizeof(fin_text), "%.6f", vm->time_ms);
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
static int vm_do_tick(Vm *vm, long steps, int record_idx)
{
    /* Decaimiento y pico por sinapsis: precomputados al crearla. */
    double dt = vm->dt_ms;
    double homeo_decay = (vm->homeo_target_hz > 0.0)
        ? exp(-dt / vm->homeo_tau_ms) : 1.0;
    double bcm_decay = exp(-dt / 20.0);

    for (long s = 0; s < steps; ++s) {
        vm->time_ms += dt;
        vm->tick_count++;
        double t = vm->time_ms;
        memset(vm->i_syn, 0,
               (size_t)vm->n_neurons * sizeof(double));
        for (int e = 0; e < vm->n_synapses; ++e) {
            if (!vm->syn_active[e]) continue;
            int post = vm->syn_post[e];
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
            if (syn->g == 0.0 && syn->g_rise == 0.0 &&
                !syn->pending_scheduled) {
                continue; /* nunca activada: sin coste (como sim.c) */
            }
            syn->g *= vm->syn_decay_g[e];
            syn->g_rise *= vm->syn_decay_rise[e];
            chemical_deliver(syn, t);
            vm->i_syn[post] += chemical_current_pa_peak(
                syn, vpost, vm->syn_peak[e]);
            if (vm->plasticity_mode != 0) {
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
            switch (vm->neuron_kind[i]) {
            case 1:
                vm->izh_neurons[i].i_ext = vm->base_ext[i] + vm->i_syn[i];
                izh_integrate(&vm->izh_neurons[i], dt);
                spiked = izh_check_spike(&vm->izh_neurons[i], t);
                break;
            case 2:
                adex_integrate_i(&vm->adex_neurons[i], dt,
                                 vm->base_ext[i] + vm->i_syn[i]);
                spiked = adex_check_spike(&vm->adex_neurons[i], t);
                break;
            case 3:
                hh_integrate_i(&vm->hh_neurons[i], dt,
                               vm->base_ext[i] + vm->i_syn[i]);
                spiked = hh_check_spike(&vm->hh_neurons[i], t);
                break;
            case 4:
                /* Sinapsis -> dendrita; EXCITE/base -> soma. */
                multi2_integrate_i(&vm->multi_neurons[i], dt,
                                   vm->base_ext[i],
                                   vm->base_dend_ext[i] + vm->i_syn[i]);
                spiked = multi2_check_spike(&vm->multi_neurons[i], t);
                break;
            default:
                lif_integrate_i(&vm->neurons[i], dt,
                                vm->base_ext[i] + vm->i_syn[i]);
                spiked = lif_check_spike(&vm->neurons[i], t);
                break;
            }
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
                    chemical_triplet_pre(&vm->synapses[e]);
                    chemical_schedule(&vm->synapses[e], t);
                }
            }
            for (int e = 0; e < vm->n_synapses; ++e) {
                if (!vm->syn_active[e] || vm->syn_is_basic[e] != 0) continue;
                int post = vm->syn_post[e];
                if (vm->spiked[post]) {
                    chemical_triplet_post(&vm->synapses[e]);
                }
            }
        } else if (vm->plasticity_mode == 2) {
            /* BCM: post primero (con la traza pre vigente), despues pre. */
            for (int p = 0; p < vm->n_neurons; ++p) {
                if (!vm->spiked[p]) continue;
                for (int e = 0; e < vm->n_synapses; ++e) {
                    if (!vm->syn_active[e] || vm->syn_is_basic[e] != 0) continue;
                    if (vm->syn_post[e] != p) continue;
                    chemical_bcm_post(&vm->synapses[e],
                                      vm->synapses[e].r_pre,
                                      vm->post_act[p], vm->theta_arr[p]);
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
            }
        }
        if (vm->plasticity_mode != 0) {
            /* En triplet/BCM las basic mezcladas tambien se programan. */
            for (int e = 0; e < vm->n_synapses; ++e) {
                if (vm->syn_is_basic[e] == 1 && vm->spiked[vm->syn_pre[e]]) {
                    synapse_schedule(&vm->basics[e], t);
                }
            }
        }
        for (int i = 0; i < vm->n_neurons; ++i) {
            if (vm->spiked[i]) {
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
                    ChemicalSynapse *syn = &vm->synapses[e];
                    vm->syn_active[e] = 0;
                    syn->g = 0.0;
                    syn->g_rise = 0.0;
                    syn->pending_scheduled = 0;
                    syn->pending_count = 0;
                }
            }
        }
    }
    return 0;
}

/* ADD con algun texto: une los dos del tope. */
static int vm_concat(Vm *vm)
{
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

/* Comparacion. Entre textos es byte a byte; un texto y un numero nunca son
 * iguales, y ordenarlos es un error. */
static int vm_compare(Vm *vm, int op, double *out)
{
    double vb;
    double va;
    if (vm_pop_value(vm, &vb) != 0 || vm_pop_value(vm, &va) != 0) return -1;
    double x = va;
    double y = vb;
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

/* Funciones nativas sobre textos (indices 8..13 de NATIVE_CALL). */
static int vm_native_text(Vm *vm, long fn, long argc)
{
    if (argc != ((fn == 12) ? 2 : 1)) {
        return vm_fail(vm, "numero de argumentos no valido en funcion de texto");
    }
    const char *text;
    size_t len;
    if (fn <= 10) { /* texto, numero y es_numero aceptan ambos tipos */
        double value;
        if (vm_pop_value(vm, &value) != 0) return -1;
        if (!vm_is_text(value)) {
            if (fn == 9) return vm_push(vm, value);
            if (fn == 10) return vm_push(vm, 1.0);
            char buf[64];
            if (fabs(value) < 1e15 && value == floor(value)) {
                snprintf(buf, sizeof(buf), "%.0f", value + 0.0);
            } else {
                snprintf(buf, sizeof(buf), "%g", value);
            }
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
        vm_lowercase(copy);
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
        if (vm->text_bytes > vm->text_gc_at) {
            vm_collect_texts(vm);
            if (vm->text_bytes > VM_MAX_TEXT_BYTES) {
                return vm_fail(vm, "memoria de textos agotada (64 MiB)");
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
        case VM_PUSH_TEXT:
            if (in->text == NULL) return vm_fail(vm, "PUSH_TEXT sin texto");
            if (vm_push_text(vm, in->text, strlen(in->text)) != 0) return -1;
            break;
        case VM_ADD:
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
            if (vm->n_neurons >= VM_MAX_NEURONS) {
                return vm_fail(vm, "demasiadas neuronas");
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
            } else {
                printf("%g\n", a);
            }
            break;
        case VM_MEM_FORGET: {
            if (vm_pop(vm, &a) != 0) return -1;
            sqlite3_stmt *stmt = NULL;
            int rc = sqlite3_prepare_v2(vm->db,
                "DELETE FROM engrams WHERE saliencia < ?1;", -1, &stmt, NULL);
            if (rc != VM_SQLITE_OK || stmt == NULL) {
                return vm_fail(vm, "sqlite: prepare FORGET");
            }
            sqlite3_bind_double(stmt, 1, a);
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
                    "(SELECT MAX(id) FROM engrams GROUP BY contenido);",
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
            if (vm->n_synapses >= VM_MAX_SYNAPSES) {
                return vm_fail(vm, "demasiadas sinapsis");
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
            if (vm->n_synapses >= VM_MAX_SYNAPSES) {
                return vm_fail(vm, "demasiadas sinapsis");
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
            if (vm_is_text(vm->stack[vm->sp - 1])) {
                return vm_fail(vm, "LOOP con un texto como contador");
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
                    snprintf(tbuf, sizeof(tbuf), "%.6f", vm->time_ms);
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
            if (vm->n_neurons >= VM_MAX_NEURONS) {
                return vm_fail(vm, "demasiadas neuronas");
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
            if (vm->n_neurons >= VM_MAX_NEURONS) {
                return vm_fail(vm, "demasiadas neuronas");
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
            if (vm->n_synapses >= VM_MAX_SYNAPSES) {
                return vm_fail(vm, "demasiadas sinapsis");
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
            if (vm->n_synapses >= VM_MAX_SYNAPSES) {
                return vm_fail(vm, "demasiadas sinapsis");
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
            if (vm->n_synapses >= VM_MAX_SYNAPSES) {
                return vm_fail(vm, "demasiadas sinapsis");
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
            if (vm->n_synapses >= VM_MAX_SYNAPSES) {
                return vm_fail(vm, "demasiadas sinapsis");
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
            if (vm->n_synapses >= VM_MAX_SYNAPSES) {
                return vm_fail(vm, "demasiadas sinapsis");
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
            if (vm->n_neurons >= VM_MAX_NEURONS) {
                return vm_fail(vm, "demasiadas neuronas");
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
            if (vm->n_neurons >= VM_MAX_NEURONS) {
                return vm_fail(vm, "demasiadas neuronas");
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
            if (vm->n_neurons >= VM_MAX_NEURONS) {
                return vm_fail(vm, "demasiadas neuronas");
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
            if (a != (double)(int)a || a < 0.0 || a > 2.0) {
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
            if (in->num != (double)n || n < 0 ||
                n > VM_MAX_COLLECTION_ELEMS) {
                return vm_fail(vm, "BUILD_VECTOR con tamano invalido");
            }
            int id = vm_collection_new(vm, 0);
            if (id < 0) return vm_fail(vm, "demasiadas colecciones");
            VmCollection *coll = &vm->collections[id];
            if (vm_collection_reserve(coll, (size_t)n) != 0) {
                return vm_fail(vm, "sin memoria en BUILD_VECTOR");
            }
            for (long i = n - 1; i >= 0; --i) {
                double v;
                if (vm_pop(vm, &v) != 0) return -1;
                coll->vals[i] = v;
                coll->keys[i] = (double)i;
            }
            coll->len = (size_t)n;
            if (vm_push(vm, (double)id) != 0) return -1;
            break;
        }
        case VM_BUILD_DICT: {
            long pairs = (long)in->num;
            if (in->num != (double)pairs || pairs < 0 ||
                pairs > VM_MAX_COLLECTION_ELEMS) {
                return vm_fail(vm, "BUILD_DICT con tamano invalido");
            }
            double *tk = NULL;
            double *tv = NULL;
            if (pairs > 0) {
                tk = (double *)malloc((size_t)pairs * sizeof(double));
                tv = (double *)malloc((size_t)pairs * sizeof(double));
                if (tk == NULL || tv == NULL) {
                    free(tk);
                    free(tv);
                    return vm_fail(vm, "sin memoria en BUILD_DICT");
                }
                for (long i = pairs - 1; i >= 0; --i) {
                    if (vm_pop(vm, &tv[i]) != 0 || vm_pop(vm, &tk[i]) != 0) {
                        free(tk);
                        free(tv);
                        return -1;
                    }
                }
            }
            int id = vm_collection_new(vm, 1);
            if (id < 0) {
                free(tk);
                free(tv);
                return vm_fail(vm, "demasiadas colecciones");
            }
            VmCollection *coll = &vm->collections[id];
            if (vm_collection_reserve(coll, (size_t)pairs) != 0) {
                free(tk);
                free(tv);
                return vm_fail(vm, "sin memoria en BUILD_DICT");
            }
            /* En orden original; clave repetida: gana la ultima. */
            for (long i = 0; i < pairs; ++i) {
                size_t pos = coll->len;
                for (size_t j = 0; j < coll->len; ++j) {
                    if (coll->keys[j] == tk[i]) { pos = j; break; }
                }
                if (pos == coll->len) coll->len++;
                coll->keys[pos] = tk[i];
                coll->vals[pos] = tv[i];
            }
            free(tk);
            free(tv);
            if (vm_push(vm, (double)id) != 0) return -1;
            break;
        }
        case VM_INDEX: {
            double idx_d, coll_d;
            if (vm_pop(vm, &idx_d) != 0 || vm_pop(vm, &coll_d) != 0) {
                return -1;
            }
            VmCollection *coll = vm_get_collection(vm, coll_d);
            if (coll == NULL) {
                return vm_fail(vm, "INDEX con coleccion invalida");
            }
            double value;
            if (coll->kind == 0) {
                if (idx_d != (double)(int)idx_d || idx_d < 0 ||
                    (size_t)idx_d >= coll->len) {
                    return vm_fail(vm, "indice de vector fuera de rango");
                }
                value = coll->vals[(int)idx_d];
            } else {
                value = 0.0;
                int found = 0;
                for (size_t i = 0; i < coll->len; ++i) {
                    if (coll->keys[i] == idx_d) {
                        value = coll->vals[i];
                        found = 1;
                        break;
                    }
                }
                if (!found) {
                    return vm_fail(vm, "clave no encontrada en diccionario");
                }
            }
            if (vm_push(vm, value) != 0) return -1;
            break;
        }
        case VM_SET_INDEX: {
            double value, idx_d, coll_d;
            if (vm_pop(vm, &value) != 0 || vm_pop(vm, &idx_d) != 0 ||
                vm_pop(vm, &coll_d) != 0) {
                return -1;
            }
            VmCollection *coll = vm_get_collection(vm, coll_d);
            if (coll == NULL) {
                return vm_fail(vm, "SET_INDEX con coleccion invalida");
            }
            if (coll->kind == 0) {
                if (idx_d != (double)(int)idx_d || idx_d < 0 ||
                    (size_t)idx_d > coll->len ||
                    coll->len >= VM_MAX_COLLECTION_ELEMS) {
                    return vm_fail(vm, "indice de vector fuera de rango");
                }
                if ((size_t)idx_d == coll->len) {
                    if (vm_collection_reserve(coll, coll->len + 1) != 0) {
                        return vm_fail(vm, "sin memoria en SET_INDEX");
                    }
                    coll->len++;
                }
                coll->vals[(int)idx_d] = value;
            } else {
                size_t pos = coll->len;
                for (size_t i = 0; i < coll->len; ++i) {
                    if (coll->keys[i] == idx_d) { pos = i; break; }
                }
                if (pos == coll->len) {
                    if (coll->len >= VM_MAX_COLLECTION_ELEMS) {
                        return vm_fail(vm, "diccionario lleno");
                    }
                    if (vm_collection_reserve(coll, coll->len + 1) != 0) {
                        return vm_fail(vm, "sin memoria en SET_INDEX");
                    }
                    coll->len++;
                }
                coll->keys[pos] = idx_d;
                coll->vals[pos] = value;
            }
            if (vm_push(vm, 1.0) != 0) return -1;
            break;
        }
        case VM_COLLECTION_LEN: {
            double coll_d;
            if (vm_pop(vm, &coll_d) != 0) return -1;
            VmCollection *coll = vm_get_collection(vm, coll_d);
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
            if (sscanf(hash, "#@%d:%d", &src_line, &src_column) != 2) {
                src_line = 0;
                src_column = 0;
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
