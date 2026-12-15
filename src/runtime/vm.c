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
int sqlite3_bind_null(sqlite3_stmt *stmt, int idx);
int sqlite3_bind_blob(sqlite3_stmt *stmt, int idx, const void *data, int n,
                      void *destructor);
const void *sqlite3_column_blob(sqlite3_stmt *stmt, int col);
int sqlite3_column_bytes(sqlite3_stmt *stmt, int col);
int sqlite3_step(sqlite3_stmt *stmt);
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
    int in_tx;
    double time_ms;
    sqlite3 *db;
    char error[128];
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

/* Embedding determinista por hashing: cada token suma +/-1 en un bucket
 * de 64 dims segun FNV-1a (sin dependencias externas; no es semantica de
 * lenguaje natural, es el vectorizador del prototipo). */
#define VM_EMB_DIM 64

static void vm_embed_text(const char *text, float out[VM_EMB_DIM])
{
    memset(out, 0, sizeof(float) * VM_EMB_DIM);
    unsigned long long h = 1469598103934665603ULL;
    int in_token = 0;
    for (const unsigned char *p = (const unsigned char *)text; ; ++p) {
        int alnum = isalnum(*p) != 0;
        if (alnum) {
            h ^= (unsigned long long)*p;
            h *= 1099511628211ULL;
            in_token = 1;
        } else if (in_token) {
            size_t idx = (size_t)(h % VM_EMB_DIM);
            out[idx] += ((h >> 32) & 1ULL) ? -1.0f : 1.0f;
            h = 1469598103934665603ULL;
            in_token = 0;
        }
        if (*p == '\0') break;
    }
    double norm = 0.0;
    for (int i = 0; i < VM_EMB_DIM; ++i) norm += (double)out[i] * out[i];
    norm = sqrt(norm);
    if (norm > 0.0) {
        for (int i = 0; i < VM_EMB_DIM; ++i) out[i] = (float)(out[i] / norm);
    }
}

static int vm_store_vector(sqlite3 *db, long long engram_id, const char *text)
{
    float vec[VM_EMB_DIM];
    vm_embed_text(text, vec);
    sqlite3_stmt *stmt = NULL;
    int rc = sqlite3_prepare_v2(db,
        "INSERT OR REPLACE INTO engram_vectors(engram_id, dim, vec) "
        "VALUES(?1, ?2, ?3);",
        -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) return -1;
    sqlite3_bind_double(stmt, 1, (double)engram_id);
    sqlite3_bind_double(stmt, 2, (double)VM_EMB_DIM);
    sqlite3_bind_blob(stmt, 3, vec, (int)sizeof(vec), VM_SQLITE_TRANSIENT);
    rc = sqlite3_step(stmt);
    sqlite3_finalize(stmt);
    return (rc == VM_SQLITE_DONE) ? 0 : -1;
}

/* Rellena vectores de engramas antiguos sin vector (DBs previas al corte). */
static void vm_backfill_vectors(sqlite3 *db)
{
    sqlite3_stmt *stmt = NULL;
    if (sqlite3_prepare_v2(db,
            "SELECT id, text FROM engrams WHERE id NOT IN "
            "(SELECT engram_id FROM engram_vectors);",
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
    for (size_t i = 0; i < n; ++i) {
        if (texts[i] != NULL) {
            vm_store_vector(db, ids[i], texts[i]);
            free(texts[i]);
        }
    }
    free(ids);
    free(texts);
}

static Vm *vm_create_internal(const char *db_path, int readonly)
{
    Vm *vm = (Vm *)calloc(1, sizeof(Vm));
    if (vm == NULL) {
        return NULL;
    }
    vm->dopamine = 1.0;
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
    if (!readonly) {
        char *err = NULL;
        int rc = sqlite3_exec(vm->db,
            "CREATE TABLE IF NOT EXISTS engrams ("
            " id INTEGER PRIMARY KEY,"
            " text TEXT NOT NULL,"
            " score REAL NOT NULL);"
            "CREATE TABLE IF NOT EXISTS scripts ("
            " id INTEGER PRIMARY KEY,"
            " name TEXT NOT NULL UNIQUE,"
            " body TEXT NOT NULL,"
            " created_ms REAL NOT NULL,"
            " hash TEXT,"
            " version INTEGER DEFAULT 1,"
            " parent_hash TEXT,"
            " author TEXT);"
            "CREATE TABLE IF NOT EXISTS consolidations ("
            " id INTEGER PRIMARY KEY,"
            " ran_at_ms REAL NOT NULL,"
            " merged INTEGER NOT NULL,"
            " forgotten INTEGER NOT NULL);"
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
            " PRIMARY KEY(brain, pre_idx, post_idx));"
            "CREATE TABLE IF NOT EXISTS sessions ("
            " id INTEGER PRIMARY KEY, brain TEXT NOT NULL,"
            " version INTEGER NOT NULL, opened_ms REAL NOT NULL,"
            " closed INTEGER NOT NULL DEFAULT 0);"
            "CREATE TABLE IF NOT EXISTS script_versions ("
            " id INTEGER PRIMARY KEY, name TEXT NOT NULL,"
            " version INTEGER NOT NULL, body TEXT NOT NULL,"
            " hash TEXT NOT NULL, created_ms REAL NOT NULL,"
            " parent_hash TEXT, author TEXT);"
            "CREATE TABLE IF NOT EXISTS engram_links ("
            " e1 INTEGER NOT NULL, e2 INTEGER NOT NULL,"
            " weight REAL NOT NULL);"
            "CREATE TABLE IF NOT EXISTS recalls ("
            " id INTEGER PRIMARY KEY, engram_id INTEGER,"
            " query TEXT NOT NULL, score REAL NOT NULL,"
            " at_ms REAL NOT NULL);"
            "CREATE TABLE IF NOT EXISTS brains ("
            " name TEXT PRIMARY KEY, created_ms REAL NOT NULL);"
            "CREATE TABLE IF NOT EXISTS engram_vectors ("
            " engram_id INTEGER PRIMARY KEY,"
            " dim INTEGER NOT NULL, vec BLOB NOT NULL);",
            NULL, NULL, &err);
        if (rc != VM_SQLITE_OK) {
            if (err != NULL) sqlite3_free(err);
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
                "ALTER TABLE brains ADD COLUMN version INTEGER DEFAULT 0;",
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
            };
            for (size_t i = 0; i < sizeof(migrations) / sizeof(migrations[0]); ++i) {
                char *merr = NULL;
                sqlite3_exec(vm->db, migrations[i], NULL, NULL, &merr);
                if (merr != NULL) sqlite3_free(merr); /* duplicada: ok */
            }
        }
        vm_backfill_vectors(vm->db);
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
    free(vm->session_brain);
    free(vm->db_path);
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
    if (vm_store_vector(vm->db, sqlite3_last_insert_rowid(vm->db), text) != 0) {
        return vm_fail(vm, "sqlite: guardar vector");
    }
    return 0;
}

static int vm_mem_recall(Vm *vm, const char *query, double *out)
{
    char pattern[512];
    snprintf(pattern, sizeof(pattern), "%%%s%%", query);
    sqlite3_stmt *stmt = NULL;
    int rc = sqlite3_prepare_v2(vm->db,
        "SELECT id, score FROM engrams WHERE text LIKE ?1 "
        "ORDER BY id DESC LIMIT 1;",
        -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) {
        return vm_fail(vm, "sqlite: prepare SELECT");
    }
    sqlite3_bind_text(stmt, 1, pattern, -1, VM_SQLITE_TRANSIENT);
    rc = sqlite3_step(stmt);
    long long found_id = -1;
    if (rc == VM_SQLITE_ROW) {
        found_id = sqlite3_column_int64(stmt, 0);
        *out = sqlite3_column_double(stmt, 1);
    } else {
        *out = -1.0; /* sin coincidencias */
    }
    sqlite3_finalize(stmt);

    /* Log de recuperacion (procedencia, §5.5). */
    rc = sqlite3_prepare_v2(vm->db,
        "INSERT INTO recalls(engram_id, query, score, at_ms) "
        "VALUES(?1, ?2, ?3, ?4);",
        -1, &stmt, NULL);
    if (rc == VM_SQLITE_OK && stmt != NULL) {
        if (found_id >= 0) {
            sqlite3_bind_double(stmt, 1, (double)found_id);
        } else {
            sqlite3_bind_null(stmt, 1);
        }
        sqlite3_bind_text(stmt, 2, query, -1, VM_SQLITE_TRANSIENT);
        sqlite3_bind_double(stmt, 3, *out);
        sqlite3_bind_double(stmt, 4, vm->time_ms);
        sqlite3_step(stmt);
        sqlite3_finalize(stmt);
    }
    return 0;
}

static int vm_audit2(Vm *vm, long merged, long forgotten, long replayed)
{
    sqlite3_stmt *stmt = NULL;
    int rc = sqlite3_prepare_v2(vm->db,
        "INSERT INTO consolidations(ran_at_ms, merged, forgotten, replayed) "
        "VALUES(?1, ?2, ?3, ?4);",
        -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) {
        return vm_fail(vm, "sqlite: prepare auditoria");
    }
    sqlite3_bind_double(stmt, 1, vm->time_ms);
    sqlite3_bind_double(stmt, 2, (double)merged);
    sqlite3_bind_double(stmt, 3, (double)forgotten);
    sqlite3_bind_double(stmt, 4, (double)replayed);
    rc = sqlite3_step(stmt);
    sqlite3_finalize(stmt);
    if (rc != VM_SQLITE_DONE) {
        return vm_fail(vm, "sqlite: auditoria");
    }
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

static int vm_mem_recall_hybrid(Vm *vm, const char *query, long k,
                                long *out_found)
{
    float qv[VM_EMB_DIM];
    vm_embed_text(query, qv);

    sqlite3_stmt *stmt = NULL;
    int rc = sqlite3_prepare_v2(vm->db,
        "SELECT e.id, e.text, v.vec FROM engrams e "
        "LEFT JOIN engram_vectors v ON v.engram_id=e.id;",
        -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) {
        return vm_fail(vm, "sqlite: prepare hibrida");
    }
    HybridHit *hits = NULL;
    size_t n_hits = 0;
    size_t cap = 0;
    rc = sqlite3_step(stmt);
    while (rc == VM_SQLITE_ROW) {
        const char *text = (const char *)sqlite3_column_text(stmt, 1);
        double cosine = 0.0;
        const void *blob = sqlite3_column_blob(stmt, 2);
        int nbytes = sqlite3_column_bytes(stmt, 2);
        if (blob != NULL && nbytes == (int)sizeof(float) * VM_EMB_DIM) {
            const float *vec = (const float *)blob;
            double dot = 0.0;
            for (int i = 0; i < VM_EMB_DIM; ++i) dot += (double)qv[i] * vec[i];
            cosine = dot; /* ambos normalizados en origen */
        }
        double hit_text = (text != NULL && strstr(text, query) != NULL)
                              ? 1.0 : 0.0;
        double hybrid = 0.7 * ((cosine + 1.0) / 2.0) + 0.3 * hit_text;
        if (n_hits == cap) {
            cap = (cap == 0) ? 16 : cap * 2;
            hits = (HybridHit *)realloc(hits, cap * sizeof(HybridHit));
            if (hits == NULL) {
                sqlite3_finalize(stmt);
                return vm_fail(vm, "sin memoria en hibrida");
            }
        }
        hits[n_hits].id = sqlite3_column_int64(stmt, 0);
        hits[n_hits].hybrid = hybrid;
        n_hits++;
        rc = sqlite3_step(stmt);
    }
    sqlite3_finalize(stmt);

    if (n_hits > 1) {
        qsort(hits, n_hits, sizeof(HybridHit), vm_hybrid_cmp);
    }
    long to_print = (long)n_hits;
    if (to_print > k) to_print = k;

    sqlite3_stmt *log_stmt = NULL;
    sqlite3_prepare_v2(vm->db,
        "INSERT INTO recalls(engram_id, query, score, at_ms) "
        "VALUES(?1, ?2, ?3, ?4);",
        -1, &log_stmt, NULL);
    for (long i = 0; i < to_print; ++i) {
        printf("%g\n", hits[i].hybrid);
        if (log_stmt != NULL) {
            sqlite3_bind_double(log_stmt, 1, (double)hits[i].id);
            sqlite3_bind_text(log_stmt, 2, query, -1, VM_SQLITE_TRANSIENT);
            sqlite3_bind_double(log_stmt, 3, hits[i].hybrid);
            sqlite3_bind_double(log_stmt, 4, vm->time_ms);
            sqlite3_step(log_stmt);
            sqlite3_reset(log_stmt);
        }
    }
    if (log_stmt != NULL) sqlite3_finalize(log_stmt);
    free(hits);
    *out_found = to_print;
    return 0;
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

    int version = 1;
    char prev_hash[17];
    prev_hash[0] = '\0';
    sqlite3_stmt *stmt = NULL;
    int rc = sqlite3_prepare_v2(vm->db,
        "SELECT COALESCE(MAX(version),0) FROM script_versions WHERE name=?1;",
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
            "SELECT hash FROM scripts WHERE name=?1;", -1, &stmt, NULL);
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
        "INSERT INTO scripts(name, body, hash, version, created_ms,"
        " parent_hash, author) "
        "VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7) "
        "ON CONFLICT(name) DO UPDATE SET body=excluded.body, "
        "hash=excluded.hash, version=excluded.version, "
        "created_ms=excluded.created_ms, "
        "parent_hash=excluded.parent_hash, author=excluded.author;",
        -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) {
        return vm_fail(vm, "sqlite: prepare script");
    }
    sqlite3_bind_text(stmt, 1, name, -1, VM_SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 2, body, -1, VM_SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 3, hash, -1, VM_SQLITE_TRANSIENT);
    sqlite3_bind_double(stmt, 4, (double)version);
    sqlite3_bind_double(stmt, 5, vm->time_ms);
    if (parent_eff != NULL) {
        sqlite3_bind_text(stmt, 6, parent_eff, -1, VM_SQLITE_TRANSIENT);
    } else {
        sqlite3_bind_null(stmt, 6);
    }
    sqlite3_bind_text(stmt, 7, author_eff, -1, VM_SQLITE_TRANSIENT);
    rc = sqlite3_step(stmt);
    sqlite3_finalize(stmt);
    if (rc != VM_SQLITE_DONE) {
        return vm_fail(vm, "sqlite: guardar script");
    }

    rc = sqlite3_prepare_v2(vm->db,
        "INSERT INTO script_versions(name, version, body, hash, created_ms,"
        " parent_hash, author) "
        "VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7);",
        -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) {
        return vm_fail(vm, "sqlite: prepare version historial");
    }
    sqlite3_bind_text(stmt, 1, name, -1, VM_SQLITE_TRANSIENT);
    sqlite3_bind_double(stmt, 2, (double)version);
    sqlite3_bind_text(stmt, 3, body, -1, VM_SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 4, hash, -1, VM_SQLITE_TRANSIENT);
    sqlite3_bind_double(stmt, 5, vm->time_ms);
    if (parent_eff != NULL) {
        sqlite3_bind_text(stmt, 6, parent_eff, -1, VM_SQLITE_TRANSIENT);
    } else {
        sqlite3_bind_null(stmt, 6);
    }
    sqlite3_bind_text(stmt, 7, author_eff, -1, VM_SQLITE_TRANSIENT);
    rc = sqlite3_step(stmt);
    sqlite3_finalize(stmt);
    if (rc != VM_SQLITE_DONE) {
        return vm_fail(vm, "sqlite: guardar version");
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
        "SELECT version, hash, parent_hash, author FROM scripts "
        "WHERE name=?1;", -1, &stmt, NULL);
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
        "SELECT version FROM scripts WHERE name=?1;", -1, &stmt, NULL);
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
        "SELECT body FROM scripts WHERE name=?1;", -1, &stmt, NULL);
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

int vm_run_script_sandboxed(const char *db_path, const char *name,
                            double timeout_sec,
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
        "(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13);",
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
        if (sqlite3_step(stmt) != VM_SQLITE_DONE) {
            sqlite3_finalize(stmt);
            if (own_tx) vm_exec_sql(vm, "ROLLBACK;");
            return vm_fail(vm, "sqlite: guardar sinapsis");
        }
        sqlite3_reset(stmt);
    }
    sqlite3_finalize(stmt);

    if (own_tx && vm_exec_sql(vm, "COMMIT;") != 0) return -1;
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
        "reversal,w,g,g_rise,is_basic,active "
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
    return 0;
}

static int vm_session_open(Vm *vm, const char *brain)
{
    if (vm->session_id != 0) {
        return vm_fail(vm, "ya hay una sesion abierta");
    }
    /* Conflicto tambien al abrir: otra sesion (VM/proceso) con este
     * cuerpo sigue abierta (closed=0); se falla antes de tocar nada.
     * El bloqueo optimista al commitear sigue protegiendo la carrera
     * entre la apertura y el commit. */
    {
        sqlite3_stmt *chk = NULL;
        int crc = sqlite3_prepare_v2(vm->db,
            "SELECT COUNT(*) FROM sessions WHERE brain=?1 AND closed=0;",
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
    int rc = sqlite3_prepare_v2(vm->db,
        "INSERT INTO brains(name, created_ms, version) VALUES(?1, ?2, 0) "
        "ON CONFLICT(name) DO NOTHING;",
        -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) {
        return vm_fail(vm, "sqlite: prepare sesion");
    }
    sqlite3_bind_text(stmt, 1, brain, -1, VM_SQLITE_TRANSIENT);
    sqlite3_bind_double(stmt, 2, vm->time_ms);
    sqlite3_step(stmt);
    sqlite3_finalize(stmt);

    rc = sqlite3_prepare_v2(vm->db,
        "SELECT version FROM brains WHERE name=?1;",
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

    rc = sqlite3_prepare_v2(vm->db,
        "INSERT INTO sessions(brain, version, opened_ms, closed) "
        "VALUES(?1, ?2, ?3, 0);",
        -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) {
        return vm_fail(vm, "sqlite: prepare sesion");
    }
    sqlite3_bind_text(stmt, 1, brain, -1, VM_SQLITE_TRANSIENT);
    sqlite3_bind_double(stmt, 2, (double)version);
    sqlite3_bind_double(stmt, 3, vm->time_ms);
    rc = sqlite3_step(stmt);
    sqlite3_finalize(stmt);
    if (rc != VM_SQLITE_DONE) {
        return vm_fail(vm, "sqlite: abrir sesion");
    }
    vm->session_id = (long)sqlite3_last_insert_rowid(vm->db);
    vm->session_version = version;
    free(vm->session_brain);
    vm->session_brain = (char *)malloc(strlen(brain) + 1);
    if (vm->session_brain == NULL) return vm_fail(vm, "sin memoria");
    strcpy(vm->session_brain, brain);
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
        "UPDATE sessions SET closed=1 WHERE id=?1;", -1, &stmt, NULL);
    if (rc != VM_SQLITE_OK || stmt == NULL) {
        return vm_fail(vm, "sqlite: cerrar sesion");
    }
    sqlite3_bind_double(stmt, 1, (double)vm->session_id);
    rc = sqlite3_step(stmt);
    sqlite3_finalize(stmt);
    if (rc != VM_SQLITE_DONE) {
        return vm_fail(vm, "sqlite: cerrar sesion");
    }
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
static int vm_do_tick(Vm *vm, long steps)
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
        case VM_MEM_FORGET: {
            if (vm_pop(vm, &a) != 0) return -1;
            sqlite3_stmt *stmt = NULL;
            int rc = sqlite3_prepare_v2(vm->db,
                "DELETE FROM engrams WHERE score < ?1;", -1, &stmt, NULL);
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
            if (vm_audit(vm, 0, deleted) != 0) return -1;
            if (vm_push(vm, (double)deleted) != 0) return -1;
            break;
        }
        case VM_MEM_CONSOLIDATE: {
            long merged = 0;
            if (vm_exec_count(vm,
                    "DELETE FROM engrams WHERE id NOT IN "
                    "(SELECT MAX(id) FROM engrams GROUP BY text);",
                    &merged) != 0) {
                return -1;
            }
            if (vm_audit(vm, merged, 0) != 0) return -1;
            if (vm_push(vm, (double)merged) != 0) return -1;
            break;
        }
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
            if (vm_audit(vm, 0, deleted) != 0) return -1;
            if (vm_push(vm, (double)deleted) != 0) return -1;
            break;
        }
        case VM_MEM_LIST: {
            if (in->text == NULL) return vm_fail(vm, "MEM_LIST sin texto");
            long k = (long)in->num;
            if (k <= 0 || k > 10000) {
                return vm_fail(vm, "MEM_LIST con limite invalido");
            }
            char sql[256];
            snprintf(sql, sizeof(sql),
                     "SELECT score FROM engrams WHERE text LIKE ?1 "
                     "ORDER BY id DESC LIMIT %ld;", k);
            char pattern[512];
            snprintf(pattern, sizeof(pattern), "%%%s%%", in->text);
            sqlite3_stmt *stmt = NULL;
            int rc = sqlite3_prepare_v2(vm->db, sql, -1, &stmt, NULL);
            if (rc != VM_SQLITE_OK || stmt == NULL) {
                return vm_fail(vm, "sqlite: prepare LIST");
            }
            sqlite3_bind_text(stmt, 1, pattern, -1, VM_SQLITE_TRANSIENT);
            long found = 0;
            while ((rc = sqlite3_step(stmt)) == VM_SQLITE_ROW) {
                printf("%g\n", sqlite3_column_double(stmt, 0));
                found++;
            }
            sqlite3_finalize(stmt);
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
                    "UPDATE brains SET version=version+1 "
                    "WHERE name=?1 AND version=?2;",
                    -1, &stmt, NULL);
                if (rc != VM_SQLITE_OK || stmt == NULL) {
                    return vm_fail(vm, "sqlite: prepare version");
                }
                sqlite3_bind_text(stmt, 1, vm->session_brain, -1,
                                  VM_SQLITE_TRANSIENT);
                sqlite3_bind_double(stmt, 2, (double)vm->session_version);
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
            int rc = vm_run_script_sandboxed(vm->db_path, in->text, 5.0,
                                             buf, cap);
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
            if (in->text == NULL) return vm_fail(vm, "MEM_RECALL_HYBRID sin texto");
            long k = (long)in->num;
            if (k <= 0 || k > 10000) {
                return vm_fail(vm, "MEM_RECALL_HYBRID con limite invalido");
            }
            long found = 0;
            if (vm_mem_recall_hybrid(vm, in->text, k, &found) != 0) return -1;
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
                "SELECT engram_id, COUNT(*) FROM recalls "
                "WHERE engram_id IS NOT NULL "
                "GROUP BY engram_id ORDER BY engram_id;",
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
                    "UPDATE engrams SET score=MIN(1.0, score + 0.05 * ?2) "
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
            if (op_found == VM_MEM_LIST || op_found == VM_MEM_RECALL_HYBRID) {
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
            } else if (op_found == VM_PUSH_CONST || op_found == VM_JUMP ||
                op_found == VM_JUMP_IF_FALSE) {
                if (*arg == '\0') { failed = 1; break; }
                instr.num = strtod(arg, NULL);
            } else if (op_found == VM_MEM_STORE || op_found == VM_MEM_RECALL ||
                       op_found == VM_SNAPSHOT_SAVE ||
                       op_found == VM_SNAPSHOT_LOAD ||
                       op_found == VM_SESSION_OPEN ||
                       op_found == VM_RUN_SCRIPT) {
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
