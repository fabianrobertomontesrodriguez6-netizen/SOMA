/* Bench de recuperación híbrida IN-PROCESS (sin arranque de proceso).
 *
 * Compilar (lo hace benchmarks/bench_recovery_inprocess.py):
 *   cc -O2 -std=c11 -I src/runtime benchmarks/bench_recovery_inprocess.c \
 *      src/runtime/neuron.c src/runtime/synapse.c src/runtime/sim.c \
 *      src/runtime/vm.c -o /tmp/bench_rec -lm -l:libsqlite3.so.0
 *
 * Uso: bench_rec DB CONSULTA RUNS
 * La primera corrida (calentamiento, fuera de la medición) dispara el
 * backfill de índices si la BD es nueva. Los scores de la híbrida van
 * a /dev/null; el resultado se imprime por stderr.
 */
#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "vm.h"

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static int cmp_double(const void *pa, const void *pb)
{
    double a = *(const double *)pa;
    double b = *(const double *)pb;
    return (a > b) - (a < b);
}

int main(int argc, char **argv)
{
    if (argc < 4) {
        fprintf(stderr, "uso: bench_rec DB CONSULTA RUNS\n");
        return 2;
    }
    const char *db_path = argv[1];
    const char *query = argv[2];
    long runs = atol(argv[3]);
    if (runs <= 0) {
        fprintf(stderr, "RUNS debe ser positivo\n");
        return 2;
    }

    Vm *vm = vm_create(db_path);
    if (vm == NULL) {
        fprintf(stderr, "no se pudo abrir la BD\n");
        return 1;
    }
    char prog[600];
    snprintf(prog, sizeof(prog), "MEM_RECALL_HYBRID \"%s\" 5\nPOP\nHALT\n",
             query);
    VmInstr *code = NULL;
    size_t len = 0;
    if (vm_load_text(prog, &code, &len) != 0) {
        fprintf(stderr, "no se pudo ensamblar\n");
        vm_destroy(vm);
        return 1;
    }

    /* Calentamiento (backfill + caches) fuera de la medición. */
    if (vm_run(vm, code, len) != 0) {
        fprintf(stderr, "error en calentamiento: %s\n", vm_error(vm));
        vm_free_program(code, len);
        vm_destroy(vm);
        return 1;
    }

    if (freopen("/dev/null", "w", stdout) == NULL) return 1;
    double *times = (double *)malloc((size_t)runs * sizeof(double));
    if (times == NULL) {
        vm_free_program(code, len);
        vm_destroy(vm);
        return 1;
    }
    for (long i = 0; i < runs; ++i) {
        double t0 = now_ms();
        int rc = vm_run(vm, code, len);
        times[i] = now_ms() - t0;
        if (rc != 0) {
            fprintf(stderr, "error en corrida %ld: %s\n", i, vm_error(vm));
            free(times);
            vm_free_program(code, len);
            vm_destroy(vm);
            return 1;
        }
    }
    qsort(times, (size_t)runs, sizeof(double), cmp_double);
    long p95_idx = (long)(0.95 * (double)runs);
    if (p95_idx >= runs) p95_idx = runs - 1;
    fprintf(stderr,
            "inprocess runs=%ld min_ms=%.3f p50_ms=%.3f p95_ms=%.3f"
            " max_ms=%.3f\n",
            runs, times[0], times[runs / 2], times[p95_idx], times[runs - 1]);
    free(times);
    vm_free_program(code, len);
    vm_destroy(vm);
    return 0;
}
