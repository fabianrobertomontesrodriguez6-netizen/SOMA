#define _POSIX_C_SOURCE 200809L /* mkstemp con -std=c11 estricto */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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

    /* Hibrida: encuentra ambos y empuja el conteo. */
    CHECK(run_text(vm, "MEM_RECALL_HYBRID \"gato\" 2\nHALT\n") == 0);
    CHECK(vm_stack_top(vm, &top) == 0);
    CHECK_NEAR(top, 2.0, 1e-12);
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

    /* Optimista: A commitea y avanza la version; B, abierto antes,
     * debe fallar al commitear con error de conflicto. */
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
    CHECK(run_text(vb, "SESSION_OPEN \"shared\"\nHALT\n") == 0);
    CHECK(run_text(va, "TX_BEGIN\nHALT\n") == 0);
    CHECK(run_text(va, "PUSH_CONST 0.5\nMEM_STORE \"deA\"\nHALT\n") == 0);
    CHECK(run_text(va, "TX_COMMIT\nHALT\n") == 0);
    CHECK(run_text(vb, "TX_BEGIN\nHALT\n") == 0);
    CHECK(run_text(vb, "PUSH_CONST 0.5\nMEM_STORE \"deB\"\nHALT\n") == 0);
    CHECK(run_text(vb, "TX_COMMIT\nHALT\n") == -1);
    CHECK(strstr(vm_error(vb), "conflicto") != NULL);
    CHECK(run_text(va, "SESSION_CLOSE\nHALT\n") == 0);
    CHECK(run_text(vb, "SESSION_CLOSE\nHALT\n") == 0);
    vm_destroy(va);
    vm_destroy(vb);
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
    test_vm_v2_ops();
    test_hybrid_replay_optimistic();
    test_bad_program();

    if (failures != 0) {
        fprintf(stderr, "%d test(s) fallaron\n", failures);
        return 1;
    }
    printf("test_vm: todos los tests pasaron\n");
    return 0;
}
