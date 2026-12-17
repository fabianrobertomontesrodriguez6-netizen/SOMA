#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#include "neuron.h"
#include "sim.h"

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

static void test_lif_silent_without_current(void)
{
    LIF n;
    lif_init(&n, 20.0, -70.0, -55.0, -75.0, 100.0);
    n.i_ext = 0.0;

    int spikes = 0;
    for (int k = 1; k <= 1000; ++k) {
        double t = (double)k * 0.1;
        lif_integrate(&n, 0.1);
        spikes += lif_check_spike(&n, t);
    }

    CHECK(spikes == 0);
    CHECK_NEAR(n.v, -70.0, 1e-9);
    CHECK_NEAR(n.t_last_spike, -1.0, 1e-12);
}

static void test_lif_single_step(void)
{
    LIF n;
    lif_init(&n, 20.0, -70.0, -55.0, -75.0, 100.0);
    n.i_ext = 250.0; /* R_m * I = 100 MOhm * 250 pA = 25 mV */

    lif_integrate(&n, 0.1);
    /* dv = (0.1 / 20) * (25 - 0) = 0.125 mV */
    CHECK_NEAR(n.v, -69.875, 1e-12);
    CHECK(lif_check_spike(&n, 0.1) == 0);
    CHECK_NEAR(n.v, -69.875, 1e-12);
}

static void test_lif_subthreshold_current(void)
{
    LIF n;
    lif_init(&n, 20.0, -70.0, -55.0, -75.0, 100.0);
    n.i_ext = 100.0; /* R_m * I = 10 mV: se queda en -60 mV, no cruza -55 */

    int spikes = 0;
    for (int k = 1; k <= 1000; ++k) {
        double t = (double)k * 0.1;
        lif_integrate(&n, 0.1);
        spikes += lif_check_spike(&n, t);
    }

    CHECK(spikes == 0);
    CHECK(n.v > -61.0 && n.v < -60.0);
}

static void test_lif_spikes_with_250pa(void)
{
    LIF n;
    lif_init(&n, 20.0, -70.0, -55.0, -75.0, 100.0);
    n.i_ext = 250.0;

    int spikes = 0;
    double first_spike = -1.0;
    for (int k = 1; k <= 1000; ++k) {
        double t = (double)k * 0.1;
        lif_integrate(&n, 0.1);
        if (lif_check_spike(&n, t)) {
            if (first_spike < 0.0) {
                first_spike = t;
            }
            spikes++;
            CHECK_NEAR(n.v, -75.0, 1e-12);
            CHECK_NEAR(n.t_last_spike, t, 1e-12);
        }
    }

    CHECK(spikes > 0);
    /* Primer cruce analitico: -20 * ln(1 - 15/25) ~= 18.3 ms */
    CHECK(first_spike > 10.0 && first_spike < 30.0);
}

static void test_izh_silent_without_current(void)
{
    Izhikevich n;
    izh_init(&n, 0.02, 0.2, -65.0, 8.0);
    n.i_ext = 0.0;

    int spikes = 0;
    for (int k = 1; k <= 1000; ++k) {
        double t = (double)k * 0.1;
        izh_integrate(&n, 0.1);
        spikes += izh_check_spike(&n, t);
    }

    CHECK(spikes == 0);
    CHECK_NEAR(n.v, -70.0, 1e-9);
    CHECK_NEAR(n.t_last_spike, -1.0, 1e-12);
}

static void test_izh_spikes_with_current(void)
{
    Izhikevich n;
    izh_init(&n, 0.02, 0.2, -65.0, 8.0);
    n.i_ext = 10.0;

    int spikes = 0;
    for (int k = 1; k <= 2000; ++k) {
        double t = (double)k * 0.1;
        izh_integrate(&n, 0.1);
        if (izh_check_spike(&n, t)) {
            spikes++;
            CHECK_NEAR(n.v, -65.0, 1e-12);
            CHECK_NEAR(n.t_last_spike, t, 1e-12);
        }
    }

    CHECK(spikes > 0);
}

static void test_izh_check_spike_direct(void)
{
    Izhikevich n;
    izh_init(&n, 0.02, 0.2, -65.0, 8.0);
    n.v = 29.9;
    n.u = -5.0;

    CHECK(izh_check_spike(&n, 1.5) == 0);
    n.v = 30.0;
    CHECK(izh_check_spike(&n, 1.5) == 1);
    CHECK_NEAR(n.v, -65.0, 1e-12);
    CHECK_NEAR(n.u, 3.0, 1e-12);
    CHECK_NEAR(n.t_last_spike, 1.5, 1e-12);
}

static void test_sim_csv_lif(void)
{
    FILE *f = tmpfile();
    CHECK(f != NULL);
    if (f == NULL) {
        return;
    }

    LIF n;
    lif_init(&n, 20.0, -70.0, -55.0, -75.0, 100.0);
    n.i_ext = 250.0;
    int spikes = sim_run_lif(f, &n, 100.0, 0.1);
    CHECK(spikes > 0);

    rewind(f);
    char line[256];
    CHECK(fgets(line, sizeof(line), f) != NULL);
    CHECK(strcmp(line, "time_ms,v_mv,spike\n") == 0);

    int rows = 0;
    int spike_rows = 0;
    while (fgets(line, sizeof(line), f) != NULL) {
        rows++;
        if (strstr(line, ",1\n") != NULL || strstr(line, ",1\r\n") != NULL) {
            spike_rows++;
        }
    }
    CHECK(rows == 1001);
    CHECK(spike_rows == spikes);
    fclose(f);
}

static void test_sim_csv_izh(void)
{
    FILE *f = tmpfile();
    CHECK(f != NULL);
    if (f == NULL) {
        return;
    }

    Izhikevich n;
    izh_init(&n, 0.02, 0.2, -65.0, 8.0);
    n.i_ext = 10.0;
    int spikes = sim_run_izh(f, &n, 200.0, 0.1);
    CHECK(spikes > 0);

    rewind(f);
    char line[256];
    CHECK(fgets(line, sizeof(line), f) != NULL);
    CHECK(strcmp(line, "time_ms,v_mv,spike\n") == 0);

    int spike_rows = 0;
    while (fgets(line, sizeof(line), f) != NULL) {
        if (strstr(line, ",1\n") != NULL || strstr(line, ",1\r\n") != NULL) {
            spike_rows++;
        }
    }
    CHECK(spike_rows == spikes);
    fclose(f);
}

static void test_adex_adaptation(void)
{
    AdEx quiet;
    adex_init(&quiet, 20.0, -70.0, -50.0, -60.0, 100.0, 2.0, 30.0, 2.0, 60.0);
    quiet.i_ext = 0.0;
    int spikes = 0;
    for (int k = 1; k <= 1000; ++k) {
        adex_integrate(&quiet, 0.1);
        spikes += adex_check_spike(&quiet, (double)k * 0.1);
    }
    CHECK(spikes == 0);
    CHECK(fabs(quiet.v + 70.0) < 0.01);

    /* Misma neurona con b=0 dispara mas que con b=200 (adaptacion). */
    int count_b0 = 0;
    int count_b200 = 0;
    AdEx n0;
    AdEx n200;
    adex_init(&n0, 20.0, -70.0, -50.0, -60.0, 100.0, 2.0, 30.0, 2.0, 0.0);
    adex_init(&n200, 20.0, -70.0, -50.0, -60.0, 100.0, 2.0, 30.0, 2.0, 200.0);
    n0.i_ext = 250.0;
    n200.i_ext = 250.0;
    for (int k = 1; k <= 1000; ++k) {
        double t = (double)k * 0.1;
        adex_integrate(&n0, 0.1);
        count_b0 += adex_check_spike(&n0, t);
        adex_integrate(&n200, 0.1);
        count_b200 += adex_check_spike(&n200, t);
    }
    CHECK(count_b0 > 0);
    CHECK(count_b200 < count_b0);
}

static void test_hh_rest_and_spikes(void)
{
    HodgkinHuxley rest;
    hh_init(&rest);
    rest.i_ext = 0.0;
    int spikes = 0;
    for (int k = 1; k <= 1000; ++k) {
        hh_integrate(&rest, 0.1);
        spikes += hh_check_spike(&rest, (double)k * 0.1);
    }
    CHECK(spikes == 0);
    CHECK(fabs(rest.v + 65.0) < 1.0);

    HodgkinHuxley n;
    hh_init(&n);
    n.i_ext = 10.0;
    spikes = 0;
    for (int k = 1; k <= 2000; ++k) {
        hh_integrate(&n, 0.1);
        spikes += hh_check_spike(&n, (double)k * 0.1);
    }
    CHECK(spikes == 14);

    /* El conteo no depende del dt: el cruce de 0 mV se busca en todos los
     * subpasos (antes, con dt 0.1, 19 spikes en 1 s frente a 69). */
    const double dts[] = {0.1, 0.05, 0.01};
    int counts[3];
    for (int d = 0; d < 3; ++d) {
        HodgkinHuxley m;
        hh_init(&m);
        m.i_ext = 10.0;
        counts[d] = 0;
        long steps = (long)(1000.0 / dts[d] + 0.5);
        for (long k = 1; k <= steps; ++k) {
            hh_integrate(&m, dts[d]);
            counts[d] += hh_check_spike(&m, (double)k * dts[d]);
        }
    }
    CHECK(counts[2] >= 68 && counts[2] <= 71);
    CHECK(abs(counts[0] - counts[2]) <= 1);
    CHECK(abs(counts[1] - counts[2]) <= 1);
}

static void test_multi2_soma_vs_dendrite(void)
{
    Multi2 soma;
    multi2_init(&soma, 20.0, -70.0, -55.0, -75.0, 100.0,
                20.0, -70.0, 100.0, 10.0);
    soma.i_soma = 250.0;
    int soma_spikes = 0;
    for (int k = 1; k <= 1000; ++k) {
        multi2_integrate(&soma, 0.1);
        soma_spikes += multi2_check_spike(&soma, (double)k * 0.1);
    }
    CHECK(soma_spikes > 0);

    Multi2 dend;
    multi2_init(&dend, 20.0, -70.0, -55.0, -75.0, 100.0,
                20.0, -70.0, 100.0, 10.0);
    dend.i_dend = 250.0;
    int dend_spikes = 0;
    for (int k = 1; k <= 1000; ++k) {
        multi2_integrate(&dend, 0.1);
        dend_spikes += multi2_check_spike(&dend, (double)k * 0.1);
    }
    /* La entrada dendritica llega atenuada por el acoplamiento. */
    CHECK(dend_spikes < soma_spikes);
}

static void test_lif_solvers_accuracy(void)
{
    /* v(10 ms) analitico con I=250 pA: -70 + 25*(1-exp(-10/20)). */
    double analytic = -70.0 + 25.0 * (1.0 - exp(-0.5));
    double err_euler, err_mid, err_rk4;
    {
        LIF n;
        lif_init(&n, 20.0, -70.0, -55.0, -75.0, 100.0);
        n.i_ext = 250.0;
        for (int k = 0; k < 100; ++k) lif_integrate(&n, 0.1);
        err_euler = fabs(n.v - analytic);
    }
    {
        LIF n;
        lif_init(&n, 20.0, -70.0, -55.0, -75.0, 100.0);
        n.i_ext = 250.0;
        for (int k = 0; k < 100; ++k) lif_integrate_midpoint_i(&n, 0.1, 250.0);
        err_mid = fabs(n.v - analytic);
    }
    {
        LIF n;
        lif_init(&n, 20.0, -70.0, -55.0, -75.0, 100.0);
        n.i_ext = 250.0;
        for (int k = 0; k < 100; ++k) lif_integrate_rk4_i(&n, 0.1, 250.0);
        err_rk4 = fabs(n.v - analytic);
    }
    CHECK(err_rk4 < err_mid);
    CHECK(err_mid < err_euler);
    CHECK(err_rk4 < 1e-3);
}

int main(void)
{
    test_lif_silent_without_current();
    test_lif_single_step();
    test_lif_subthreshold_current();
    test_lif_spikes_with_250pa();
    test_izh_silent_without_current();
    test_izh_spikes_with_current();
    test_izh_check_spike_direct();
    test_sim_csv_lif();
    test_sim_csv_izh();
    test_adex_adaptation();
    test_lif_solvers_accuracy();
    test_hh_rest_and_spikes();
    test_multi2_soma_vs_dendrite();

    if (failures != 0) {
        fprintf(stderr, "%d test(s) fallaron\n", failures);
        return 1;
    }
    printf("test_neuron: todos los tests pasaron\n");
    return 0;
}
