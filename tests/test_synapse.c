#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "neuron.h"
#include "sim.h"
#include "synapse.h"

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

static void test_lif_integrate_i(void)
{
    LIF a;
    LIF b;
    lif_init(&a, 20.0, -70.0, -55.0, -75.0, 100.0);
    lif_init(&b, 20.0, -70.0, -55.0, -75.0, 100.0);
    a.i_ext = 250.0;
    b.i_ext = 0.0;

    lif_integrate(&a, 0.1);
    lif_integrate_i(&b, 0.1, 250.0);
    CHECK_NEAR(a.v, b.v, 1e-12);
}

static void test_synapse_basic_delay(void)
{
    Synapse s;
    synapse_init(&s, 5.0, 1000.0, 0.0, 1);
    CHECK(s.scheduled == 0);
    CHECK_NEAR(s.pending, 0.0, 1e-12);

    synapse_schedule(&s, 10.0);
    CHECK(s.scheduled == 1);
    CHECK_NEAR(s.delivery_time, 15.0, 1e-12);
    CHECK_NEAR(s.pending, 1000.0, 1e-12);

    double g = -1.0;
    CHECK(synapse_deliver(&s, 15.0, &g) == 1);
    CHECK_NEAR(g, 1000.0, 1e-12);
    CHECK(s.scheduled == 0);
    CHECK_NEAR(s.pending, 0.0, 1e-12);
    CHECK(synapse_deliver(&s, 16.0, &g) == 0);

    /* Dos eventos antes de la entrega acumulan conductancia. */
    synapse_schedule(&s, 20.0);
    synapse_schedule(&s, 21.0);
    CHECK_NEAR(s.delivery_time, 25.0, 1e-12);
    CHECK_NEAR(s.pending, 2000.0, 1e-12);
    CHECK(synapse_deliver(&s, 25.0, &g) == 1);
    CHECK_NEAR(g, 2000.0, 1e-12);
    CHECK(s.scheduled == 0);
    CHECK_NEAR(s.pending, 0.0, 1e-12);
}

static void test_chemical_conductance_accumulation(void)
{
    /* Doble exponencial: al activar, g == g_rise y la conductancia vale 0;
     * al decaer g_rise mas rapido que g, la diferencia crece hacia el pico. */
    ChemicalSynapse c;
    chemical_init(&c, 5.0, 1000.0, 0.5, 10.0, 0.0, 1);

    chemical_activate(&c);
    chemical_activate(&c);
    chemical_activate(&c);
    CHECK_NEAR(chemical_conductance_ns(&c), 0.0, 1e-12);

    chemical_decay(&c, 1.0);
    CHECK(chemical_conductance_ns(&c) > 0.0);
}

static void test_chemical_delay_queue(void)
{
    ChemicalSynapse c;
    chemical_init(&c, 5.0, 1000.0, 0.5, 10.0, 0.0, 1);
    CHECK(c.pending_scheduled == 0);
    CHECK(c.pending_count == 0);
    CHECK(chemical_deliver(&c, 100.0) == 0);

    /* Nada se entrega antes del retardo, ni activa conductancia. */
    chemical_schedule(&c, 10.0);
    CHECK(c.pending_scheduled == 1);
    CHECK(c.pending_count == 1);
    CHECK_NEAR(c.pending_delivery_time, 15.0, 1e-12);
    CHECK(chemical_deliver(&c, 14.9) == 0);
    CHECK_NEAR(chemical_conductance_ns(&c), 0.0, 1e-12);

    /* Al vencer: activa una vez; la conductancia aun vale 0 (inicio de
     * la subida) y llega al pico nominal tras ~t_peak sin tocarla. */
    CHECK(chemical_deliver(&c, 15.0) == 1);
    CHECK(c.pending_scheduled == 0);
    CHECK_NEAR(chemical_conductance_ns(&c), 0.0, 1e-12);
    chemical_decay(&c, 1.577);
    CHECK_NEAR(chemical_conductance_ns(&c), 1000.0, 5.0);

    /* Dos spikes antes de la entrega se acumulan y se entregan juntos. */
    chemical_schedule(&c, 20.0);
    chemical_schedule(&c, 21.0);
    CHECK(c.pending_count == 2);
    CHECK_NEAR(c.pending_delivery_time, 25.0, 1e-12);
    CHECK(chemical_deliver(&c, 25.0) == 2);
    CHECK(c.pending_scheduled == 0);
}

static void test_chemical_stdp_signs_bounds_scale(void)
{
    ChemicalSynapse c;
    chemical_init(&c, 5.0, 1000.0, 0.5, 10.0, 0.0, 1);
    CHECK_NEAR(c.w, 0.5, 1e-12);

    /* Causal (pre antes que post, dt=5): potencia. */
    chemical_stdp(&c, 10.0, 15.0);
    CHECK_NEAR(c.w, 0.5 + 0.01 * exp(-5.0 / 20.0), 1e-12);

    /* Anticausal (post antes que pre, dt=-5): deprime. */
    c.w = 0.5;
    chemical_stdp(&c, 15.0, 10.0);
    CHECK_NEAR(c.w, 0.5 - 0.012 * exp(-5.0 / 30.0), 1e-12);

    /* Simultaneos: sin cambio. */
    {
        double w_antes = c.w;
        chemical_stdp(&c, 10.0, 10.0);
        CHECK_NEAR(c.w, w_antes, 1e-15);
    }

    /* Saturacion en ambos limites. */
    {
        int i;
        c.w = 0.5;
        for (i = 0; i < 2000; ++i) {
            chemical_stdp(&c, 10.0, 11.0); /* causal repetido */
        }
        CHECK_NEAR(c.w, 1.0, 1e-12);
        for (i = 0; i < 2000; ++i) {
            chemical_stdp(&c, 11.0, 10.0); /* anticausal repetido */
        }
        CHECK_NEAR(c.w, 0.001, 1e-12);
    }

    /* La conductancia pico escala con w/0.5. */
    {
        ChemicalSynapse d;
        chemical_init(&d, 5.0, 1000.0, 0.5, 10.0, 0.0, 1);
        d.w = 1.0;
        chemical_activate(&d);
        chemical_decay(&d, 1.577);
        CHECK_NEAR(chemical_conductance_ns(&d), 2000.0, 10.0);

        chemical_init(&d, 5.0, 1000.0, 0.5, 10.0, 0.0, 1);
        d.w = 0.25;
        chemical_activate(&d);
        chemical_decay(&d, 1.577);
        CHECK_NEAR(chemical_conductance_ns(&d), 500.0, 5.0);
    }
}

static void test_pair_basic_delayed(void)
{
    /* Test basic synapse with delay: pre spikeará, post spikeará después del retardo */
    PairConfig cfg;
    pair_config_default(&cfg);
    cfg.synapse_kind = SOMA_SYNAPSE_BASIC;
    cfg.conductance_ns = 1000.0;
    cfg.dt_ms = 0.1;
    cfg.duration_ms = 100.0;
    cfg.delay_ms = 5.0;
    cfg.pre_i_ext = 250.0;
    cfg.post_i_ext = 0.0;

    FILE *f = tmpfile();
    CHECK(f != NULL);
    if (f == NULL) {
        return;
    }

    PairResult res;
    int rc = sim_run_pair(f, &cfg, &res);
    CHECK(rc == 0);
    CHECK(res.pre_spikes > 0);
    /* Post should spike with sufficient conductance after the delay */
    CHECK(res.post_spikes > 0);
    /* Delay should be visible: post first spike should be after pre first spike + delay */
    CHECK(res.post_first_spike >= res.pre_first_spike + cfg.delay_ms * 0.8);
    /* Sin STDP en la sinapsis basic: el peso chemical queda a 0. */
    CHECK_NEAR(res.chem_weight, 0.0, 1e-15);

    rewind(f);
    char line[256];
    CHECK(fgets(line, sizeof(line), f) != NULL);
    CHECK(strcmp(line, "time_ms,v_pre_mv,v_post_mv,g_syn_ns,pre_spike,post_spike\n") == 0);
    fclose(f);

    /* Sin conductancia la post no dispara. */
    PairConfig silent = cfg;
    silent.synapse_kind = SOMA_SYNAPSE_BASIC;
    silent.conductance_ns = 0.0;
    FILE *f2 = tmpfile();
    CHECK(f2 != NULL);
    if (f2 != NULL) {
        PairResult res2;
        CHECK(sim_run_pair(f2, &silent, &res2) == 0);
        CHECK(res2.pre_spikes > 0);
        /* With zero conductance, post should not spike */
        CHECK(res2.post_spikes == 0);
        fclose(f2);
    }
}

static void test_pair_chemical_delayed(void)
{
    /* Test that chemical synapse structure works: pre spikes occur,
       delay is recorded, and conductance accumulates.
       Full post-spike behavior depends on parameter tuning. */
    PairConfig cfg;
    pair_config_default(&cfg);
    cfg.synapse_kind = SOMA_SYNAPSE_CHEMICAL;
    cfg.conductance_ns = 1000.0;
    cfg.dt_ms = 0.1;
    cfg.duration_ms = 100.0;
    cfg.delay_ms = 5.0;
    cfg.tau_rise_ms = 0.5;
    cfg.tau_decay_ms = 10.0;
    cfg.pre_i_ext = 250.0;
    cfg.post_i_ext = 0.0;

    FILE *f = tmpfile();
    CHECK(f != NULL);
    if (f == NULL) {
        return;
    }

    PairResult res;
    int rc = sim_run_pair(f, &cfg, &res);
    CHECK(rc == 0);
    /* Pre spikes should occur with chemical synapse */
    CHECK(res.pre_spikes > 0);
    /* El retardo chemical manda: el post no dispara antes de pre+delay. */
    CHECK(res.post_spikes > 0);
    CHECK(res.post_first_spike >= res.pre_first_spike + cfg.delay_ms * 0.9);
    /* STDP cableado en el bucle: predominio causal -> peso por encima
     * del inicial (0.5) y dentro de los limites duros [0.001, 1.0]. */
    CHECK(res.chem_weight > 0.5);
    CHECK(res.chem_weight <= 1.0);

    rewind(f);
    char line[256];
    CHECK(fgets(line, sizeof(line), f) != NULL);
    CHECK(strcmp(line, "time_ms,v_pre_mv,v_post_mv,g_syn_ns,pre_spike,post_spike\n") == 0);
    fclose(f);
}

static void test_pair_lif_params(void)
{
    PairConfig cfg;
    pair_config_default(&cfg);
    cfg.synapse_kind = SOMA_SYNAPSE_BASIC;
    cfg.conductance_ns = 1000.0;

    PairResult base;
    FILE *f = tmpfile();
    CHECK(f != NULL);
    if (f == NULL) return;
    CHECK(sim_run_pair(f, &cfg, &base) == 0);
    CHECK(base.pre_first_spike > 0.0);
    fclose(f);

    /* tau_m pre menor: carga mas rapido y dispara antes. */
    PairConfig fast = cfg;
    fast.pre_params.tau_m = 5.0;
    PairResult fast_r;
    f = tmpfile();
    CHECK(f != NULL);
    if (f == NULL) return;
    CHECK(sim_run_pair(f, &fast, &fast_r) == 0);
    CHECK(fast_r.pre_first_spike < base.pre_first_spike);
    fclose(f);

    /* tau_m invalido -> -1. */
    PairConfig bad = cfg;
    bad.post_params.tau_m = 0.0;
    f = tmpfile();
    CHECK(f != NULL);
    if (f == NULL) return;
    CHECK(sim_run_pair(f, &bad, NULL) == -1);
    fclose(f);
}

/* Lee un fichero de spikes de una neurona: cabecera "time_ms" y luego un
 * tiempo por linea, estrictamente creciente y sin comas. Devuelve filas. */
static int check_single_spike_file(FILE *f, double *first_t)
{
    char line[256];
    int rows = 0;
    double prev = 0.0;

    rewind(f);
    CHECK(fgets(line, sizeof(line), f) != NULL);
    CHECK(strcmp(line, "time_ms\n") == 0);
    if (first_t != NULL) {
        *first_t = -1.0;
    }
    while (fgets(line, sizeof(line), f) != NULL) {
        double t = strtod(line, NULL);
        CHECK(t > prev);
        CHECK(strchr(line, ',') == NULL);
        if (rows == 0 && first_t != NULL) {
            *first_t = t;
        }
        prev = t;
        rows++;
    }
    return rows;
}

static void test_spikes_only_modes(void)
{
    char line[256];

    /* LIF: el conteo en modo spikes coincide con el modo completo. */
    {
        LIF full_n;
        LIF spk_n;
        lif_init(&full_n, 20.0, -70.0, -55.0, -75.0, 100.0);
        lif_init(&spk_n, 20.0, -70.0, -55.0, -75.0, 100.0);
        full_n.i_ext = 250.0;
        spk_n.i_ext = 250.0;

        FILE *ff = tmpfile();
        FILE *fs = tmpfile();
        CHECK(ff != NULL && fs != NULL);
        if (ff != NULL && fs != NULL) {
            int full = sim_run_lif_ex(ff, &full_n, 100.0, 0.1, 0);
            int spk = sim_run_lif_ex(fs, &spk_n, 100.0, 0.1, 1);
            CHECK(full > 0);
            CHECK(spk == full);
            CHECK(check_single_spike_file(fs, NULL) == spk);
        }
        if (ff != NULL) fclose(ff);
        if (fs != NULL) fclose(fs);
    }

    /* LIF silenciosa: solo la cabecera. */
    {
        LIF n;
        lif_init(&n, 20.0, -70.0, -55.0, -75.0, 100.0);
        n.i_ext = 0.0;
        FILE *f = tmpfile();
        CHECK(f != NULL);
        if (f != NULL) {
            CHECK(sim_run_lif_ex(f, &n, 100.0, 0.1, 1) == 0);
            rewind(f);
            CHECK(fgets(line, sizeof(line), f) != NULL);
            CHECK(strcmp(line, "time_ms\n") == 0);
            CHECK(fgets(line, sizeof(line), f) == NULL);
            fclose(f);
        }
    }

    /* Izhikevich: conteo y filas coinciden. */
    {
        Izhikevich n;
        izh_init(&n, 0.02, 0.2, -65.0, 8.0);
        n.v = -70.0;
        n.i_ext = 10.0;
        FILE *f = tmpfile();
        CHECK(f != NULL);
        if (f != NULL) {
            int spk = sim_run_izh_ex(f, &n, 200.0, 0.1, 1);
            CHECK(spk > 0);
            CHECK(check_single_spike_file(f, NULL) == spk);
            fclose(f);
        }
    }

    /* Par (basic y chemical): las sumas por columna igualan PairResult. */
    {
        int kind;
        for (kind = 0; kind <= 1; ++kind) {
            PairConfig cfg;
            pair_config_default(&cfg);
            cfg.synapse_kind = kind;
            cfg.conductance_ns = 1000.0;
            cfg.dt_ms = 0.1;
            cfg.duration_ms = 100.0;
            cfg.delay_ms = 5.0;
            cfg.pre_i_ext = 250.0;
            cfg.post_i_ext = 0.0;
            cfg.tau_rise_ms = 0.5;
            cfg.tau_decay_ms = 10.0;

            FILE *f = tmpfile();
            CHECK(f != NULL);
            if (f == NULL) {
                continue;
            }
            PairResult res;
            CHECK(sim_run_pair_ex(f, &cfg, &res, 1) == 0);
            CHECK(res.pre_spikes > 0);
            CHECK(res.post_spikes > 0);

            rewind(f);
            CHECK(fgets(line, sizeof(line), f) != NULL);
            CHECK(strcmp(line, "time_ms,pre_spike,post_spike\n") == 0);

            int sum_pre = 0;
            int sum_post = 0;
            int rows = 0;
            double prev = 0.0;
            while (fgets(line, sizeof(line), f) != NULL) {
                double t;
                int p;
                int q;
                CHECK(sscanf(line, "%lf,%d,%d", &t, &p, &q) == 3);
                CHECK(t > prev);
                CHECK(p == 0 || p == 1);
                CHECK(q == 0 || q == 1);
                CHECK(p == 1 || q == 1);
                prev = t;
                sum_pre += p;
                sum_post += q;
                rows++;
            }
            CHECK(rows > 0);
            CHECK(sum_pre == res.pre_spikes);
            CHECK(sum_post == res.post_spikes);
            fclose(f);
        }
    }
}

static void test_network_modes(void)
{
    char line[256];

    NetworkConfig cfg;
    network_config_default(&cfg);
    cfg.n_neurons = 20;
    cfg.duration_ms = 100.0;
    cfg.dt_ms = 0.1;
    cfg.i_ext_pa = 250.0;
    cfg.driven_fraction = 1.0;
    cfg.delay_ms = 5.0;
    cfg.conductance_ns = 50.0;
    cfg.reversal_mv = 0.0;
    cfg.tau_rise_ms = 0.5;
    cfg.tau_decay_ms = 5.0;
    cfg.connect_prob = 0.2;
    cfg.seed = 7;
    cfg.synapse_kind = SOMA_SYNAPSE_CHEMICAL;
    cfg.inhibitory_delay_ms = 2.0;
    cfg.inhibitory_tau_rise_ms = 0.3;
    cfg.inhibitory_tau_decay_ms = 3.0;

    /* Chemical: reproducible con la misma semilla y salida por eventos. */
    long expected_syn = -1;
    long expected_spikes = -1;
    {
        int rep;
        for (rep = 0; rep < 2; ++rep) {
            FILE *f = tmpfile();
            CHECK(f != NULL);
            if (f == NULL) continue;
            NetworkResult r;
            CHECK(sim_run_network(f, &cfg, &r) == 0);
            CHECK(r.n_neurons == 20);
            CHECK(r.n_synapses > 0);
            CHECK(r.total_spikes > 0);
            if (rep == 0) {
                expected_syn = r.n_synapses;
                expected_spikes = r.total_spikes;
                rewind(f);
                CHECK(fgets(line, sizeof(line), f) != NULL);
                CHECK(strcmp(line, "time_ms,neuron\n") == 0);
                long rows = 0;
                double prev_t = 0.0;
                while (fgets(line, sizeof(line), f) != NULL) {
                    double t;
                    int id;
                    CHECK(sscanf(line, "%lf,%d", &t, &id) == 2);
                    CHECK(t >= prev_t);
                    CHECK(id >= 0 && id < 20);
                    prev_t = t;
                    rows++;
                }
                CHECK(rows == r.total_spikes);
            } else {
                CHECK(r.n_synapses == expected_syn);
                CHECK(r.total_spikes == expected_spikes);
            }
            fclose(f);
        }
    }

    /* Basic: misma conectividad (misma semilla), sin STDP pero corre. */
    {
        NetworkConfig b = cfg;
        b.synapse_kind = SOMA_SYNAPSE_BASIC;
        FILE *f = tmpfile();
        CHECK(f != NULL);
        if (f != NULL) {
            NetworkResult r;
            CHECK(sim_run_network(f, &b, &r) == 0);
            CHECK(r.n_synapses == expected_syn);
            fclose(f);
        }
    }

    /* Sin conduccion ni conexiones: solo la cabecera, cero spikes. */
    {
        NetworkConfig z = cfg;
        z.connect_prob = 0.0;
        z.driven_fraction = 0.0;
        FILE *f = tmpfile();
        CHECK(f != NULL);
        if (f != NULL) {
            NetworkResult r;
            CHECK(sim_run_network(f, &z, &r) == 0);
            CHECK(r.n_synapses == 0);
            CHECK(r.total_spikes == 0);
            rewind(f);
            CHECK(fgets(line, sizeof(line), f) != NULL);
            CHECK(fgets(line, sizeof(line), f) == NULL);
            fclose(f);
        }
    }

    /* Heterogeneidad: sin sinapsis, los conteos por neurona no son iguales. */
    {
        NetworkConfig h = cfg;
        h.connect_prob = 0.0;
        h.i_ext_spread = 0.9;
        h.tau_spread = 0.6;
        FILE *f = tmpfile();
        CHECK(f != NULL);
        if (f != NULL) {
            NetworkResult r;
            CHECK(sim_run_network(f, &h, &r) == 0);
            int counts[20];
            int i;
            for (i = 0; i < 20; ++i) counts[i] = 0;
            rewind(f);
            CHECK(fgets(line, sizeof(line), f) != NULL);
            while (fgets(line, sizeof(line), f) != NULL) {
                double t;
                int id;
                CHECK(sscanf(line, "%lf,%d", &t, &id) == 2);
                if (id >= 0 && id < 20) counts[id]++;
            }
            int mn = counts[0];
            int mx = counts[0];
            for (i = 1; i < 20; ++i) {
                if (counts[i] < mn) mn = counts[i];
                if (counts[i] > mx) mx = counts[i];
            }
            CHECK(mx > mn);
            fclose(f);
        }
    }

    /* Parametros LIF base de red: umbral menor (-65) -> mas spikes. */
    {
        NetworkConfig base = cfg;
        base.connect_prob = 0.0;
        base.i_ext_spread = 0.0;
        base.tau_spread = 0.0;
        NetworkResult r45;
        NetworkResult r65;
        FILE *f45 = tmpfile();
        FILE *f65 = tmpfile();
        CHECK(f45 != NULL && f65 != NULL);
        if (f45 != NULL && f65 != NULL) {
            NetworkConfig low = base;
            low.lif_params.v_thresh = -65.0;
            CHECK(sim_run_network(f45, &base, &r45) == 0);
            CHECK(sim_run_network(f65, &low, &r65) == 0);
            CHECK(r65.total_spikes > r45.total_spikes);
        }
        if (f45 != NULL) fclose(f45);
        if (f65 != NULL) fclose(f65);
    }

    /* Balance E/I: misma conectividad, menos spikes que solo-excitatoria. */
    {
        NetworkConfig ei;
        network_config_default(&ei);
        ei.n_neurons = 200;
        ei.duration_ms = 100.0;
        ei.dt_ms = 0.1;
        ei.i_ext_pa = 250.0;
        ei.driven_fraction = 0.1;
        ei.delay_ms = 5.0;
        ei.conductance_ns = 50.0;
        ei.reversal_mv = 0.0;
        ei.tau_rise_ms = 0.5;
        ei.tau_decay_ms = 5.0;
        ei.connect_prob = 0.05;
        ei.seed = 3;
        ei.synapse_kind = SOMA_SYNAPSE_CHEMICAL;
        ei.inhibitory_delay_ms = 2.0;
        ei.inhibitory_tau_rise_ms = 0.3;
        ei.inhibitory_tau_decay_ms = 3.0;
        ei.inhibitory_reversal_mv = -80.0;
        ei.inhibitory_conductance_ns = 150.0;

        NetworkResult exc_r;
        NetworkResult bal_r;
        FILE *fe = tmpfile();
        FILE *fb = tmpfile();
        CHECK(fe != NULL && fb != NULL);
        if (fe != NULL && fb != NULL) {
            NetworkConfig exc = ei;
            exc.inhibitory_fraction = 0.0;
            NetworkConfig bal = ei;
            bal.inhibitory_fraction = 0.5;
            CHECK(sim_run_network(fe, &exc, &exc_r) == 0);
            CHECK(sim_run_network(fb, &bal, &bal_r) == 0);
            CHECK(bal_r.n_synapses == exc_r.n_synapses);
            CHECK(bal_r.total_spikes < exc_r.total_spikes);
        }
        if (fe != NULL) fclose(fe);
        if (fb != NULL) fclose(fb);
    }

    /* Configuraciones invalidas -> -1. */
    {
        NetworkConfig bad;
        FILE *f = tmpfile();
        CHECK(f != NULL);
        if (f != NULL) {
            bad = cfg; bad.n_neurons = 0;
            CHECK(sim_run_network(f, &bad, NULL) == -1);
            bad = cfg; bad.connect_prob = 1.5;
            CHECK(sim_run_network(f, &bad, NULL) == -1);
            bad = cfg; bad.driven_fraction = 1.5;
            CHECK(sim_run_network(f, &bad, NULL) == -1);
            bad = cfg; bad.tau_decay_ms = bad.tau_rise_ms;
            CHECK(sim_run_network(f, &bad, NULL) == -1);
            bad = cfg; bad.inhibitory_fraction = 1.5;
            CHECK(sim_run_network(f, &bad, NULL) == -1);
            fclose(f);
        }
    }
}

static void test_noise_and_adaptation(void)
{
    NetworkConfig cfg;
    network_config_default(&cfg);
    cfg.n_neurons = 50;
    cfg.duration_ms = 100.0;
    cfg.dt_ms = 0.1;
    cfg.i_ext_pa = 250.0;
    cfg.driven_fraction = 1.0;
    cfg.connect_prob = 0.0;
    cfg.inhibitory_fraction = 0.0;
    cfg.i_ext_spread = 0.0;
    cfg.tau_spread = 0.0;
    cfg.conductance_spread = 0.0;
    cfg.seed = 5;

    NetworkResult base_r;
    NetworkResult noise_r1;
    NetworkResult noise_r2;
    NetworkResult adapt_r;
    FILE *f;

    f = tmpfile(); CHECK(f != NULL); if (f == NULL) return;
    CHECK(sim_run_network(f, &cfg, &base_r) == 0);
    CHECK(base_r.total_spikes == 200); /* 50 neuronas x 4 tónicas */
    fclose(f);

    /* Ruido: determinista con la misma semilla. */
    {
        NetworkConfig noisy = cfg;
        noisy.noise_sigma_pa = 100.0;
        f = tmpfile(); CHECK(f != NULL); if (f == NULL) return;
        CHECK(sim_run_network(f, &noisy, &noise_r1) == 0);
        fclose(f);
        f = tmpfile(); CHECK(f != NULL); if (f == NULL) return;
        CHECK(sim_run_network(f, &noisy, &noise_r2) == 0);
        fclose(f);
        CHECK(noise_r1.total_spikes == noise_r2.total_spikes);
    }

    /* Adaptación fuerte por spike: suprime la tasa tónica. */
    {
        NetworkConfig adapted = cfg;
        adapted.adapt_step_pa = 200.0;
        adapted.adapt_tau_ms = 100.0;
        f = tmpfile(); CHECK(f != NULL); if (f == NULL) return;
        CHECK(sim_run_network(f, &adapted, &adapt_r) == 0);
        fclose(f);
        CHECK(adapt_r.total_spikes < base_r.total_spikes);
    }

    /* Sigma negativa -> -1. */
    {
        NetworkConfig bad = cfg;
        bad.noise_sigma_pa = -1.0;
        f = tmpfile(); CHECK(f != NULL); if (f == NULL) return;
        CHECK(sim_run_network(f, &bad, NULL) == -1);
        fclose(f);
    }
}

/* Preset balanceado calibrado (ver Documento M5/balance): heterogeneidad
 * + inhibicion rapida contienen la avalancha frente a solo-excitatoria
 * con la misma conectividad. */
static void test_network_balanced_preset(void)
{
    NetworkConfig cfg;
    network_config_default(&cfg);
    cfg.n_neurons = 1000;
    cfg.duration_ms = 200.0;
    cfg.dt_ms = 0.1;
    cfg.i_ext_pa = 115.0;
    cfg.driven_fraction = 1.0;
    cfg.delay_ms = 5.0;
    cfg.conductance_ns = 1.5;
    cfg.reversal_mv = 0.0;
    cfg.tau_rise_ms = 0.5;
    cfg.tau_decay_ms = 5.0;
    cfg.connect_prob = 0.01;
    cfg.inhibitory_fraction = 0.2;
    cfg.inhibitory_reversal_mv = -80.0;
    cfg.inhibitory_conductance_ns = 4.5;
    cfg.inhibitory_delay_ms = 2.0;
    cfg.inhibitory_tau_rise_ms = 0.3;
    cfg.inhibitory_tau_decay_ms = 3.0;
    cfg.i_ext_spread = 0.5;
    cfg.tau_spread = 0.3;
    cfg.conductance_spread = 0.5;
    cfg.seed = 1;
    cfg.synapse_kind = SOMA_SYNAPSE_CHEMICAL;

    NetworkResult bal;
    NetworkResult exc;
    FILE *fb = tmpfile();
    FILE *fe = tmpfile();
    CHECK(fb != NULL && fe != NULL);
    if (fb == NULL || fe == NULL) {
        return;
    }
    NetworkConfig only_exc = cfg;
    only_exc.inhibitory_fraction = 0.0;
    CHECK(sim_run_network(fe, &only_exc, &exc) == 0);
    CHECK(sim_run_network(fb, &cfg, &bal) == 0);
    CHECK(bal.n_synapses == exc.n_synapses);
    CHECK(bal.n_synapses == 10056);
    CHECK(bal.total_spikes > 5000);
    CHECK(bal.total_spikes < exc.total_spikes);
    fclose(fb);
    fclose(fe);
}

static void test_nmda_block_and_pair(void)
{
    /* Bloqueo Mg2+: a igual estado, la corriente NMDA a -20 mV es la
     * fraccion B(-20) de la AMPA equivalente. */
    ChemicalSynapse ctrl;
    ChemicalSynapse nmda;
    chemical_init(&ctrl, 0.0, 1000.0, 0.5, 5.0, 0.0, 1);
    chemical_init(&nmda, 0.0, 1000.0, 0.5, 5.0, 0.0, 1);
    nmda.nmda = 1;
    chemical_activate(&ctrl);
    chemical_activate(&nmda);
    chemical_decay(&ctrl, 1.577);
    chemical_decay(&nmda, 1.577);
    double i_ctrl = chemical_current_pa(&ctrl, -20.0);
    double i_nmda = chemical_current_pa(&nmda, -20.0);
    double block = 1.0 / (1.0 + exp(1.24) / 3.57);
    CHECK(i_ctrl > 0.0);
    CHECK_NEAR(i_nmda / i_ctrl, block, 1e-9);

    /* Par NMDA (taus lentos 50/100): el pico llega mucho despues. */
    PairConfig cfg;
    pair_config_default(&cfg);
    cfg.synapse_kind = SOMA_SYNAPSE_NMDA;
    cfg.tau_rise_ms = 50.0;
    cfg.tau_decay_ms = 100.0;
    FILE *f = tmpfile();
    CHECK(f != NULL);
    if (f == NULL) return;
    PairResult res;
    CHECK(sim_run_pair(f, &cfg, &res) == 0);
    fclose(f);
    CHECK(res.pre_spikes == 4);
    CHECK(res.post_spikes > 0);
    CHECK(res.post_first_spike > res.pre_first_spike + 20.0);
}

static void test_gaba_electrical_dopamine_pair(void)
{
    PairResult res;
    FILE *f;

    /* GABA-A: preset del nucleo (reversal -80) -> el post nunca dispara. */
    {
        PairConfig cfg;
        pair_config_default(&cfg);
        cfg.synapse_kind = SOMA_SYNAPSE_GABAA;
        f = tmpfile();
        CHECK(f != NULL);
        if (f == NULL) return;
        CHECK(sim_run_pair(f, &cfg, &res) == 0);
        fclose(f);
        CHECK(res.pre_spikes == 4);
        CHECK(res.post_spikes == 0);
    }

    /* GABA-B: preset lento (-90, 50/100) -> tampoco. */
    {
        PairConfig cfg;
        pair_config_default(&cfg);
        cfg.synapse_kind = SOMA_SYNAPSE_GABAB;
        f = tmpfile();
        CHECK(f != NULL);
        if (f == NULL) return;
        CHECK(sim_run_pair(f, &cfg, &res) == 0);
        fclose(f);
        CHECK(res.post_spikes == 0);
    }

    /* Electrica bidireccional (g=5): acoplar carga al presinaptico
     * (4->3 spikes) y al postsinaptico en sentido inverso (4->3). */
    {
        PairConfig cfg;
        pair_config_default(&cfg);
        cfg.synapse_kind = SOMA_SYNAPSE_ELECTRICAL;
        cfg.conductance_ns = 5.0;
        f = tmpfile();
        CHECK(f != NULL);
        if (f == NULL) return;
        CHECK(sim_run_pair(f, &cfg, &res) == 0);
        fclose(f);
        CHECK(res.pre_spikes == 3);
        CHECK(res.post_spikes == 0);

        PairConfig rev = cfg;
        rev.pre_i_ext = 0.0;
        rev.post_i_ext = 250.0;
        f = tmpfile();
        CHECK(f != NULL);
        if (f == NULL) return;
        CHECK(sim_run_pair(f, &rev, &res) == 0);
        fclose(f);
        CHECK(res.post_spikes == 3);
        CHECK(res.pre_spikes == 0);
    }

    /* Dopamina: factor 0 congela el peso; mayor factor, mas peso final. */
    {
        double w[3];
        double factors[3] = {0.0, 1.0, 3.0};
        int k;
        for (k = 0; k < 3; ++k) {
            PairConfig cfg;
            pair_config_default(&cfg);
            cfg.dopamine = factors[k];
            f = tmpfile();
            CHECK(f != NULL);
            if (f == NULL) return;
            PairResult r;
            CHECK(sim_run_pair(f, &cfg, &r) == 0);
            fclose(f);
            w[k] = r.chem_weight;
        }
        CHECK_NEAR(w[0], 0.5, 1e-12);
        CHECK(w[1] > 0.5);
        CHECK(w[2] > w[1]);
    }
}

static void test_triplet_bcm_unit(void)
{
    ChemicalSynapse s;
    chemical_init(&s, 0.0, 1000.0, 0.5, 5.0, 0.0, 1);

    /* Triplet: con r_post2=1 (rafaga reciente) la potenciacion post
     * es el doble que sin ella, a igual r_pre. */
    s.r_pre = 1.0;
    s.r_post2 = 1.0;
    chemical_triplet_post(&s);
    double w_burst = s.w;
    chemical_init(&s, 0.0, 1000.0, 0.5, 5.0, 0.0, 1);
    s.r_pre = 1.0;
    chemical_triplet_post(&s);
    CHECK_NEAR(w_burst - 0.5, 2.0 * (s.w - 0.5), 1e-12);

    /* Triplet pre deprime en funcion de r_post. */
    chemical_init(&s, 0.0, 1000.0, 0.5, 5.0, 0.0, 1);
    s.r_post = 1.0;
    chemical_triplet_pre(&s);
    CHECK(s.w < 0.5);
    CHECK_NEAR(s.r_pre, 1.0, 1e-12);

    /* BCM: actividad sobre el umbral potencia; bajo el umbral deprime. */
    chemical_init(&s, 0.0, 1000.0, 0.5, 5.0, 0.0, 1);
    chemical_bcm_post(&s, 1.0, 2.0, 1.0); /* 0.001*1*2*(2-1) = +0.002 */
    CHECK_NEAR(s.w, 0.502, 1e-12);
    chemical_bcm_post(&s, 1.0, 0.5, 1.0); /* 0.001*1*0.5*(-0.5) */
    CHECK_NEAR(s.w, 0.502 - 0.00025, 1e-12);
}

static void test_topologies_counts(void)
{
    struct { int topology; double param; } cases[5] = {
        {SOMA_TOPOLOGY_RANDOM, 0.0},
        {SOMA_TOPOLOGY_SPATIAL, 0.1},
        {SOMA_TOPOLOGY_SMALLWORLD, 0.1},
        {SOMA_TOPOLOGY_SCALE_FREE, 0.0},
        {SOMA_TOPOLOGY_LAYERED, 4.0},
    };
    long counts[5];
    int c;
    for (c = 0; c < 5; ++c) {
        NetworkConfig cfg;
        network_config_default(&cfg);
        cfg.n_neurons = 200;
        cfg.duration_ms = 10.0;
        cfg.dt_ms = 0.1;
        cfg.i_ext_pa = 0.0;
        cfg.connect_prob = 0.02;
        cfg.seed = 3;
        cfg.topology = cases[c].topology;
        cfg.topo_param = cases[c].param;
        FILE *f = tmpfile();
        CHECK(f != NULL);
        if (f == NULL) return;
        NetworkResult r;
        CHECK(sim_run_network(f, &cfg, &r) == 0);
        fclose(f);
        counts[c] = r.n_synapses;
        CHECK(r.n_synapses > 0);
    }
    /* smallworld: 200 nodos x 2 vecinos (k=round(.02*200)=4, half=2) = 400.
     * scalefree (m=2): clique inicial 3 nodos (6) + 197x2 = 400. */
    CHECK(counts[2] == 400);
    CHECK(counts[3] == 400);
    /* spatial y layered recortan pares frente a la aleatoria (p=.02). */
    CHECK(counts[1] < counts[0]);
    CHECK(counts[4] < counts[0]);
}

static void test_homeostasis_and_pruning(void)
{
    NetworkConfig cfg;
    network_config_default(&cfg);
    cfg.n_neurons = 50;
    /* Ventana larga: el estimador (tau=1000 ms) necesita tiempo para
     * superar el objetivo antes de que el offset crezca. */
    cfg.duration_ms = 2000.0;
    cfg.dt_ms = 0.1;
    cfg.i_ext_pa = 250.0;
    cfg.driven_fraction = 1.0;
    cfg.connect_prob = 0.0;
    cfg.inhibitory_fraction = 0.0;
    cfg.i_ext_spread = 0.0;
    cfg.tau_spread = 0.0;
    cfg.conductance_spread = 0.0;

    NetworkResult plain;
    NetworkResult homeo;
    FILE *f = tmpfile();
    CHECK(f != NULL);
    if (f == NULL) return;
    CHECK(sim_run_network(f, &cfg, &plain) == 0);
    fclose(f);

    NetworkConfig hc = cfg;
    hc.homeo_target_hz = 10.0;
    hc.homeo_eta = 0.5;
    hc.homeo_tau_ms = 1000.0;
    f = tmpfile();
    CHECK(f != NULL);
    if (f == NULL) return;
    CHECK(sim_run_network(f, &hc, &homeo) == 0);
    fclose(f);
    CHECK(plain.total_spikes > 0);
    CHECK(homeo.total_spikes < plain.total_spikes);

    /* Poda: umbral por encima del peso inicial (0.5) -> en el primer
     * periodo se podan todas las sinapsis recurrentes. */
    NetworkConfig pc;
    network_config_default(&pc);
    pc.n_neurons = 100;
    pc.duration_ms = 100.0;
    pc.dt_ms = 0.1;
    pc.i_ext_pa = 250.0;
    pc.driven_fraction = 1.0;
    pc.connect_prob = 0.1;
    pc.seed = 1;
    NetworkResult unpruned;
    NetworkResult pruned;
    f = tmpfile();
    CHECK(f != NULL);
    if (f == NULL) return;
    CHECK(sim_run_network(f, &pc, &unpruned) == 0);
    fclose(f);
    NetworkConfig with_prune = pc;
    with_prune.prune_period_steps = 100;
    with_prune.prune_w_threshold = 0.6;
    f = tmpfile();
    CHECK(f != NULL);
    if (f == NULL) return;
    CHECK(sim_run_network(f, &with_prune, &pruned) == 0);
    fclose(f);
    CHECK(pruned.n_synapses == unpruned.n_synapses);
    CHECK(pruned.total_spikes < unpruned.total_spikes);
}

static void test_correlated_noise(void)
{
    NetworkConfig cfg;
    network_config_default(&cfg);
    cfg.n_neurons = 100;
    cfg.duration_ms = 200.0;
    cfg.dt_ms = 0.1;
    cfg.i_ext_pa = 115.0;
    cfg.driven_fraction = 1.0;
    cfg.connect_prob = 0.01;
    cfg.conductance_ns = 1.5;
    cfg.inhibitory_conductance_ns = 4.5;
    cfg.noise_sigma_pa = 150.0;
    cfg.adapt_step_pa = 25.0;
    cfg.adapt_tau_ms = 80.0;
    cfg.seed = 1;

    NetworkResult r_indep1;
    NetworkResult r_indep2;
    NetworkResult r_corr1;
    NetworkResult r_corr2;
    FILE *f = tmpfile();
    CHECK(f != NULL);
    if (f == NULL) return;
    CHECK(sim_run_network(f, &cfg, &r_indep1) == 0);
    fclose(f);
    f = tmpfile();
    CHECK(f != NULL);
    if (f == NULL) return;
    CHECK(sim_run_network(f, &cfg, &r_indep2) == 0);
    fclose(f);
    CHECK(r_indep1.total_spikes == r_indep2.total_spikes);
    CHECK(r_indep1.total_spikes > 0);

    NetworkConfig cc = cfg;
    cc.corr_noise_frac = 0.5;
    f = tmpfile();
    CHECK(f != NULL);
    if (f == NULL) return;
    CHECK(sim_run_network(f, &cc, &r_corr1) == 0);
    fclose(f);
    f = tmpfile();
    CHECK(f != NULL);
    if (f == NULL) return;
    CHECK(sim_run_network(f, &cc, &r_corr2) == 0);
    fclose(f);
    CHECK(r_corr1.total_spikes == r_corr2.total_spikes);
    CHECK(r_corr1.total_spikes > 0);

    /* Fraccion fuera de [0,1]: configuracion invalida. */
    NetworkConfig bad = cfg;
    bad.corr_noise_frac = 1.5;
    f = tmpfile();
    CHECK(f != NULL);
    if (f == NULL) return;
    NetworkResult dummy;
    CHECK(sim_run_network(f, &bad, &dummy) != 0);
    fclose(f);
}

static void test_solver_pair_network(void)
{
    /* Par con RK4 (corriente congelada por paso): corre y dispara. */
    PairConfig pcfg;
    pair_config_default(&pcfg);
    pcfg.solver = SOMA_SOLVER_RK4;
    PairResult pres;
    FILE *f = tmpfile();
    CHECK(f != NULL);
    if (f == NULL) return;
    CHECK(sim_run_pair(f, &pcfg, &pres) == 0);
    fclose(f);
    CHECK(pres.pre_spikes == 4);
    CHECK(pres.post_spikes > 0);

    /* Red con midpoint: determinista y con spikes. */
    NetworkConfig ncfg;
    network_config_default(&ncfg);
    ncfg.n_neurons = 50;
    ncfg.duration_ms = 100.0;
    ncfg.dt_ms = 0.1;
    ncfg.solver = SOMA_SOLVER_MIDPOINT;
    NetworkResult nres1;
    NetworkResult nres2;
    f = tmpfile();
    CHECK(f != NULL);
    if (f == NULL) return;
    CHECK(sim_run_network(f, &ncfg, &nres1) == 0);
    fclose(f);
    f = tmpfile();
    CHECK(f != NULL);
    if (f == NULL) return;
    CHECK(sim_run_network(f, &ncfg, &nres2) == 0);
    fclose(f);
    CHECK(nres1.total_spikes == nres2.total_spikes);
    CHECK(nres1.total_spikes > 0);

    /* Solver invalido en red: configuracion rechazada. */
    NetworkConfig bad = ncfg;
    bad.solver = 99;
    f = tmpfile();
    CHECK(f != NULL);
    if (f == NULL) return;
    NetworkResult dummy;
    CHECK(sim_run_network(f, &bad, &dummy) != 0);
    fclose(f);
}

static void test_event_network(void)
{
    /* Configuracion esparsa (la del bench de red): eventos y tick
     * coinciden exactamente en el total de spikes. */
    NetworkConfig cfg;
    network_config_default(&cfg);
    cfg.n_neurons = 100;
    cfg.duration_ms = 200.0;
    cfg.dt_ms = 0.1;
    cfg.conductance_ns = 2.0;
    cfg.driven_fraction = 0.05;
    cfg.inhibitory_conductance_ns = 2.0;
    cfg.seed = 1;

    NetworkResult tick_res;
    NetworkResult ev_res1;
    NetworkResult ev_res2;
    FILE *f = tmpfile();
    CHECK(f != NULL);
    if (f == NULL) return;
    CHECK(sim_run_network(f, &cfg, &tick_res) == 0);
    fclose(f);
    NetworkConfig ev = cfg;
    ev.event_driven = 1;
    f = tmpfile();
    CHECK(f != NULL);
    if (f == NULL) return;
    CHECK(sim_run_network(f, &ev, &ev_res1) == 0);
    fclose(f);
    f = tmpfile();
    CHECK(f != NULL);
    if (f == NULL) return;
    CHECK(sim_run_network(f, &ev, &ev_res2) == 0);
    fclose(f);
    CHECK(ev_res1.total_spikes == ev_res2.total_spikes);
    CHECK(ev_res1.total_spikes > 0);
    CHECK(ev_res1.total_spikes == tick_res.total_spikes);

    /* Modos fuera del alcance del kernel de eventos: rechazo -1. */
    NetworkConfig bad = ev;
    bad.synapse_kind = SOMA_SYNAPSE_BASIC;
    f = tmpfile();
    CHECK(f != NULL);
    if (f == NULL) return;
    NetworkResult dummy;
    CHECK(sim_run_network(f, &bad, &dummy) != 0);
    fclose(f);
    bad = ev;
    bad.noise_sigma_pa = 10.0;
    f = tmpfile();
    CHECK(f != NULL);
    if (f == NULL) return;
    CHECK(sim_run_network(f, &bad, &dummy) != 0);
    fclose(f);
}

/* Un decaimiento acaba en 0 exacto en vez de arrastrarse por los
 * desnormales (lentisimos); por encima del corte no cambia nada. */
static void test_decay_flushes_to_zero(void)
{
    CHECK(syn_flush(1e-199) == 1e-199);
    CHECK(syn_flush(-1e-199) == -1e-199);
    CHECK(syn_flush(5e-201) == 0.0);
    CHECK(syn_flush(-5e-201) == 0.0);

    ChemicalSynapse s;
    chemical_init(&s, 1.0, 50.0, 0.5, 5.0, 0.0, 1);
    chemical_activate(&s);
    double g = s.g;
    chemical_decay(&s, 0.1);
    CHECK(s.g == g * exp(-0.1 / 5.0)); /* lo normal, intacto */
    for (int i = 0; i < 100000; ++i) chemical_decay(&s, 0.1); /* 10 s */
    CHECK(s.g == 0.0);
    CHECK(s.g_rise == 0.0);

    s.r_pre = s.r_post = s.r_post2 = 1.0;
    for (int i = 0; i < 600000; ++i) chemical_trace_decay(&s, 0.1); /* 60 s */
    CHECK(s.r_pre == 0.0 && s.r_post == 0.0 && s.r_post2 == 0.0);
}

int main(void)
{
    test_lif_integrate_i();
    test_spikes_only_modes();
    test_synapse_basic_delay();
    test_chemical_conductance_accumulation();
    test_chemical_delay_queue();
    test_chemical_stdp_signs_bounds_scale();
    test_pair_lif_params();
    test_network_modes();
    test_noise_and_adaptation();
    test_network_balanced_preset();
    test_nmda_block_and_pair();
    test_gaba_electrical_dopamine_pair();
    test_triplet_bcm_unit();
    test_topologies_counts();
    test_homeostasis_and_pruning();
    test_correlated_noise();
    test_solver_pair_network();
    test_event_network();
    test_pair_basic_delayed();
    test_pair_chemical_delayed();
    test_decay_flushes_to_zero();

    if (failures != 0) {
        fprintf(stderr, "%d test(s) fallaron\n", failures);
        return 1;
    }
    printf("test_synapse: todos los tests pasaron\n");
    return 0;
}
