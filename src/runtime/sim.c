#include "sim.h"

#include "synapse.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static long sim_steps(double duration_ms, double dt_ms)
{
    return (long)(duration_ms / dt_ms + 0.5);
}

int sim_run_lif_ex(FILE *out, LIF *n, double duration_ms, double dt_ms,
                   int spikes_only)
{
    if (out == 0 || n == 0 || duration_ms <= 0.0 || dt_ms <= 0.0) {
        return -1;
    }

    long steps = sim_steps(duration_ms, dt_ms);
    int spikes = 0;

    if (spikes_only) {
        fprintf(out, "time_ms\n");
    } else {
        fprintf(out, "time_ms,v_mv,spike\n");
        fprintf(out, "%.6f,%.6f,0\n", 0.0, n->v);
    }

    for (long k = 1; k <= steps; ++k) {
        double t = (double)k * dt_ms;
        lif_integrate(n, dt_ms);
        int spike = lif_check_spike(n, t);
        if (spike) {
            ++spikes;
        }
        if (spikes_only) {
            if (spike) {
                fprintf(out, "%.6f\n", t);
            }
        } else {
            fprintf(out, "%.6f,%.6f,%d\n", t, n->v, spike);
        }
    }

    return spikes;
}

int sim_run_lif(FILE *out, LIF *n, double duration_ms, double dt_ms)
{
    return sim_run_lif_ex(out, n, duration_ms, dt_ms, 0);
}

int sim_run_izh_ex(FILE *out, Izhikevich *n, double duration_ms, double dt_ms,
                   int spikes_only)
{
    if (out == 0 || n == 0 || duration_ms <= 0.0 || dt_ms <= 0.0) {
        return -1;
    }

    long steps = sim_steps(duration_ms, dt_ms);
    int spikes = 0;

    if (spikes_only) {
        fprintf(out, "time_ms\n");
    } else {
        fprintf(out, "time_ms,v_mv,spike\n");
        fprintf(out, "%.6f,%.6f,0\n", 0.0, n->v);
    }

    for (long k = 1; k <= steps; ++k) {
        double t = (double)k * dt_ms;
        izh_integrate(n, dt_ms);
        int spike = izh_check_spike(n, t);
        if (spike) {
            ++spikes;
        }
        if (spikes_only) {
            if (spike) {
                fprintf(out, "%.6f\n", t);
            }
        } else {
            fprintf(out, "%.6f,%.6f,%d\n", t, n->v, spike);
        }
    }

    return spikes;
}

int sim_run_izh(FILE *out, Izhikevich *n, double duration_ms, double dt_ms)
{
    return sim_run_izh_ex(out, n, duration_ms, dt_ms, 0);
}

/* --------------------- Par de neuronas con sinapsis ---------------------- */

void pair_config_default(PairConfig *cfg)
{
    if (cfg == 0) {
        return;
    }
    cfg->duration_ms = 100.0;
    cfg->dt_ms = 0.1;
    cfg->pre_i_ext = 250.0;
    cfg->post_i_ext = 0.0;
    cfg->pre_params = (LIFParams){20.0, -70.0, -55.0, -75.0, 100.0};
    cfg->post_params = (LIFParams){20.0, -70.0, -55.0, -75.0, 100.0};
    cfg->delay_ms = 5.0;
    cfg->conductance_ns = 50.0;
    cfg->reversal_mv = 0.0;
    cfg->tau_rise_ms = 0.5;
    cfg->tau_decay_ms = 5.0;
    cfg->synapse_kind = SOMA_SYNAPSE_CHEMICAL;
}

static void write_pair_row(FILE *out, double t, const LIF *pre, const LIF *post,
                           double g_syn_ns, int pre_spike, int post_spike)
{
    fprintf(out, "%.6f,%.6f,%.6f,%.6f,%d,%d\n",
            t, pre->v, post->v, g_syn_ns, pre_spike, post_spike);
}

/* En modo spikes_only solo se escribe la fila si hubo algun spike. */
static void write_pair_row_mode(FILE *out, double t, const LIF *pre,
                                const LIF *post, double g_syn_ns,
                                int pre_spike, int post_spike,
                                int spikes_only)
{
    if (spikes_only) {
        if (pre_spike || post_spike) {
            fprintf(out, "%.6f,%d,%d\n", t, pre_spike, post_spike);
        }
    } else {
        write_pair_row(out, t, pre, post, g_syn_ns, pre_spike, post_spike);
    }
}

int sim_run_pair_ex(FILE *out, const PairConfig *cfg, PairResult *result,
                    int spikes_only)
{
    if (out == 0 || cfg == 0) {
        return -1;
    }
    if (cfg->duration_ms <= 0.0 || cfg->dt_ms <= 0.0 ||
        cfg->delay_ms < 0.0 || cfg->conductance_ns < 0.0) {
        return -1;
    }
    if (cfg->synapse_kind != SOMA_SYNAPSE_BASIC &&
        cfg->synapse_kind != SOMA_SYNAPSE_CHEMICAL) {
        return -1;
    }
    if (cfg->synapse_kind == SOMA_SYNAPSE_CHEMICAL &&
        (cfg->tau_rise_ms <= 0.0 || cfg->tau_decay_ms <= cfg->tau_rise_ms)) {
        return -1;
    }
    if (cfg->pre_params.tau_m <= 0.0 || cfg->pre_params.r_m <= 0.0 ||
        cfg->post_params.tau_m <= 0.0 || cfg->post_params.r_m <= 0.0) {
        return -1;
    }

    LIF pre;
    LIF post;
    lif_init(&pre, cfg->pre_params.tau_m, cfg->pre_params.v_rest,
             cfg->pre_params.v_thresh, cfg->pre_params.v_reset,
             cfg->pre_params.r_m);
    lif_init(&post, cfg->post_params.tau_m, cfg->post_params.v_rest,
             cfg->post_params.v_thresh, cfg->post_params.v_reset,
             cfg->post_params.r_m);
    pre.i_ext = cfg->pre_i_ext;
    post.i_ext = cfg->post_i_ext;

    PairResult local;
    local.pre_spikes = 0;
    local.post_spikes = 0;
    local.pre_first_spike = -1.0;
    local.post_first_spike = -1.0;
    local.chem_weight = 0.0;

    if (spikes_only) {
        fprintf(out, "time_ms,pre_spike,post_spike\n");
    } else {
        fprintf(out, "time_ms,v_pre_mv,v_post_mv,g_syn_ns,pre_spike,post_spike\n");
        write_pair_row(out, 0.0, &pre, &post, 0.0, 0, 0);
    }

    long steps = sim_steps(cfg->duration_ms, cfg->dt_ms);

    if (cfg->synapse_kind == SOMA_SYNAPSE_BASIC) {
        Synapse syn;
        synapse_init(&syn, cfg->delay_ms, cfg->conductance_ns,
                     cfg->reversal_mv, 1);

        for (long k = 1; k <= steps; ++k) {
            double t = (double)k * cfg->dt_ms;

            /* 1. Verificar spike pre Y programar entrega */
            int pre_spike = lif_check_spike(&pre, t);

            if (pre_spike) {
                if (local.pre_first_spike < 0.0) {
                    local.pre_first_spike = t;
                }
                local.pre_spikes++;
                synapse_schedule(&syn, t);
            }

            /* 2. Entregar conductancia si vencio el retardo */
            double delivered_g = 0.0;
            synapse_deliver(&syn, t, &delivered_g);

            /* 3. Corriente sinaptica */
            double i_syn = synapse_current_pa(delivered_g, cfg->reversal_mv, post.v);

            /* 4. Integrar neuronas. */
            lif_integrate_i(&pre, cfg->dt_ms, cfg->pre_i_ext);
            lif_integrate_i(&post, cfg->dt_ms, cfg->post_i_ext + i_syn);

            /* 5. Registrar spike post. El pre ya se conto al programar
             * la entrega (paso 1); no volver a contarlo aqui. */
            int post_spike = lif_check_spike(&post, t);

            if (post_spike) {
                if (local.post_first_spike < 0.0) {
                    local.post_first_spike = t;
                }
                local.post_spikes++;
            }

            /* 6. Escribir fila. */
            write_pair_row_mode(out, t, &pre, &post, delivered_g,
                                pre_spike, post_spike, spikes_only);
        }
    } else {
        ChemicalSynapse chem;
        chemical_init(&chem, cfg->delay_ms, cfg->conductance_ns,
                      cfg->tau_rise_ms, cfg->tau_decay_ms,
                      cfg->reversal_mv, 1);

        /* Ultimos spikes para el STDP pairwise online. */
        double last_pre_spike = -1.0;
        double last_post_spike = -1.0;

        for (long k = 1; k <= steps; ++k) {
            double t = (double)k * cfg->dt_ms;

            /* 1. Decaimiento cada paso y entrega de lo ya vencido
             * (activaciones programadas hace `delay` ms). */
            chemical_decay(&chem, cfg->dt_ms);
            chemical_deliver(&chem, t);

            /* 2. Integrar neuronas. */
            double i_syn = chemical_current_pa(&chem, post.v);
            lif_integrate_i(&pre, cfg->dt_ms, cfg->pre_i_ext);
            lif_integrate_i(&post, cfg->dt_ms, cfg->post_i_ext + i_syn);

            /* 3. Registrar spikes. */
            int pre_spike = lif_check_spike(&pre, t);
            int post_spike = lif_check_spike(&post, t);

            if (pre_spike) {
                if (local.pre_first_spike < 0.0) {
                    local.pre_first_spike = t;
                }
                local.pre_spikes++;
            }
            if (post_spike) {
                if (local.post_first_spike < 0.0) {
                    local.post_first_spike = t;
                }
                local.post_spikes++;
            }

            /* 4. STDP pairwise: emparejar cada spike con el ultimo del
             * otro lado ANTES de actualizar los ultimos tiempos. */
            if (post_spike && last_pre_spike >= 0.0) {
                chemical_stdp(&chem, last_pre_spike, t);
            }
            if (pre_spike && last_post_spike >= 0.0) {
                chemical_stdp(&chem, t, last_post_spike);
            }
            if (pre_spike) {
                last_pre_spike = t;
            }
            if (post_spike) {
                last_post_spike = t;
            }

            /* 5. Programar la activacion: surtira efecto en t + delay. */
            if (pre_spike) {
                chemical_schedule(&chem, t);
            }

            /* 6. Escribir fila. */
            double g_used = chemical_conductance_ns(&chem);
            write_pair_row_mode(out, t, &pre, &post, g_used,
                                pre_spike, post_spike, spikes_only);
        }
        local.chem_weight = chem.w;
    }

    if (result != 0) {
        *result = local;
    }
    return 0;
}

int sim_run_pair(FILE *out, const PairConfig *cfg, PairResult *result)
{
    return sim_run_pair_ex(out, cfg, result, 0);
}

/* --------------------------- Red de neuronas ----------------------------- */

void network_config_default(NetworkConfig *cfg)
{
    if (cfg == 0) {
        return;
    }
    cfg->n_neurons = 1000;
    cfg->duration_ms = 1000.0;
    cfg->dt_ms = 0.1;
    cfg->i_ext_pa = 250.0;
    cfg->driven_fraction = 1.0;
    cfg->delay_ms = 5.0;
    cfg->conductance_ns = 50.0;
    cfg->reversal_mv = 0.0;
    cfg->tau_rise_ms = 0.5;
    cfg->tau_decay_ms = 5.0;
    cfg->connect_prob = 0.01;
    cfg->inhibitory_fraction = 0.2;
    cfg->inhibitory_reversal_mv = -80.0;
    cfg->inhibitory_conductance_ns = 50.0;
    cfg->inhibitory_delay_ms = 2.0;
    cfg->inhibitory_tau_rise_ms = 0.3;
    cfg->inhibitory_tau_decay_ms = 3.0;
    cfg->i_ext_spread = 0.5;
    cfg->tau_spread = 0.3;
    cfg->conductance_spread = 0.5;
    cfg->noise_sigma_pa = 0.0;
    cfg->adapt_step_pa = 0.0;
    cfg->adapt_tau_ms = 100.0;
    cfg->seed = 1;
    cfg->synapse_kind = SOMA_SYNAPSE_CHEMICAL;
    cfg->lif_params = (LIFParams){20.0, -70.0, -55.0, -75.0, 100.0};
}

/* Inhibidora si el indice cae en el reparto uniforme de n_inhib entre n
 * neuronas (evita solapar sistematicamente con las primeras conducidas). */
static int neuron_is_inhibitory(int idx, int n, int n_inhib)
{
    if (n_inhib <= 0) {
        return 0;
    }
    if (n_inhib >= n) {
        return 1;
    }
    long long before = (long long)idx * n_inhib / n;
    long long after = (long long)(idx + 1) * n_inhib / n;
    return after > before;
}

/* RNG determinista (xorshift64*): misma semilla => misma red. */
typedef struct {
    unsigned long long state;
} NetRng;

static unsigned long long net_rng_next(NetRng *rng)
{
    unsigned long long x = rng->state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng->state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static double net_rng_uniform(NetRng *rng) /* [0, 1) */
{
    return (double)(net_rng_next(rng) >> 11) * (1.0 / 9007199254740992.0);
}

/* Gaussiana por Box-Muller con resto cacheado (flujo determinista propio,
 * separado del de conectividad y del de heterogeneidad). */
typedef struct {
    NetRng rng;
    double spare;
    int has_spare;
} GaussRng;

static double gauss_next(GaussRng *g)
{
    if (g->has_spare) {
        g->has_spare = 0;
        return g->spare;
    }
    double u1 = 1.0 - net_rng_uniform(&g->rng); /* (0,1] */
    double u2 = net_rng_uniform(&g->rng);
    double r = sqrt(-2.0 * log(u1));
    double theta = 6.283185307179586 * u2;
    g->spare = r * sin(theta);
    g->has_spare = 1;
    return r * cos(theta);
}

int sim_run_network(FILE *out, const NetworkConfig *cfg, NetworkResult *result)
{
    if (out == 0 || cfg == 0) {
        return -1;
    }
    if (cfg->n_neurons <= 0 || cfg->duration_ms <= 0.0 || cfg->dt_ms <= 0.0 ||
        cfg->delay_ms < 0.0 || cfg->conductance_ns < 0.0 ||
        cfg->driven_fraction < 0.0 || cfg->driven_fraction > 1.0 ||
        cfg->inhibitory_fraction < 0.0 || cfg->inhibitory_fraction > 1.0 ||
        cfg->inhibitory_conductance_ns < 0.0 ||
        cfg->inhibitory_delay_ms < 0.0 ||
        cfg->i_ext_spread < 0.0 || cfg->i_ext_spread > 0.95 ||
        cfg->tau_spread < 0.0 || cfg->tau_spread > 0.9 ||
        cfg->conductance_spread < 0.0 || cfg->conductance_spread > 0.95 ||
        cfg->lif_params.tau_m <= 0.0 || cfg->lif_params.r_m <= 0.0 ||
        cfg->noise_sigma_pa < 0.0 || cfg->adapt_step_pa < 0.0 ||
        (cfg->adapt_step_pa > 0.0 && cfg->adapt_tau_ms <= 0.0) ||
        cfg->connect_prob < 0.0 || cfg->connect_prob > 1.0) {
        return -1;
    }
    if (cfg->synapse_kind != SOMA_SYNAPSE_BASIC &&
        cfg->synapse_kind != SOMA_SYNAPSE_CHEMICAL) {
        return -1;
    }
    if (cfg->synapse_kind == SOMA_SYNAPSE_CHEMICAL &&
        (cfg->tau_rise_ms <= 0.0 || cfg->tau_decay_ms <= cfg->tau_rise_ms ||
         cfg->inhibitory_tau_rise_ms <= 0.0 ||
         cfg->inhibitory_tau_decay_ms <= cfg->inhibitory_tau_rise_ms)) {
        return -1;
    }

    const int n = cfg->n_neurons;
    /* Primeras n_inhib neuronas: inhibidoras (reversal inhibidora). */
    int n_inhib = (int)ceil(cfg->inhibitory_fraction * (double)n);
    if (n_inhib < 0) n_inhib = 0;
    if (n_inhib > n) n_inhib = n;
    const int chemical = (cfg->synapse_kind == SOMA_SYNAPSE_CHEMICAL);
    long steps = sim_steps(cfg->duration_ms, cfg->dt_ms);

    LIF *neurons = NULL;
    double *i_syn = NULL;
    unsigned char *spiked = NULL;
    int *spike_list = NULL;
    double *last_pre = NULL;
    double *last_post = NULL;
    double *adapt = NULL;
    int *syn_pre = NULL;
    int *syn_post = NULL;
    ChemicalSynapse *chems = NULL;
    Synapse *basics = NULL;
    unsigned char *syn_inhib = NULL;
    long *out_start = NULL;
    long *in_start = NULL;
    long *in_ids = NULL;
    long n_syn = 0;
    long syn_cap = 0;

    neurons = (LIF *)malloc((size_t)n * sizeof(LIF));
    i_syn = (double *)calloc((size_t)n, sizeof(double));
    spiked = (unsigned char *)calloc((size_t)n, sizeof(unsigned char));
    spike_list = (int *)malloc((size_t)n * sizeof(int));
    last_pre = (double *)malloc((size_t)n * sizeof(double));
    last_post = (double *)malloc((size_t)n * sizeof(double));
    adapt = (double *)calloc((size_t)n, sizeof(double));
    if (neurons == NULL || i_syn == NULL || spiked == NULL ||
        spike_list == NULL || last_pre == NULL || last_post == NULL ||
        adapt == NULL) {
        goto fail;
    }
    NetRng het_rng;
    {
        /* RNG de heterogeneidad separado del de conectividad: sortear los
         * parametros por neurona/sinapsis no altera la red por semilla. */
        het_rng.state = ((unsigned long long)cfg->seed *
                         0x9E3779B97F4A7C15ULL) ^ 0xA0761D6477A8D3D9ULL;
        if (het_rng.state == 0) {
            het_rng.state = 0x9E3779B97F4A7C15ULL;
        }
        int driven = (int)ceil(cfg->driven_fraction * (double)n);
        if (driven < 0) driven = 0;
        if (driven > n) driven = n;
        for (int i = 0; i < n; ++i) {
            double tau_factor = 1.0 + (net_rng_uniform(&het_rng) * 2.0 - 1.0) *
                                  cfg->tau_spread;
            double ext_factor = 1.0 + (net_rng_uniform(&het_rng) * 2.0 - 1.0) *
                                  cfg->i_ext_spread;
            if (ext_factor < 0.05) ext_factor = 0.05;
            lif_init(&neurons[i], cfg->lif_params.tau_m * tau_factor,
                     cfg->lif_params.v_rest, cfg->lif_params.v_thresh,
                     cfg->lif_params.v_reset, cfg->lif_params.r_m);
            neurons[i].i_ext = (i < driven) ? cfg->i_ext_pa * ext_factor : 0.0;
            last_pre[i] = -1.0;
            last_post[i] = -1.0;
        }
    }

    /* Conectividad aleatoria reproducible, sin autoconexiones. */
    {
        NetRng rng;
        rng.state = (unsigned long long)cfg->seed | 1ULL;
        if (rng.state == 0) {
            rng.state = 0x9E3779B97F4A7C15ULL;
        }
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                if (i == j) {
                    continue;
                }
                if (net_rng_uniform(&rng) >= cfg->connect_prob) {
                    continue;
                }
                if (n_syn == syn_cap) {
                    long new_cap = (syn_cap == 0) ? 1024 : syn_cap * 2;
                    int *new_pre = (int *)realloc(syn_pre,
                        (size_t)new_cap * sizeof(int));
                    int *new_post = (int *)realloc(syn_post,
                        (size_t)new_cap * sizeof(int));
                    ChemicalSynapse *new_chems = NULL;
                    Synapse *new_basics = NULL;
                    unsigned char *new_inhib = (unsigned char *)realloc(
                        syn_inhib, (size_t)new_cap * sizeof(unsigned char));
                    if (chemical) {
                        new_chems = (ChemicalSynapse *)realloc(chems,
                            (size_t)new_cap * sizeof(ChemicalSynapse));
                    } else {
                        new_basics = (Synapse *)realloc(basics,
                            (size_t)new_cap * sizeof(Synapse));
                    }
                    if (new_pre == NULL || new_post == NULL ||
                        new_inhib == NULL ||
                        (chemical && new_chems == NULL) ||
                        (!chemical && new_basics == NULL)) {
                        free(new_pre);
                        free(new_post);
                        free(new_chems);
                        free(new_basics);
                        free(new_inhib);
                        goto fail;
                    }
                    syn_pre = new_pre;
                    syn_post = new_post;
                    syn_inhib = new_inhib;
                    if (chemical) {
                        chems = new_chems;
                    } else {
                        basics = new_basics;
                    }
                    syn_cap = new_cap;
                }
                syn_pre[n_syn] = i;
                syn_post[n_syn] = j;
                {
                    int inhib = neuron_is_inhibitory(i, n, n_inhib);
                    double rev_e = inhib ? cfg->inhibitory_reversal_mv
                                         : cfg->reversal_mv;
                    double cond_e = inhib ? cfg->inhibitory_conductance_ns
                                          : cfg->conductance_ns;
                    double cond_factor = 1.0 +
                        (net_rng_uniform(&het_rng) * 2.0 - 1.0) *
                        cfg->conductance_spread;
                    if (cond_factor < 0.05) cond_factor = 0.05;
                    cond_e *= cond_factor;
                    syn_inhib[n_syn] = (unsigned char)inhib;
                    if (chemical) {
                        double delay_e = inhib ? cfg->inhibitory_delay_ms
                                               : cfg->delay_ms;
                        double rise_e = inhib ? cfg->inhibitory_tau_rise_ms
                                              : cfg->tau_rise_ms;
                        double decay_e = inhib ? cfg->inhibitory_tau_decay_ms
                                               : cfg->tau_decay_ms;
                        chemical_init(&chems[n_syn], delay_e,
                                      cond_e, rise_e, decay_e, rev_e, j);
                    } else {
                        double delay_e = inhib ? cfg->inhibitory_delay_ms
                                               : cfg->delay_ms;
                        synapse_init(&basics[n_syn], delay_e,
                                     cond_e, rev_e, j);
                    }
                }
                n_syn++;
            }
        }
    }

    /* Adyacencia CSR: salientes (la generacion ya las deja ordenadas por
     * pre) y entrantes (construidas aqui) para que STDP/schedule cuesten
     * O(spikes x grado) en vez de O(sinapsis) por paso. */
    out_start = (long *)calloc((size_t)n + 1, sizeof(long));
    in_start = (long *)calloc((size_t)n + 1, sizeof(long));
    in_ids = (long *)malloc((size_t)(n_syn > 0 ? n_syn : 1) * sizeof(long));
    if (out_start == NULL || in_start == NULL || in_ids == NULL) {
        goto fail;
    }
    for (long e = 0; e < n_syn; ++e) {
        out_start[syn_pre[e] + 1]++;
        in_start[syn_post[e] + 1]++;
    }
    for (int i = 0; i < n; ++i) {
        out_start[i + 1] += out_start[i];
        in_start[i + 1] += in_start[i];
    }
    {
        long *cursor = (long *)malloc((size_t)n * sizeof(long));
        if (cursor == NULL) {
            goto fail;
        }
        for (int i = 0; i < n; ++i) {
            cursor[i] = in_start[i];
        }
        for (long e = 0; e < n_syn; ++e) {
            in_ids[cursor[syn_post[e]]++] = e;
        }
        free(cursor);
    }

    /* Factores de decaimiento por paso y pico de normalizacion, una sola
     * vez (no por sinapsis): chemical_current_pa() recalcula exp/log del
     * pico en cada llamada, prohibitivo dentro del bucle de la red. */
    double decay_g = 1.0;
    double decay_rise = 1.0;
    double decay_g_inh = 1.0;
    double decay_rise_inh = 1.0;
    double chem_peak = 0.0;
    double chem_peak_inh = 0.0;
    if (chemical) {
        ChemicalSynapse tmp;
        decay_g = exp(-cfg->dt_ms / cfg->tau_decay_ms);
        decay_rise = exp(-cfg->dt_ms / cfg->tau_rise_ms);
        decay_g_inh = exp(-cfg->dt_ms / cfg->inhibitory_tau_decay_ms);
        decay_rise_inh = exp(-cfg->dt_ms / cfg->inhibitory_tau_rise_ms);
        chemical_init(&tmp, 0.0, 1.0, cfg->tau_rise_ms, cfg->tau_decay_ms,
                      0.0, 0);
        chem_peak = chemical_normalization_peak(&tmp);
        chemical_init(&tmp, 0.0, 1.0, cfg->inhibitory_tau_rise_ms,
                      cfg->inhibitory_tau_decay_ms, 0.0, 0);
        chem_peak_inh = chemical_normalization_peak(&tmp);
    }

    /* Ruido y adaptacion: flujos deterministas propios por semilla. */
    GaussRng noise_rng;
    noise_rng.has_spare = 0;
    noise_rng.spare = 0.0;
    noise_rng.rng.state = ((unsigned long long)cfg->seed *
                           0xD1B54A32D192ED03ULL) ^ 0x8CB92BA72F3D8DD7ULL;
    if (noise_rng.rng.state == 0) {
        noise_rng.rng.state = 0x8CB92BA72F3D8DD7ULL;
    }
    double adapt_factor = 1.0;
    if (cfg->adapt_step_pa > 0.0) {
        adapt_factor = exp(-cfg->dt_ms / cfg->adapt_tau_ms);
    }

    fprintf(out, "time_ms,neuron\n");
    long total_spikes = 0;

    for (long k = 1; k <= steps; ++k) {
        double t = (double)k * cfg->dt_ms;
        memset(i_syn, 0, (size_t)n * sizeof(double));

        if (chemical) {
            for (long e = 0; e < n_syn; ++e) {
                ChemicalSynapse *s = &chems[e];
                if (s->g == 0.0 && s->g_rise == 0.0 &&
                    !s->pending_scheduled) {
                    continue; /* nunca activada: decay/deliver/corriente son 0 */
                }
                if (syn_inhib[e]) {
                    s->g *= decay_g_inh;
                    s->g_rise *= decay_rise_inh;
                    chemical_deliver(s, t);
                    i_syn[syn_post[e]] += chemical_current_pa_peak(
                        s, neurons[syn_post[e]].v, chem_peak_inh);
                } else {
                    s->g *= decay_g;
                    s->g_rise *= decay_rise;
                    chemical_deliver(s, t);
                    i_syn[syn_post[e]] += chemical_current_pa_peak(
                        s, neurons[syn_post[e]].v, chem_peak);
                }
            }
        } else {
            for (long e = 0; e < n_syn; ++e) {
                double g = 0.0;
                synapse_deliver(&basics[e], t, &g);
                if (g != 0.0) {
                    /* Reversal de ESTA sinapsis (excitadora o inhibidora). */
                    i_syn[syn_post[e]] += synapse_current_pa(
                        g, basics[e].reversal, neurons[syn_post[e]].v);
                }
            }
        }

        int n_spiked = 0;
        for (int i = 0; i < n; ++i) {
            double i_total = neurons[i].i_ext + i_syn[i];
            if (cfg->adapt_step_pa > 0.0) {
                adapt[i] *= adapt_factor;
                i_total -= adapt[i];
            }
            if (cfg->noise_sigma_pa > 0.0) {
                i_total += cfg->noise_sigma_pa * gauss_next(&noise_rng);
            }
            lif_integrate_i(&neurons[i], cfg->dt_ms, i_total);
            if (lif_check_spike(&neurons[i], t)) {
                spiked[i] = 1;
                spike_list[n_spiked++] = i;
                if (cfg->adapt_step_pa > 0.0) {
                    adapt[i] += cfg->adapt_step_pa;
                }
            }
        }
        total_spikes += n_spiked;

        if (n_spiked > 0 && chemical) {
            /* STDP por adyacencia, en dos fases para preservar el orden
             * causal->anticausal por sinapsis: fase 1 empareja cada spike
             * post con el ultimo pre de sus entrantes; fase 2 empareja
             * cada spike pre (anticausal) y programa sus salientes.
             * Los ultimos tiempos se actualizan al final de ambas. */
            for (int s = 0; s < n_spiked; ++s) {
                int post = spike_list[s];
                for (long idx = in_start[post]; idx < in_start[post + 1]; ++idx) {
                    long e = in_ids[idx];
                    int pre = syn_pre[e];
                    if (last_pre[pre] >= 0.0) {
                        chemical_stdp(&chems[e], last_pre[pre], t);
                    }
                }
            }
            for (int s = 0; s < n_spiked; ++s) {
                int pre = spike_list[s];
                for (long e = out_start[pre]; e < out_start[pre + 1]; ++e) {
                    int post = syn_post[e];
                    if (last_post[post] >= 0.0) {
                        chemical_stdp(&chems[e], t, last_post[post]);
                    }
                    chemical_schedule(&chems[e], t);
                }
            }
            for (int s = 0; s < n_spiked; ++s) {
                int i = spike_list[s];
                last_pre[i] = t;
                last_post[i] = t;
            }
        } else if (n_spiked > 0) {
            for (int s = 0; s < n_spiked; ++s) {
                int pre = spike_list[s];
                for (long e = out_start[pre]; e < out_start[pre + 1]; ++e) {
                    synapse_schedule(&basics[e], t);
                }
            }
        }

        for (int s = 0; s < n_spiked; ++s) {
            int i = spike_list[s];
            fprintf(out, "%.6f,%d\n", t, i);
            spiked[i] = 0;
        }
    }

    if (result != NULL) {
        result->n_neurons = n;
        result->n_synapses = n_syn;
        result->total_spikes = total_spikes;
    }

    free(neurons);
    free(i_syn);
    free(spiked);
    free(spike_list);
    free(last_pre);
    free(last_post);
    free(adapt);
    free(syn_pre);
    free(syn_post);
    free(chems);
    free(basics);
    free(syn_inhib);
    free(out_start);
    free(in_start);
    free(in_ids);
    return 0;

fail:
    free(neurons);
    free(i_syn);
    free(spiked);
    free(spike_list);
    free(last_pre);
    free(last_post);
    free(adapt);
    free(syn_pre);
    free(syn_post);
    free(chems);
    free(basics);
    free(syn_inhib);
    free(out_start);
    free(in_start);
    free(in_ids);
    return -1;
}
