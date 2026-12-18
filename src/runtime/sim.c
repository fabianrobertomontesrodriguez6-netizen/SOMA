#include "sim.h"

#include "synapse.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Paso LIF con solver: la corriente (sinaptica incluida) se congela
 * durante el paso; midpoint/RK4 integran la neurona con esa corriente. */
static void sim_lif_step(LIF *n, double dt, double i_total, int solver)
{
    switch (solver) {
    case SOMA_SOLVER_MIDPOINT:
        lif_integrate_midpoint_i(n, dt, i_total);
        break;
    case SOMA_SOLVER_RK4:
        lif_integrate_rk4_i(n, dt, i_total);
        break;
    default:
        lif_integrate_i(n, dt, i_total);
        break;
    }
}

static long sim_steps(double duration_ms, double dt_ms)
{
    return (long)(duration_ms / dt_ms + 0.5);
}

int sim_run_lif_ex2(FILE *out, LIF *n, double duration_ms, double dt_ms,
                    int spikes_only, int solver)
{
    if (out == 0 || n == 0 || duration_ms <= 0.0 || dt_ms <= 0.0 ||
        solver < SOMA_SOLVER_EULER || solver > SOMA_SOLVER_RK4) {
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
        switch (solver) {
        case SOMA_SOLVER_MIDPOINT:
            lif_integrate_midpoint_i(n, dt_ms, n->i_ext);
            break;
        case SOMA_SOLVER_RK4:
            lif_integrate_rk4_i(n, dt_ms, n->i_ext);
            break;
        default:
            lif_integrate(n, dt_ms);
            break;
        }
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

int sim_run_lif_ex(FILE *out, LIF *n, double duration_ms, double dt_ms,
                   int spikes_only)
{
    return sim_run_lif_ex2(out, n, duration_ms, dt_ms, spikes_only,
                           SOMA_SOLVER_EULER);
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

/* ----------------- AdEx / Hodgkin-Huxley / Multi2 ------------------------ */

int sim_run_adex_ex(FILE *out, AdEx *n, double duration_ms, double dt_ms,
                    int spikes_only)
{
    if (out == 0 || n == 0 || duration_ms <= 0.0 || dt_ms <= 0.0) return -1;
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
        adex_integrate(n, dt_ms);
        int spike = adex_check_spike(n, t);
        if (spike) ++spikes;
        if (spikes_only) {
            if (spike) fprintf(out, "%.6f\n", t);
        } else {
            fprintf(out, "%.6f,%.6f,%d\n", t, n->v, spike);
        }
    }
    return spikes;
}

int sim_run_adex(FILE *out, AdEx *n, double duration_ms, double dt_ms)
{
    return sim_run_adex_ex(out, n, duration_ms, dt_ms, 0);
}

int sim_run_hh_ex(FILE *out, HodgkinHuxley *n, double duration_ms, double dt_ms,
                  int spikes_only)
{
    if (out == 0 || n == 0 || duration_ms <= 0.0 || dt_ms <= 0.0) return -1;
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
        hh_integrate(n, dt_ms);
        int spike = hh_check_spike(n, t);
        if (spike) ++spikes;
        if (spikes_only) {
            if (spike) fprintf(out, "%.6f\n", t);
        } else {
            fprintf(out, "%.6f,%.6f,%d\n", t, n->v, spike);
        }
    }
    return spikes;
}

int sim_run_hh(FILE *out, HodgkinHuxley *n, double duration_ms, double dt_ms)
{
    return sim_run_hh_ex(out, n, duration_ms, dt_ms, 0);
}

int sim_run_multi2_ex(FILE *out, Multi2 *n, double duration_ms, double dt_ms,
                      int spikes_only)
{
    if (out == 0 || n == 0 || duration_ms <= 0.0 || dt_ms <= 0.0) return -1;
    long steps = sim_steps(duration_ms, dt_ms);
    int spikes = 0;
    if (spikes_only) {
        fprintf(out, "time_ms\n");
    } else {
        fprintf(out, "time_ms,v_mv,spike\n");
        fprintf(out, "%.6f,%.6f,0\n", 0.0, n->v_s);
    }
    for (long k = 1; k <= steps; ++k) {
        double t = (double)k * dt_ms;
        multi2_integrate(n, dt_ms);
        int spike = multi2_check_spike(n, t);
        if (spike) ++spikes;
        if (spikes_only) {
            if (spike) fprintf(out, "%.6f\n", t);
        } else {
            fprintf(out, "%.6f,%.6f,%d\n", t, n->v_s, spike);
        }
    }
    return spikes;
}

int sim_run_multi2(FILE *out, Multi2 *n, double duration_ms, double dt_ms)
{
    return sim_run_multi2_ex(out, n, duration_ms, dt_ms, 0);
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
    cfg->dopamine = 1.0;
    cfg->plasticity_mode = SOMA_PLASTICITY_PAIRWISE;
    cfg->solver = SOMA_SOLVER_EULER;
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
    if (cfg->synapse_kind < 0 || cfg->synapse_kind > 5) {
        return -1;
    }
    if (cfg->synapse_kind >= SOMA_SYNAPSE_CHEMICAL &&
        cfg->synapse_kind <= SOMA_SYNAPSE_GABAB &&
        (cfg->tau_rise_ms <= 0.0 || cfg->tau_decay_ms <= cfg->tau_rise_ms)) {
        return -1;
    }
    if (cfg->plasticity_mode < 0 || cfg->plasticity_mode > 2 ||
        cfg->solver < SOMA_SOLVER_EULER || cfg->solver > SOMA_SOLVER_RK4) {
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

    if (cfg->synapse_kind == SOMA_SYNAPSE_ELECTRICAL) {
        /* Gap junction: corriente instantanea bidireccional segun la
         * diferencia de voltajes al inicio del paso. Sin retardo ni STDP. */
        for (long k = 1; k <= steps; ++k) {
            double t = (double)k * cfg->dt_ms;
            double i_gap_post = cfg->conductance_ns * (pre.v - post.v);
            double i_gap_pre = -i_gap_post;
            sim_lif_step(&pre, cfg->dt_ms, cfg->pre_i_ext + i_gap_pre, cfg->solver);
            sim_lif_step(&post, cfg->dt_ms, cfg->post_i_ext + i_gap_post, cfg->solver);
            int pre_spike = lif_check_spike(&pre, t);
            int post_spike = lif_check_spike(&post, t);
            if (pre_spike) {
                if (local.pre_first_spike < 0.0) local.pre_first_spike = t;
                local.pre_spikes++;
            }
            if (post_spike) {
                if (local.post_first_spike < 0.0) local.post_first_spike = t;
                local.post_spikes++;
            }
            write_pair_row_mode(out, t, &pre, &post, cfg->conductance_ns,
                                pre_spike, post_spike, spikes_only);
        }
    } else if (cfg->synapse_kind == SOMA_SYNAPSE_BASIC) {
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
            sim_lif_step(&pre, cfg->dt_ms, cfg->pre_i_ext, cfg->solver);
            sim_lif_step(&post, cfg->dt_ms, cfg->post_i_ext + i_syn, cfg->solver);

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
        {
            /* Presets de subclase GABA en el nucleo: fijan reversal/taus. */
            double rev_eff = cfg->reversal_mv;
            double rise_eff = cfg->tau_rise_ms;
            double decay_eff = cfg->tau_decay_ms;
            if (cfg->synapse_kind == SOMA_SYNAPSE_GABAA) {
                rev_eff = -80.0;
            } else if (cfg->synapse_kind == SOMA_SYNAPSE_GABAB) {
                rev_eff = -90.0;
                rise_eff = 50.0;
                decay_eff = 100.0;
            }
            chemical_init(&chem, cfg->delay_ms, cfg->conductance_ns,
                          rise_eff, decay_eff, rev_eff, 1);
        }
        if (cfg->synapse_kind == SOMA_SYNAPSE_NMDA) {
            chem.nmda = 1;
        }
        double bcm_activity = 0.0;
        double bcm_theta = 0.0;

        /* Ultimos spikes para el STDP pairwise online. */
        double last_pre_spike = -1.0;
        double last_post_spike = -1.0;

        for (long k = 1; k <= steps; ++k) {
            double t = (double)k * cfg->dt_ms;

            /* 1. Decaimiento cada paso y entrega de lo ya vencido
             * (activaciones programadas hace `delay` ms). */
            chemical_decay(&chem, cfg->dt_ms);
            chemical_deliver(&chem, t);
            if (cfg->plasticity_mode != SOMA_PLASTICITY_PAIRWISE) {
                chemical_trace_decay(&chem, cfg->dt_ms);
            }
            if (cfg->plasticity_mode == SOMA_PLASTICITY_BCM) {
                bcm_activity *= exp(-cfg->dt_ms / 20.0);
                bcm_theta += (cfg->dt_ms / 1000.0) *
                             (bcm_activity * bcm_activity - bcm_theta);
            }

            /* 2. Integrar neuronas. */
            double i_syn = chemical_current_pa(&chem, post.v);
            sim_lif_step(&pre, cfg->dt_ms, cfg->pre_i_ext, cfg->solver);
            sim_lif_step(&post, cfg->dt_ms, cfg->post_i_ext + i_syn, cfg->solver);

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

            /* 4. Plasticidad segun modo: pairwise (con dopamina), triplet
             * (pre antes que post en el mismo paso) o BCM. */
            if (cfg->plasticity_mode == SOMA_PLASTICITY_TRIPLET) {
                if (pre_spike) chemical_triplet_pre(&chem);
                if (post_spike) chemical_triplet_post(&chem);
            } else if (cfg->plasticity_mode == SOMA_PLASTICITY_BCM) {
                if (post_spike) {
                    chemical_bcm_post(&chem, chem.r_pre, bcm_activity, bcm_theta);
                    bcm_activity += 1.0;
                }
                if (pre_spike) chem.r_pre = 1.0;
            } else {
                if (post_spike && last_pre_spike >= 0.0) {
                    chemical_stdp_scaled(&chem, last_pre_spike, t,
                                         cfg->dopamine);
                }
                if (pre_spike && last_post_spike >= 0.0) {
                    chemical_stdp_scaled(&chem, t, last_post_spike,
                                         cfg->dopamine);
                }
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
    cfg->dopamine = 1.0;
    cfg->plasticity_mode = SOMA_PLASTICITY_PAIRWISE;
    cfg->solver = SOMA_SOLVER_EULER;
    cfg->event_driven = 0;
    cfg->topology = SOMA_TOPOLOGY_RANDOM;
    cfg->topo_param = 0.0;
    cfg->homeo_target_hz = 0.0;
    cfg->homeo_eta = 0.1;
    cfg->homeo_tau_ms = 1000.0;
    cfg->prune_period_steps = 0;
    cfg->prune_w_threshold = 0.05;
    cfg->record_idx = -1;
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
    cfg->corr_noise_frac = 0.0;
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

/* Añade una arista a la lista de la fase de generación. 0 ok, -1 sin memoria. */
static int net_push_edge(int **pre_io, int **post_io,
                         unsigned char **inhib_io,
                         long *n_io, long *cap_io,
                         int pre, int post, int inhib)
{
    if (*n_io == *cap_io) {
        long new_cap = (*cap_io == 0) ? 1024 : (*cap_io) * 2;
        int *new_pre = (int *)realloc(*pre_io, (size_t)new_cap * sizeof(int));
        int *new_post = (int *)realloc(*post_io, (size_t)new_cap * sizeof(int));
        unsigned char *new_inhib = (unsigned char *)realloc(
            *inhib_io, (size_t)new_cap * sizeof(unsigned char));
        if (new_pre == NULL || new_post == NULL || new_inhib == NULL) {
            free(new_pre);
            free(new_post);
            free(new_inhib);
            return -1;
        }
        *pre_io = new_pre;
        *post_io = new_post;
        *inhib_io = new_inhib;
        *cap_io = new_cap;
    }
    long e = (*n_io)++;
    (*pre_io)[e] = pre;
    (*post_io)[e] = post;
    (*inhib_io)[e] = (unsigned char)inhib;
    return 0;
}

/* ---- Kernel dirigido por eventos (sim_run_network, event_driven) ----
 * Evaluacion perezosa: el voltaje de cada neurona y la conductancia de
 * cada sinapsis solo se materializan cuando algo los toca, avanzando
 * con la exponencial exacta de su ventana congelada (veq/tau_eff del
 * ultimo recalculo). Los spikes se predicen analiticamente con la
 * conductancia congelada en el ultimo recalculo; un recálculo acotado
 * (ventana maxima de 10*dt sobre neuronas con entrada activa) acota
 * el error de esa congelacion. Solo quimica LIF pairwise (la
 * validacion de sim_run_network rechaza el resto de modos). */
typedef struct {
    double t;
    int idx; /* sinapsis (heap de entregas) o neurona (heap de spikes) */
    int ver; /* version de la prediccion (solo heap de spikes) */
} NetEvItem;

static int net_ev_less(const NetEvItem *a, const NetEvItem *b)
{
    if (a->t != b->t) return a->t < b->t;
    if (a->idx != b->idx) return a->idx < b->idx;
    return a->ver < b->ver;
}

static int net_ev_push(NetEvItem **arr, size_t *n, size_t *cap,
                       NetEvItem it)
{
    if (*n == *cap) {
        size_t new_cap = (*cap == 0) ? 1024 : (*cap) * 2;
        NetEvItem *new_arr = (NetEvItem *)realloc(*arr,
                                                  new_cap * sizeof(NetEvItem));
        if (new_arr == NULL) return -1;
        *arr = new_arr;
        *cap = new_cap;
    }
    size_t i = (*n)++;
    (*arr)[i] = it;
    while (i > 0) {
        size_t parent = (i - 1) / 2;
        if (!net_ev_less(&(*arr)[i], &(*arr)[parent])) break;
        NetEvItem tmp = (*arr)[i];
        (*arr)[i] = (*arr)[parent];
        (*arr)[parent] = tmp;
        i = parent;
    }
    return 0;
}

static int net_ev_pop(NetEvItem **arr, size_t *n, NetEvItem *out)
{
    if (*n == 0) return -1;
    *out = (*arr)[0];
    (*arr)[0] = (*arr)[*n - 1];
    (*n)--;
    size_t i = 0;
    for (;;) {
        size_t l = 2 * i + 1;
        size_t r = l + 1;
        size_t smallest = i;
        if (l < *n && net_ev_less(&(*arr)[l], &(*arr)[smallest])) {
            smallest = l;
        }
        if (r < *n && net_ev_less(&(*arr)[r], &(*arr)[smallest])) {
            smallest = r;
        }
        if (smallest == i) break;
        NetEvItem tmp = (*arr)[i];
        (*arr)[i] = (*arr)[smallest];
        (*arr)[smallest] = tmp;
        i = smallest;
    }
    return 0;
}

typedef struct {
    const NetworkConfig *cfg;
    LIF *neurons;
    ChemicalSynapse *chems;
    const unsigned char *syn_inhib;
    const long *in_start;
    const long *in_ids;
    double chem_peak;
    double chem_peak_inh;
    double *v_last;    /* ultimo t de evaluacion por neurona */
    double *veq;       /* equilibrio congelado por neurona */
    double *tau_eff;   /* tau efectiva congelada por neurona */
    double *next_spike;
    double *last_g;    /* G total en el ultimo recalculo */
    int *ver;
    double *syn_last;  /* ultimo t de decaimiento por sinapsis */
    NetEvItem *spike_heap;
    size_t spike_n;
    size_t spike_cap;
    int oom;
} NetEvCtx;

static void net_ev_eval_v(NetEvCtx *ctx, int i, double t)
{
    if (t <= ctx->v_last[i]) return;
    double f = exp(-(t - ctx->v_last[i]) / ctx->tau_eff[i]);
    LIF *n = &ctx->neurons[i];
    n->v = ctx->veq[i] + (n->v - ctx->veq[i]) * f;
    ctx->v_last[i] = t;
}

static void net_ev_eval_syn(NetEvCtx *ctx, long e, double t)
{
    double d = t - ctx->syn_last[e];
    if (d <= 0.0) return;
    ChemicalSynapse *s = &ctx->chems[e];
    double tau_d = ctx->syn_inhib[e] ? ctx->cfg->inhibitory_tau_decay_ms
                                     : ctx->cfg->tau_decay_ms;
    double tau_r = ctx->syn_inhib[e] ? ctx->cfg->inhibitory_tau_rise_ms
                                     : ctx->cfg->tau_rise_ms;
    s->g = syn_flush(s->g * exp(-d / tau_d));
    s->g_rise = syn_flush(s->g_rise * exp(-d / tau_r));
    ctx->syn_last[e] = t;
}

static double net_ev_geff(NetEvCtx *ctx, long e)
{
    ChemicalSynapse *s = &ctx->chems[e];
    double peak = ctx->syn_inhib[e] ? ctx->chem_peak_inh : ctx->chem_peak;
    if (peak <= 0.0) return 0.0;
    double geff = s->conductance * (s->w / 0.5) *
                  (s->g - s->g_rise) / peak;
    return geff > 0.0 ? geff : 0.0;
}

/* Recalcula equilibrio y prediccion de spike de la neurona i en t. */
static void net_ev_recompute(NetEvCtx *ctx, int i, double t)
{
    const NetworkConfig *cfg = ctx->cfg;
    LIF *n = &ctx->neurons[i];
    net_ev_eval_v(ctx, i, t);
    double G = 0.0;
    double GE = 0.0;
    for (long ix = ctx->in_start[i]; ix < ctx->in_start[i + 1]; ++ix) {
        long e = ctx->in_ids[ix];
        net_ev_eval_syn(ctx, e, t);
        double geff = net_ev_geff(ctx, e);
        G += geff;
        GE += geff * ctx->chems[e].reversal;
    }
    double r_e3 = n->r_m * 1e-3;
    double denom = 1.0 + r_e3 * G;
    ctx->veq[i] = (n->v_rest + r_e3 * (n->i_ext + GE)) / denom;
    ctx->tau_eff[i] = n->tau_m / denom;
    ctx->v_last[i] = t;
    ctx->last_g[i] = G;
    ctx->ver[i]++;
    ctx->next_spike[i] = INFINITY;
    if (ctx->veq[i] > n->v_thresh && n->v < n->v_thresh) {
        double ts = t + ctx->tau_eff[i] *
                      log((ctx->veq[i] - n->v) /
                          (ctx->veq[i] - n->v_thresh));
        /* Iteracion con decaimiento: reevaluar G en ts (copias
         * decaidas, sin mutar syn_last) y extender la prediccion si
         * el equilibrio decaido ya no cruza o cruza mas tarde. */
        for (int iter = 0; iter < 3 && isfinite(ts) && ts > t; ++iter) {
            double G2 = 0.0;
            double GE2 = 0.0;
            for (long ix = ctx->in_start[i]; ix < ctx->in_start[i + 1];
                 ++ix) {
                long e = ctx->in_ids[ix];
                ChemicalSynapse *s = &ctx->chems[e];
                double d = ts - ctx->syn_last[e];
                double tau_d = ctx->syn_inhib[e]
                    ? cfg->inhibitory_tau_decay_ms : cfg->tau_decay_ms;
                double tau_r = ctx->syn_inhib[e]
                    ? cfg->inhibitory_tau_rise_ms : cfg->tau_rise_ms;
                double g_ts = d > 0.0 ? s->g * exp(-d / tau_d) : s->g;
                double gr_ts = d > 0.0 ? s->g_rise * exp(-d / tau_r)
                                       : s->g_rise;
                double peak = ctx->syn_inhib[e] ? ctx->chem_peak_inh
                                                : ctx->chem_peak;
                if (peak <= 0.0) continue;
                double geff = s->conductance * (s->w / 0.5) *
                              (g_ts - gr_ts) / peak;
                if (geff <= 0.0) continue;
                G2 += geff;
                GE2 += geff * s->reversal;
            }
            double denom2 = 1.0 + r_e3 * G2;
            double veq2 = (n->v_rest + r_e3 * (n->i_ext + GE2)) / denom2;
            if (veq2 <= n->v_thresh) {
                ts = INFINITY;
                break;
            }
            double tau2 = n->tau_m / denom2;
            double v_ts = ctx->veq[i] + (n->v - ctx->veq[i]) *
                          exp(-(ts - t) / ctx->tau_eff[i]);
            if (v_ts >= n->v_thresh) break; /* ya cruza en ts */
            double ts2 = ts + tau2 * log((veq2 - v_ts) /
                                         (veq2 - n->v_thresh));
            if (!(ts2 > ts)) break;
            ts = ts2;
        }
        /* ISI minimo = dt (como el chequeo por paso del tick) y
         * horizonte minimo de prediccion dt: sin el, en regimenes
         * rigidos tau_eff->0 y la cascada de eventos no avanza en
         * tiempo (Zeno) aunque cada ISI individual respete dt. */
        if (isfinite(ts) && n->t_last_spike >= 0.0 &&
            ts < n->t_last_spike + cfg->dt_ms) {
            ts = n->t_last_spike + cfg->dt_ms;
        }
        if (isfinite(ts) && ts < t + cfg->dt_ms) {
            ts = t + cfg->dt_ms;
        }
        if (ts > t && isfinite(ts)) {
            ctx->next_spike[i] = ts;
            NetEvItem it;
            it.t = ts;
            it.idx = i;
            it.ver = ctx->ver[i];
            if (net_ev_push(&ctx->spike_heap, &ctx->spike_n,
                            &ctx->spike_cap, it) != 0) {
                ctx->oom = 1;
            }
        }
    }
    (void)cfg;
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
        cfg->noise_sigma_pa < 0.0 ||
        cfg->corr_noise_frac < 0.0 || cfg->corr_noise_frac > 1.0 ||
        cfg->adapt_step_pa < 0.0 ||
        (cfg->adapt_step_pa > 0.0 && cfg->adapt_tau_ms <= 0.0) ||
        cfg->homeo_target_hz < 0.0 || cfg->homeo_eta < 0.0 ||
        (cfg->homeo_target_hz > 0.0 && cfg->homeo_tau_ms <= 0.0) ||
        cfg->prune_period_steps < 0 || cfg->prune_w_threshold < 0.0 ||
        cfg->record_idx < -1 || cfg->record_idx >= cfg->n_neurons ||
        cfg->topology < 0 || cfg->topology > 4 ||
        cfg->plasticity_mode < 0 || cfg->plasticity_mode > 2 ||
        cfg->solver < SOMA_SOLVER_EULER || cfg->solver > SOMA_SOLVER_RK4 ||
        cfg->connect_prob < 0.0 || cfg->connect_prob > 1.0) {
        return -1;
    }
    if (cfg->synapse_kind < 0 || cfg->synapse_kind > 5) {
        return -1;
    }
    if (cfg->synapse_kind >= SOMA_SYNAPSE_CHEMICAL &&
        cfg->synapse_kind <= SOMA_SYNAPSE_GABAB &&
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
    const int chemical = (cfg->synapse_kind >= SOMA_SYNAPSE_CHEMICAL &&
                          cfg->synapse_kind <= SOMA_SYNAPSE_GABAB);
    /* El kernel de eventos cubre hoy quimica LIF pairwise en estado
     * puro; el resto de modos se rechaza explicito (no se simula en
     * silencio con otra semantica). */
    if (cfg->event_driven &&
        !(cfg->synapse_kind != SOMA_SYNAPSE_BASIC &&
          cfg->synapse_kind != SOMA_SYNAPSE_NMDA &&
          cfg->synapse_kind != SOMA_SYNAPSE_ELECTRICAL &&
          cfg->plasticity_mode == SOMA_PLASTICITY_PAIRWISE &&
          cfg->solver == SOMA_SOLVER_EULER &&
          cfg->noise_sigma_pa == 0.0 && cfg->adapt_step_pa == 0.0 &&
          cfg->homeo_target_hz == 0.0 && cfg->prune_period_steps == 0 &&
          cfg->record_idx < 0)) {
        return -1;
    }
    long steps = sim_steps(cfg->duration_ms, cfg->dt_ms);

    LIF *neurons = NULL;
    double *i_syn = NULL;
    unsigned char *spiked = NULL;
    int *spike_list = NULL;
    double *last_pre = NULL;
    double *last_post = NULL;
    double *adapt = NULL;
    double *rate_est = NULL;
    double *thresh_off = NULL;
    double *post_act = NULL;
    double *theta_arr = NULL;
    unsigned char *syn_is_basic = NULL;
    unsigned char *syn_active = NULL;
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
    rate_est = (double *)calloc((size_t)n, sizeof(double));
    thresh_off = (double *)calloc((size_t)n, sizeof(double));
    post_act = (double *)calloc((size_t)n, sizeof(double));
    theta_arr = (double *)calloc((size_t)n, sizeof(double));
    if (neurons == NULL || i_syn == NULL || spiked == NULL ||
        spike_list == NULL || last_pre == NULL || last_post == NULL ||
        adapt == NULL || rate_est == NULL || thresh_off == NULL ||
        post_act == NULL || theta_arr == NULL) {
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

    /* Generacion de aristas segun topologia (RNG de conectividad) y luego
     * creacion de sinapsis en orden de arista (RNG de heterogeneidad).
     * random/spatial/layered saltan geometricamente entre candidatos
     * (O(E) esperado); smallworld y scalefree usan sus propios sorteos
     * documentados en sim.h. */
    {
        NetRng rng;
        rng.state = (unsigned long long)cfg->seed | 1ULL;
        if (rng.state == 0) {
            rng.state = 0x9E3779B97F4A7C15ULL;
        }

        if (cfg->topology == SOMA_TOPOLOGY_SMALLWORLD) {
            int kk = (int)llround(cfg->connect_prob * (double)n);
            if (kk < 2) kk = 2;
            int half = kk / 2;
            if (half < 1) half = 1;
            double beta = (cfg->topo_param > 0.0) ? cfg->topo_param : 0.1;
            for (int i = 0; i < n; ++i) {
                for (int off = 1; off <= half; ++off) {
                    int j = (i + off) % n;
                    if (net_rng_uniform(&rng) < beta) {
                        int cand = (int)(net_rng_uniform(&rng) * (double)n);
                        if (cand >= 0 && cand < n && cand != i) j = cand;
                    }
                    if (net_push_edge(&syn_pre, &syn_post, &syn_inhib,
                                      &n_syn, &syn_cap, i, j,
                                      neuron_is_inhibitory(i, n, n_inhib)) != 0) {
                        goto fail;
                    }
                }
            }
        } else if (cfg->topology == SOMA_TOPOLOGY_SCALE_FREE) {
            int m = (cfg->topo_param >= 1.0) ? (int)cfg->topo_param : 2;
            if (m > n - 1) m = n - 1;
            long *deg = (long *)calloc((size_t)n, sizeof(long));
            int *chosen = (int *)malloc((size_t)(m > 0 ? m : 1) * sizeof(int));
            if (deg == NULL || chosen == NULL) {
                free(deg);
                free(chosen);
                goto fail;
            }
            int init_nodes = m + 1;
            if (init_nodes > n) init_nodes = n;
            for (int a = 0; a < init_nodes; ++a) {
                for (int b = 0; b < init_nodes; ++b) {
                    if (a == b) continue;
                    if (net_push_edge(&syn_pre, &syn_post, &syn_inhib,
                                      &n_syn, &syn_cap, a, b,
                                      neuron_is_inhibitory(a, n, n_inhib)) != 0) {
                        free(deg);
                        free(chosen);
                        goto fail;
                    }
                    deg[a]++;
                    deg[b]++;
                }
            }
            for (int v = init_nodes; v < n; ++v) {
                int picked = 0;
                while (picked < m) {
                    long total = 0;
                    for (int u = 0; u < v; ++u) total += deg[u];
                    if (total <= 0) break;
                    double r = net_rng_uniform(&rng) * (double)total;
                    int pick = v - 1;
                    long cum = 0;
                    for (int u = 0; u < v; ++u) {
                        cum += deg[u];
                        if (r < (double)cum) { pick = u; break; }
                    }
                    int dup = 0;
                    for (int q = 0; q < picked; ++q) {
                        if (chosen[q] == pick) dup = 1;
                    }
                    if (!dup) chosen[picked++] = pick;
                }
                for (int q = 0; q < picked; ++q) {
                    int t = chosen[q];
                    if (net_push_edge(&syn_pre, &syn_post, &syn_inhib,
                                      &n_syn, &syn_cap, v, t,
                                      neuron_is_inhibitory(v, n, n_inhib)) != 0) {
                        free(deg);
                        free(chosen);
                        goto fail;
                    }
                    deg[v]++;
                    deg[t]++;
                }
            }
            free(chosen);
            free(deg);
        } else {
            /* Generacion O(E): salto geometrico entre candidatos por
             * fila en vez de barrer los N^2 pares sorteando cada uno.
             * Misma distribucion (Bernoulli(p) por par), distinto
             * consumo del RNG: las redes con semilla cambian respecto
             * al barrido O(N^2) historico (el espejo VM replica este
             * algoritmo). Spatial usa p como envolvente y acepta cada
             * candidato con prob. exp(-d/sigma) (thinning exacto);
             * layered solo visita el bloque de la capa siguiente. */
            double sigma = (cfg->topo_param > 0.0) ? cfg->topo_param : 0.1;
            int layers = (cfg->topo_param >= 1.0) ? (int)cfg->topo_param : 4;
            int is_spatial = cfg->topology == SOMA_TOPOLOGY_SPATIAL;
            int is_layered = cfg->topology == SOMA_TOPOLOGY_LAYERED;
            double prob = cfg->connect_prob;
            for (int i = 0; i < n; ++i) {
                long slot_count;
                int blo = 0;
                if (is_layered) {
                    int li = i * layers / n;
                    if (li + 1 >= layers) continue;
                    blo = (int)(((long)(li + 1) * n + layers - 1) / layers);
                    int bhi = (int)(((long)(li + 2) * n + layers - 1) /
                                     layers);
                    if (bhi > n) bhi = n;
                    slot_count = (long)(bhi - blo);
                } else {
                    slot_count = (long)n - 1;
                }
                if (slot_count <= 0 || prob <= 0.0) continue;
                if (prob >= 1.0 && !is_spatial) {
                    for (long slot = 0; slot < slot_count; ++slot) {
                        int j = is_layered ? blo + (int)slot
                                           : (slot < i ? (int)slot
                                                       : (int)slot + 1);
                        if (net_push_edge(&syn_pre, &syn_post, &syn_inhib,
                                          &n_syn, &syn_cap, i, j,
                                          neuron_is_inhibitory(i, n, n_inhib)) != 0) {
                            goto fail;
                        }
                    }
                    continue;
                }
                if (prob >= 1.0 && is_spatial) {
                    /* Denso: barrido por fila con aceptacion exp(-d/sigma). */
                    for (int j = 0; j < n; ++j) {
                        if (j == i) continue;
                        double d = fabs((double)i - (double)j) / (double)n;
                        if (d > 0.5) d = 1.0 - d;
                        if (net_rng_uniform(&rng) >= exp(-d / sigma)) continue;
                        if (net_push_edge(&syn_pre, &syn_post, &syn_inhib,
                                          &n_syn, &syn_cap, i, j,
                                          neuron_is_inhibitory(i, n, n_inhib)) != 0) {
                            goto fail;
                        }
                    }
                    continue;
                }
                double denom_log = log(1.0 - prob);
                long slot = -1;
                for (;;) {
                    double u = net_rng_uniform(&rng);
                    long gap = (long)floor(log(1.0 - u) / denom_log);
                    slot += gap + 1;
                    if (slot >= slot_count) break;
                    int j = is_layered ? blo + (int)slot
                                       : (slot < i ? (int)slot
                                                   : (int)slot + 1);
                    if (is_spatial) {
                        double d = fabs((double)i - (double)j) / (double)n;
                        if (d > 0.5) d = 1.0 - d;
                        if (net_rng_uniform(&rng) >= exp(-d / sigma)) {
                            continue;
                        }
                    }
                    if (net_push_edge(&syn_pre, &syn_post, &syn_inhib,
                                      &n_syn, &syn_cap, i, j,
                                      neuron_is_inhibitory(i, n, n_inhib)) != 0) {
                        goto fail;
                    }
                }
            }
        }
    }

    /* Creacion de las sinapsis desde la lista de aristas. */
    if (n_syn > 0) {
        syn_is_basic = (unsigned char *)calloc((size_t)n_syn, sizeof(unsigned char));
        syn_active = (unsigned char *)malloc((size_t)n_syn * sizeof(unsigned char));
        if (chemical) {
            chems = (ChemicalSynapse *)malloc((size_t)n_syn * sizeof(ChemicalSynapse));
        } else {
            basics = (Synapse *)malloc((size_t)n_syn * sizeof(Synapse));
        }
        if (syn_is_basic == NULL || syn_active == NULL ||
            (chemical && chems == NULL) || (!chemical && basics == NULL)) {
            goto fail;
        }
        memset(syn_active, 1, (size_t)n_syn * sizeof(unsigned char));
        for (long e = 0; e < n_syn; ++e) {
            int j = syn_post[e];
            int inhib = syn_inhib[e];
            double cond_factor = 1.0 +
                (net_rng_uniform(&het_rng) * 2.0 - 1.0) *
                cfg->conductance_spread;
            if (cond_factor < 0.05) cond_factor = 0.05;
            if (cfg->synapse_kind == SOMA_SYNAPSE_ELECTRICAL) {
                syn_is_basic[e] = 2;
                synapse_init(&basics[e], 0.0,
                             cfg->conductance_ns * cond_factor, 0.0, j);
            } else if (chemical) {
                double rev_e = inhib ? cfg->inhibitory_reversal_mv
                                     : cfg->reversal_mv;
                double cond_e = (inhib ? cfg->inhibitory_conductance_ns
                                       : cfg->conductance_ns) * cond_factor;
                double delay_e = inhib ? cfg->inhibitory_delay_ms
                                        : cfg->delay_ms;
                double rise_e = inhib ? cfg->inhibitory_tau_rise_ms
                                      : cfg->tau_rise_ms;
                double decay_e = inhib ? cfg->inhibitory_tau_decay_ms
                                       : cfg->tau_decay_ms;
                if (!inhib && cfg->synapse_kind == SOMA_SYNAPSE_GABAA) {
                    rev_e = -80.0;
                } else if (!inhib && cfg->synapse_kind == SOMA_SYNAPSE_GABAB) {
                    rev_e = -90.0;
                    rise_e = 50.0;
                    decay_e = 100.0;
                }
                chemical_init(&chems[e], delay_e, cond_e, rise_e, decay_e,
                              rev_e, j);
                if (cfg->synapse_kind == SOMA_SYNAPSE_NMDA && !inhib) {
                    chems[e].nmda = 1;
                }
                syn_is_basic[e] = 0;
            } else {
                double rev_e = inhib ? cfg->inhibitory_reversal_mv
                                     : cfg->reversal_mv;
                double cond_e = (inhib ? cfg->inhibitory_conductance_ns
                                       : cfg->conductance_ns) * cond_factor;
                double delay_e = inhib ? cfg->inhibitory_delay_ms
                                        : cfg->delay_ms;
                synapse_init(&basics[e], delay_e, cond_e, rev_e, j);
                syn_is_basic[e] = 1;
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
    double homeo_decay = 1.0;
    if (cfg->homeo_target_hz > 0.0) {
        homeo_decay = exp(-cfg->dt_ms / cfg->homeo_tau_ms);
    }
    double bcm_decay = exp(-cfg->dt_ms / 20.0);
    /* Ruido correlado: varianza total constante sigma^2 repartida entre
     * componente independiente (1-f) y compartida por paso (f). Con
     * f=0 no se sortea componente compartida: flujo identico al previo. */
    double noise_indep_scale = sqrt(1.0 - cfg->corr_noise_frac);
    double noise_shared_scale = sqrt(cfg->corr_noise_frac);

    if (cfg->record_idx >= 0) {
        fprintf(out, "time_ms,v_mv\n");
    } else {
        fprintf(out, "time_ms,neuron\n");
    }
    long total_spikes = 0;

    if (cfg->event_driven) {
        NetEvCtx ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.cfg = cfg;
        ctx.neurons = neurons;
        ctx.chems = chems;
        ctx.syn_inhib = syn_inhib;
        ctx.in_start = in_start;
        ctx.in_ids = in_ids;
        ctx.chem_peak = chem_peak;
        ctx.chem_peak_inh = chem_peak_inh;
        ctx.v_last = (double *)calloc((size_t)n, sizeof(double));
        ctx.veq = (double *)malloc((size_t)n * sizeof(double));
        ctx.tau_eff = (double *)malloc((size_t)n * sizeof(double));
        ctx.next_spike = (double *)malloc((size_t)n * sizeof(double));
        ctx.last_g = (double *)calloc((size_t)n, sizeof(double));
        ctx.ver = (int *)calloc((size_t)n, sizeof(int));
        ctx.syn_last = (double *)calloc((size_t)(n_syn > 0 ? n_syn : 1),
                                        sizeof(double));
        int *dirty_mark = (int *)calloc((size_t)n, sizeof(int));
        int *active_list = (int *)malloc((size_t)n * sizeof(int));
        unsigned char *in_active = (unsigned char *)calloc((size_t)n, 1);
        int *dirty_posts = (int *)malloc((size_t)n * sizeof(int));
        int *spiked_list = (int *)malloc((size_t)n * sizeof(int));
        NetEvItem *deliv = NULL;
        size_t deliv_n = 0;
        size_t deliv_cap = 0;
        size_t active_n = 0;
        int ev_ok = ctx.v_last != NULL && ctx.veq != NULL &&
                    ctx.tau_eff != NULL && ctx.next_spike != NULL &&
                    ctx.last_g != NULL && ctx.ver != NULL &&
                    ctx.syn_last != NULL && dirty_mark != NULL &&
                    active_list != NULL && in_active != NULL &&
                    dirty_posts != NULL && spiked_list != NULL;
        double now = 0.0;
        double duration = cfg->duration_ms;
        double max_advance = cfg->dt_ms * 10.0;
        double cap_end = max_advance;
        int dirty_epoch = 0;
        if (ev_ok) {
            for (int i = 0; i < n; ++i) {
                ctx.veq[i] = neurons[i].v_rest;
                ctx.tau_eff[i] = neurons[i].tau_m;
                ctx.next_spike[i] = INFINITY;
            }
            for (int i = 0; i < n && !ctx.oom; ++i) {
                net_ev_recompute(&ctx, i, 0.0);
            }
            if (ctx.oom) ev_ok = 0;
        }
        while (ev_ok && now < duration) {
            while (ctx.spike_n > 0) {
                NetEvItem *top = &ctx.spike_heap[0];
                if (top->ver == ctx.ver[top->idx] &&
                    top->t == ctx.next_spike[top->idx]) {
                    break;
                }
                NetEvItem discarded;
                net_ev_pop(&ctx.spike_heap, &ctx.spike_n, &discarded);
            }
            double t_next = duration;
            if (cap_end < t_next) t_next = cap_end;
            if (deliv_n > 0 && deliv[0].t < t_next) t_next = deliv[0].t;
            if (ctx.spike_n > 0 && ctx.spike_heap[0].t < t_next) {
                t_next = ctx.spike_heap[0].t;
            }
            if (t_next < now) t_next = now;
            now = t_next;

            /* Entregas en este instante (lote): activar y recalcular
             * los posts una sola vez por lote. */
            size_t dn = 0;
            dirty_epoch++;
            while (deliv_n > 0 && deliv[0].t <= now + 1e-9) {
                NetEvItem it;
                net_ev_pop(&deliv, &deliv_n, &it);
                long e = it.idx;
                net_ev_eval_syn(&ctx, e, now);
                chemical_activate(&chems[e]);
                int post = syn_post[e];
                if (!in_active[post]) {
                    in_active[post] = 1;
                    active_list[active_n++] = post;
                }
                if (dirty_mark[post] != dirty_epoch) {
                    dirty_mark[post] = dirty_epoch;
                    dirty_posts[dn++] = post;
                }
            }
            for (size_t j = 0; j < dn && !ctx.oom; ++j) {
                net_ev_recompute(&ctx, dirty_posts[j], now);
            }
            if (ctx.oom) ev_ok = 0;

            /* Spikes debidos en este instante (lote simultaneo). */
            size_t sn = 0;
            while (ctx.spike_n > 0) {
                NetEvItem *top = &ctx.spike_heap[0];
                if (top->ver != ctx.ver[top->idx] ||
                    top->t != ctx.next_spike[top->idx]) {
                    NetEvItem discarded;
                    net_ev_pop(&ctx.spike_heap, &ctx.spike_n, &discarded);
                    continue;
                }
                if (top->t > now + 1e-9) break;
                NetEvItem it;
                net_ev_pop(&ctx.spike_heap, &ctx.spike_n, &it);
                int i = it.idx;
                ctx.next_spike[i] = INFINITY;
                ctx.ver[i]++;
                spiked_list[sn++] = i;
            }
            size_t an = 0;
            for (size_t si = 0; si < sn && ev_ok; ++si) {
                int s = spiked_list[si];
                net_ev_eval_v(&ctx, s, now);
                if (neurons[s].v < neurons[s].v_thresh - 1e-7) {
                    /* La congelacion no cruzo al evaluar: reprogramar. */
                    net_ev_recompute(&ctx, s, now);
                    continue;
                }
                neurons[s].v = neurons[s].v_reset;
                neurons[s].t_last_spike = now;
                fprintf(out, "%.6f,%d\n", now, s);
                total_spikes++;
                spiked_list[an++] = s;
                for (long ix = in_start[s]; ix < in_start[s + 1]; ++ix) {
                    long e = in_ids[ix];
                    int pre = syn_pre[e];
                    if (last_pre[pre] >= 0.0) {
                        chemical_stdp_scaled(&chems[e], last_pre[pre], now,
                                             cfg->dopamine);
                    }
                }
                for (long e = out_start[s]; e < out_start[s + 1]; ++e) {
                    int post = syn_post[e];
                    if (last_post[post] >= 0.0) {
                        chemical_stdp_scaled(&chems[e], now,
                                             last_post[post], cfg->dopamine);
                    }
                    double delay_e = syn_inhib[e]
                        ? cfg->inhibitory_delay_ms : cfg->delay_ms;
                    NetEvItem dit;
                    dit.t = now + delay_e;
                    dit.idx = (int)e;
                    dit.ver = 0;
                    if (net_ev_push(&deliv, &deliv_n, &deliv_cap, dit) != 0) {
                        ev_ok = 0;
                    }
                }
            }
            sn = an;
            for (size_t si = 0; si < sn; ++si) {
                last_pre[spiked_list[si]] = now;
                last_post[spiked_list[si]] = now;
            }
            for (size_t si = 0; si < sn && !ctx.oom; ++si) {
                net_ev_recompute(&ctx, spiked_list[si], now);
            }
            if (ctx.oom) ev_ok = 0;

            /* Recalculo acotado: al agotar la ventana, refrescar las
             * predicciones de neuronas con entrada aun activa (la
             * congelacion caduca: las conductancias decaen). */
            if (ev_ok && now >= cap_end - 1e-12 && now < duration) {
                cap_end = now + max_advance;
                size_t w = 0;
                for (size_t ai = 0; ai < active_n && !ctx.oom; ++ai) {
                    int i = active_list[ai];
                    net_ev_recompute(&ctx, i, now);
                    if (ctx.last_g[i] > 1e-12) {
                        active_list[w++] = i;
                    } else {
                        in_active[i] = 0;
                    }
                }
                active_n = w;
                if (ctx.oom) ev_ok = 0;
            }
        }
        free(ctx.v_last);
        free(ctx.veq);
        free(ctx.tau_eff);
        free(ctx.next_spike);
        free(ctx.last_g);
        free(ctx.ver);
        free(ctx.syn_last);
        free(ctx.spike_heap);
        free(deliv);
        free(dirty_mark);
        free(active_list);
        free(in_active);
        free(dirty_posts);
        free(spiked_list);
        if (!ev_ok) goto fail;
        goto event_done;
    }

    for (long k = 1; k <= steps; ++k) {
        double t = (double)k * cfg->dt_ms;
        memset(i_syn, 0, (size_t)n * sizeof(double));

        for (long e = 0; e < n_syn; ++e) {
            if (!syn_active[e]) continue;
            int post = syn_post[e];
            if (syn_is_basic[e] == 2) {
                /* Gap junction: instantanea y bidireccional. */
                double g = basics[e].conductance;
                double vpre = neurons[syn_pre[e]].v;
                double vpost = neurons[post].v;
                i_syn[post] += g * (vpre - vpost);
                i_syn[syn_pre[e]] += g * (vpost - vpre);
            } else if (syn_is_basic[e] == 1) {
                double g = 0.0;
                synapse_deliver(&basics[e], t, &g);
                if (g != 0.0) {
                    i_syn[post] += synapse_current_pa(
                        g, basics[e].reversal, neurons[post].v);
                }
            } else {
                ChemicalSynapse *s = &chems[e];
                /* Quieta: sin conductancia, sin spike en camino y, en
                 * triplet/BCM, con las trazas ya en 0 (un spike post las
                 * sube aunque la sinapsis este quieta, y deben decaer). */
                if (s->g == 0.0 && s->g_rise == 0.0 &&
                    !s->pending_scheduled &&
                    (cfg->plasticity_mode == SOMA_PLASTICITY_PAIRWISE ||
                     chemical_traces_zero(s))) {
                    continue; /* quieta: sin coste */
                }
                if (syn_inhib[e]) {
                    s->g = syn_flush(s->g * decay_g_inh);
                    s->g_rise = syn_flush(s->g_rise * decay_rise_inh);
                    chemical_deliver(s, t);
                    i_syn[post] += chemical_current_pa_peak(
                        s, neurons[post].v, chem_peak_inh);
                } else {
                    s->g = syn_flush(s->g * decay_g);
                    s->g_rise = syn_flush(s->g_rise * decay_rise);
                    chemical_deliver(s, t);
                    i_syn[post] += chemical_current_pa_peak(
                        s, neurons[post].v, chem_peak);
                }
                if (cfg->plasticity_mode != SOMA_PLASTICITY_PAIRWISE) {
                    chemical_trace_decay(s, cfg->dt_ms);
                }
            }
        }

        double shared_noise = (cfg->noise_sigma_pa > 0.0 &&
                               cfg->corr_noise_frac > 0.0)
            ? gauss_next(&noise_rng) : 0.0;
        int n_spiked = 0;
        for (int i = 0; i < n; ++i) {
            double i_total = neurons[i].i_ext + i_syn[i];
            if (cfg->adapt_step_pa > 0.0) {
                adapt[i] *= adapt_factor;
                i_total -= adapt[i];
            }
            if (cfg->noise_sigma_pa > 0.0) {
                i_total += cfg->noise_sigma_pa *
                    (noise_indep_scale * gauss_next(&noise_rng) +
                     noise_shared_scale * shared_noise);
            }
            if (cfg->homeo_target_hz > 0.0) {
                rate_est[i] *= homeo_decay;
                thresh_off[i] += cfg->homeo_eta *
                                 (rate_est[i] - cfg->homeo_target_hz) *
                                 cfg->dt_ms / 1000.0;
                if (thresh_off[i] > 10.0) thresh_off[i] = 10.0;
                if (thresh_off[i] < -10.0) thresh_off[i] = -10.0;
                neurons[i].v_thresh = cfg->lif_params.v_thresh + thresh_off[i];
            }
            if (cfg->plasticity_mode == SOMA_PLASTICITY_BCM) {
                post_act[i] *= bcm_decay;
                theta_arr[i] += (cfg->dt_ms / 1000.0) *
                                (post_act[i] * post_act[i] - theta_arr[i]);
            }
            sim_lif_step(&neurons[i], cfg->dt_ms, i_total, cfg->solver);
            if (lif_check_spike(&neurons[i], t)) {
                spiked[i] = 1;
                spike_list[n_spiked++] = i;
                if (cfg->adapt_step_pa > 0.0) {
                    adapt[i] += cfg->adapt_step_pa;
                }
                if (cfg->homeo_target_hz > 0.0) {
                    rate_est[i] += 1000.0 / cfg->homeo_tau_ms;
                }
            }
        }
        total_spikes += n_spiked;

        if (n_spiked > 0 && chemical) {
            if (cfg->plasticity_mode == SOMA_PLASTICITY_TRIPLET) {
                for (int s2 = 0; s2 < n_spiked; ++s2) {
                    int pre = spike_list[s2];
                    for (long e = out_start[pre]; e < out_start[pre + 1]; ++e) {
                        if (!syn_active[e] || syn_is_basic[e] != 0) continue;
                        chemical_triplet_pre(&chems[e]);
                        chemical_schedule(&chems[e], t);
                    }
                }
                for (int s2 = 0; s2 < n_spiked; ++s2) {
                    int post = spike_list[s2];
                    for (long idx = in_start[post]; idx < in_start[post + 1]; ++idx) {
                        long e = in_ids[idx];
                        if (!syn_active[e] || syn_is_basic[e] != 0) continue;
                        chemical_triplet_post(&chems[e]);
                    }
                }
            } else if (cfg->plasticity_mode == SOMA_PLASTICITY_BCM) {
                for (int s2 = 0; s2 < n_spiked; ++s2) {
                    int post = spike_list[s2];
                    for (long idx = in_start[post]; idx < in_start[post + 1]; ++idx) {
                        long e = in_ids[idx];
                        if (!syn_active[e] || syn_is_basic[e] != 0) continue;
                        chemical_bcm_post(&chems[e], chems[e].r_pre,
                                          post_act[post], theta_arr[post]);
                    }
                    post_act[post] += 1.0;
                }
                for (int s2 = 0; s2 < n_spiked; ++s2) {
                    int pre = spike_list[s2];
                    for (long e = out_start[pre]; e < out_start[pre + 1]; ++e) {
                        if (!syn_active[e] || syn_is_basic[e] != 0) continue;
                        chems[e].r_pre = 1.0;
                        chemical_schedule(&chems[e], t);
                    }
                }
            } else {
                /* Pairwise en dos fases: causal y luego anticausal+schedule. */
                for (int s2 = 0; s2 < n_spiked; ++s2) {
                    int post = spike_list[s2];
                    for (long idx = in_start[post]; idx < in_start[post + 1]; ++idx) {
                        long e = in_ids[idx];
                        if (!syn_active[e] || syn_is_basic[e] != 0) continue;
                        int pre = syn_pre[e];
                        if (last_pre[pre] >= 0.0) {
                            chemical_stdp_scaled(&chems[e], last_pre[pre], t,
                                                 cfg->dopamine);
                        }
                    }
                }
                for (int s2 = 0; s2 < n_spiked; ++s2) {
                    int pre = spike_list[s2];
                    for (long e = out_start[pre]; e < out_start[pre + 1]; ++e) {
                        if (!syn_active[e] || syn_is_basic[e] != 0) continue;
                        int post = syn_post[e];
                        if (last_post[post] >= 0.0) {
                            chemical_stdp_scaled(&chems[e], t, last_post[post],
                                                 cfg->dopamine);
                        }
                        chemical_schedule(&chems[e], t);
                    }
                }
            }
            for (int s2 = 0; s2 < n_spiked; ++s2) {
                int i = spike_list[s2];
                last_pre[i] = t;
                last_post[i] = t;
            }
        } else if (n_spiked > 0 && cfg->synapse_kind == SOMA_SYNAPSE_BASIC) {
            for (int s2 = 0; s2 < n_spiked; ++s2) {
                int pre = spike_list[s2];
                for (long e = out_start[pre]; e < out_start[pre + 1]; ++e) {
                    if (!syn_active[e]) continue;
                    synapse_schedule(&basics[e], t);
                }
            }
        }

        if (cfg->prune_period_steps > 0 && chemical &&
            (k % cfg->prune_period_steps) == 0) {
            for (long e = 0; e < n_syn; ++e) {
                if (syn_active[e] && chems[e].w <= cfg->prune_w_threshold) {
                    syn_active[e] = 0;
                    chems[e].g = 0.0;
                    chems[e].g_rise = 0.0;
                    chems[e].pending_scheduled = 0;
                    chems[e].pending_count = 0;
                }
            }
        }

        if (cfg->record_idx >= 0) {
            fprintf(out, "%.6f,%.6f\n", t, neurons[cfg->record_idx].v);
            for (int s = 0; s < n_spiked; ++s) {
                spiked[spike_list[s]] = 0;
            }
        } else {
            for (int s = 0; s < n_spiked; ++s) {
                int i = spike_list[s];
                fprintf(out, "%.6f,%d\n", t, i);
                spiked[i] = 0;
            }
        }
    }

event_done:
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
    free(rate_est);
    free(thresh_off);
    free(post_act);
    free(theta_arr);
    free(syn_is_basic);
    free(syn_active);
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
    free(rate_est);
    free(thresh_off);
    free(post_act);
    free(theta_arr);
    free(syn_is_basic);
    free(syn_active);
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
