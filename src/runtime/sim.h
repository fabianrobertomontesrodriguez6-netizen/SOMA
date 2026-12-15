#ifndef SOMA_SIM_H
#define SOMA_SIM_H

#include <stdio.h>
#include "neuron.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Ejecuta una simulacion de una neurona y escribe un CSV con columnas:
 *   time_ms,v_mv,spike
 * Devuelve el numero de spikes (>= 0), o -1 si los argumentos son invalidos.
 */
int sim_run_lif(FILE *out, LIF *n, double duration_ms, double dt_ms);
int sim_run_izh(FILE *out, Izhikevich *n, double duration_ms, double dt_ms);

/* Variantes con modo de salida:
 *   spikes_only != 0 -> una fila por spike (time_ms), sin traza de voltaje.
 *   spikes_only == 0 -> CSV completo, igual que las funciones sin _ex. */
int sim_run_lif_ex(FILE *out, LIF *n, double duration_ms, double dt_ms,
                   int spikes_only);

/* Solver de integracion (launch.solver): en par/red se aplica a las
 * neuronas LIF con la corriente sinaptica congelada por paso. */
enum {
    SOMA_SOLVER_EULER = 0,
    SOMA_SOLVER_MIDPOINT = 1,
    SOMA_SOLVER_RK4 = 2
};

/* Como sim_run_lif_ex pero con solver explicito (solo LIF; el resto de
 * modelos usa siempre su integrador interno). -1 si solver invalido. */
int sim_run_lif_ex2(FILE *out, LIF *n, double duration_ms, double dt_ms,
                    int spikes_only, int solver);
int sim_run_izh_ex(FILE *out, Izhikevich *n, double duration_ms, double dt_ms,
                   int spikes_only);

/* Modelos individuales AdEx / Hodgkin-Huxley / bicompartimental:
 * mismo CSV (time_ms,v_mv,spike; en Multi2 v_mv es el soma) y misma
 * variante _ex con spikes_only que LIF/Izhikevich. */
int sim_run_adex(FILE *out, AdEx *n, double duration_ms, double dt_ms);
int sim_run_adex_ex(FILE *out, AdEx *n, double duration_ms, double dt_ms,
                    int spikes_only);
int sim_run_hh(FILE *out, HodgkinHuxley *n, double duration_ms, double dt_ms);
int sim_run_hh_ex(FILE *out, HodgkinHuxley *n, double duration_ms, double dt_ms,
                  int spikes_only);
int sim_run_multi2(FILE *out, Multi2 *n, double duration_ms, double dt_ms);
int sim_run_multi2_ex(FILE *out, Multi2 *n, double duration_ms, double dt_ms,
                      int spikes_only);

/* --------------------- Par de neuronas con sinapsis ---------------------- */

typedef enum {
    SOMA_SYNAPSE_BASIC = 0,
    SOMA_SYNAPSE_CHEMICAL = 1,
    SOMA_SYNAPSE_NMDA = 2,       /* chemical + bloqueo Mg2+ (taus lentos) */
    SOMA_SYNAPSE_GABAA = 3,      /* preset inhibidor rapido (rev/tau de cfg) */
    SOMA_SYNAPSE_GABAB = 4,      /* preset inhibidor lento */
    SOMA_SYNAPSE_ELECTRICAL = 5  /* gap junction instantanea bidireccional */
} SynapseKind;

/* Modos de plasticidad (chemical/NMDA/GABA) */
#define SOMA_PLASTICITY_PAIRWISE 0
#define SOMA_PLASTICITY_TRIPLET 1
#define SOMA_PLASTICITY_BCM 2

/* Topologias de red */
#define SOMA_TOPOLOGY_RANDOM 0
#define SOMA_TOPOLOGY_SPATIAL 1
#define SOMA_TOPOLOGY_SMALLWORLD 2
#define SOMA_TOPOLOGY_SCALE_FREE 3
#define SOMA_TOPOLOGY_LAYERED 4

/* Parámetros propios de una neurona LIF (ms, mV, MOhm). */
typedef struct {
    double tau_m;
    double v_rest;
    double v_thresh;
    double v_reset;
    double r_m;
} LIFParams;

typedef struct {
    double duration_ms;
    double dt_ms;
    double pre_i_ext;
    double post_i_ext;
    LIFParams pre_params;
    LIFParams post_params;
    double delay_ms;
    double conductance_ns;
    double reversal_mv;
    double tau_rise_ms;
    double tau_decay_ms;
    int synapse_kind; /* SynapseKind */
    double dopamine;      /* factor modulador del STDP (defecto 1) */
    int plasticity_mode;  /* SOMA_PLASTICITY_* */
    int solver;           /* SOMA_SOLVER_* (defecto Euler) */
} PairConfig;

typedef struct {
    int pre_spikes;
    int post_spikes;
    double pre_first_spike;  /* ms, o -1 si no hubo */
    double post_first_spike; /* ms, o -1 si no hubo */
    double chem_weight;      /* peso STDP final (chemical); 0 en basic */
} PairResult;

void pair_config_default(PairConfig *cfg);

/*
 * Simula dos neuronas LIF (pre -> post) con una sinapsis retardada.
 * Escribe un CSV con columnas:
 *   time_ms,v_pre_mv,v_post_mv,g_syn_ns,pre_spike,post_spike
 * Devuelve 0 si todo fue bien, -1 si los argumentos son invalidos.
 */
int sim_run_pair(FILE *out, const PairConfig *cfg, PairResult *result);

/* Igual que sim_run_pair, pero con spikes_only != 0 escribe solo las filas
 * con al menos un spike: time_ms,pre_spike,post_spike */
int sim_run_pair_ex(FILE *out, const PairConfig *cfg, PairResult *result,
                    int spikes_only);

/* --------------------------- Red de neuronas ----------------------------- */

typedef struct {
    int n_neurons;
    double duration_ms;
    double dt_ms;
    double i_ext_pa;       /* corriente externa de las neuronas conducidas */
    double driven_fraction; /* fraccion [0,1] que recibe i_ext_pa (las primeras) */
    double delay_ms;
    double conductance_ns;
    double reversal_mv;
    double tau_rise_ms;    /* solo chemical */
    double tau_decay_ms;   /* solo chemical */
    double connect_prob;   /* probabilidad de sinapsis pre->post (sin auto) */
    double inhibitory_fraction; /* fraccion [0,1] de neuronas inhibidoras
                                   (repartidas uniformemente; sus sinapsis
                                   usan la reversal inhibidora) */
    double inhibitory_reversal_mv; /* Erev inhibidor (defecto -80) */
    double inhibitory_conductance_ns; /* conductancia inhibidora por sinapsis */
    double inhibitory_delay_ms;    /* retardo inhibidor (defecto 2) */
    double inhibitory_tau_rise_ms; /* subida inhibidora (defecto 0.3) */
    double inhibitory_tau_decay_ms; /* decaimiento inhibidor (defecto 3) */
    /* Heterogeneidad (dispersiones [0,0.95], RNG propio por semilla):
     * i_ext y tau_m por neurona, conductancia por sinapsis. */
    double i_ext_spread;
    double tau_spread;
    double conductance_spread;
    double noise_sigma_pa;  /* sigma del ruido gaussiano por neurona/paso (0=off) */
    double corr_noise_frac; /* fraccion [0,1] de varianza compartida por
                               paso entre neuronas (ruido correlado);
                               0 = independiente (defecto) */
    double adapt_step_pa;   /* corriente de adaptacion que suma cada spike (0=off) */
    double adapt_tau_ms;    /* decaimiento de la adaptacion */
    unsigned long seed;    /* RNG determinista de la conectividad */
    int synapse_kind;      /* SynapseKind; chemical incluye STDP pairwise */
    LIFParams lif_params;  /* base por neurona (tau_m se escala con tau_spread) */
    double dopamine;       /* factor modulador del STDP (defecto 1) */
    int plasticity_mode;   /* SOMA_PLASTICITY_* */
    int solver;            /* SOMA_SOLVER_* (defecto Euler) */
    int event_driven;      /* 1 = kernel de eventos (quimica LIF
                              pairwise, sin ruido/adaptacion/homeostasis/
                              poda/record; ver sim.c) */
    int topology;          /* SOMA_TOPOLOGY_* */
    double topo_param;     /* sigma (spatial) / beta (smallworld) /
                              m (scalefree) / capas (layered); <=0 = defecto */
    double homeo_target_hz; /* homeostasis intrinseca; 0 = apagada */
    double homeo_eta;      /* mV/(Hz*s), ganancia del ajuste de umbral */
    double homeo_tau_ms;   /* constante del estimador de tasa */
    long prune_period_steps; /* poda estructural periodica; 0 = apagada */
    double prune_w_threshold; /* poda sinapsis chemical con w por debajo */
    int record_idx;          /* monitor record: -1 = off; si >= 0, la
                                salida es la traza time_ms,v_mv de esa
                                neurona (sin filas de eventos) */
} NetworkConfig;

typedef struct {
    int n_neurons;
    long n_synapses;
    long total_spikes;
} NetworkResult;

void network_config_default(NetworkConfig *cfg);

/*
 * Simula una red recurrente de neuronas LIF totalmente conectada con
 * probabilidad connect_prob (semilla fija => red reproducible).
 * La salida es siempre por eventos, una fila por spike:
 *   time_ms,neuron
 * Devuelve 0 si todo fue bien, -1 si los argumentos son invalidos
 * o si falla la reserva de memoria.
 */
int sim_run_network(FILE *out, const NetworkConfig *cfg, NetworkResult *result);

#ifdef __cplusplus
}
#endif

#endif /* SOMA_SIM_H */
