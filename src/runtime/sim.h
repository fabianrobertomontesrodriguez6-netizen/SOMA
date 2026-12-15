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
int sim_run_izh_ex(FILE *out, Izhikevich *n, double duration_ms, double dt_ms,
                   int spikes_only);

/* --------------------- Par de neuronas con sinapsis ---------------------- */

typedef enum {
    SOMA_SYNAPSE_BASIC = 0,
    SOMA_SYNAPSE_CHEMICAL = 1
} SynapseKind;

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
    double adapt_step_pa;   /* corriente de adaptacion que suma cada spike (0=off) */
    double adapt_tau_ms;    /* decaimiento de la adaptacion */
    unsigned long seed;    /* RNG determinista de la conectividad */
    int synapse_kind;      /* SynapseKind; chemical incluye STDP pairwise */
    LIFParams lif_params;  /* base por neurona (tau_m se escala con tau_spread) */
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
