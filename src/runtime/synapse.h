#ifndef SOMA_SYNAPSE_H
#define SOMA_SYNAPSE_H

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Sinapsis basica con retardo.
 *
 * Un spike presinaptico en t_pre programa la entrega de una conductancia
 * `conductance` (nS) en t_pre + delay (ms). synapse_deliver() devuelve la
 * conductancia pendiente cuando vence el retardo y limpia el evento.
 */
typedef struct {
    double delay, conductance, reversal;
    int target_id;
    double pending, delivery_time;
    int scheduled;
} Synapse;

void synapse_init(Synapse *s, double delay, double conductance,
                  double reversal, int target_id);
void synapse_schedule(Synapse *s, double t_pre);
/* Devuelve 1 y escribe la conductancia pendiente (nS) si ya vencio el retardo;
 * devuelve 0 si no hay evento o aun no es hora. */
int  synapse_deliver(Synapse *s, double t_now, double *out_conductance_ns);

/* Corriente sinaptica en pA: 1 nS * 1 mV = 1 pA.
 * Convencion: positiva = despolarizante (entra a la celula). */
static inline double synapse_current_pa(double conductance_ns,
                                        double reversal_mv,
                                        double v_post_mv)
{
    return conductance_ns * (reversal_mv - v_post_mv);
}

/*
 * Sinapsis quimica con cinetica de doble exponencial (AMPA).
 *
 * Campos STDP:
 *   w       : peso actual (nS), limites [w_min, w_max]
 *   A_plus, A_minus : factores de aprendizaje
 *   tau_plus, tau_minus : constantes temporales (ms)
 *   t_pre_spike, t_post_spike : ultimos tiempos de spike
 *
 * El STDP pairwise actualiza w emparejando cada spike con el ultimo
 * spike del otro lado; w escala la conductancia (w=0.5 -> factor 1).
 */
typedef struct {
    double delay, conductance;
    double tau_rise, tau_decay;
    double reversal;
    int target_id;
    double g, g_rise;
    int nmda; /* 1 = NMDA: bloqueo Mg2+ dependiente de V en la corriente */
    /* Cola de retardo: spikes pre programados pendientes de entrega. */
    double pending_delivery_time;
    int pending_count;
    int pending_scheduled;
    double t_pre_spike;
    /* Campos STDP (pairwise por defecto; triplet usa las trazas r_*) */
    double r_pre, r_post, r_post2; /* trazas triplet (adimensionales) */
    double w;          /* peso actual (nS) */
    double A_plus;     /* factor de fortalecimiento */
    double A_minus;    /* factor de debilitamiento */
    double tau_plus;   /* constante de tiempo de potenciacion (ms) */
    double tau_minus;  /* constante de tiempo de depresion (ms) */
    double w_min;      /* peso minimo (nS) */
    double w_max;      /* peso maximo (nS) */
    double t_post_spike; /* ultimo tiempo de spike postsinaptico */
} ChemicalSynapse;

void chemical_init(ChemicalSynapse *s, double delay, double conductance,
                   double tau_rise, double tau_decay, double reversal,
                   int target_id);
void chemical_activate(ChemicalSynapse *s);
/* Programa la activacion de un spike pre para t_pre + delay. */
void chemical_schedule(ChemicalSynapse *s, double t_pre);
/* Si ya vencio el retardo, activa una vez por spike pendiente y devuelve
 * cuantos se entregaron; si no, devuelve 0 sin tocar el estado. */
int chemical_deliver(ChemicalSynapse *s, double t_now);
void chemical_decay(ChemicalSynapse *s, double dt);
double chemical_conductance_ns(const ChemicalSynapse *s);
double chemical_current_pa(const ChemicalSynapse *s, double v_post_mv);
/* Normalizacion del pico (misma para todas las sinapsis con igual tau):
 * permite precalcularla una vez y reusarla en bucles por sinapsis. */
double chemical_normalization_peak(const ChemicalSynapse *s);
double chemical_current_pa_peak(const ChemicalSynapse *s, double v_post_mv,
                                double peak);
void chemical_stdp(ChemicalSynapse *s, double t_pre, double t_post);
/* STDP pairwise escalado por un factor modulador (p. ej. dopamina):
 * multiplica A_plus/A_minus en esta actualizacion. */
void chemical_stdp_scaled(ChemicalSynapse *s, double t_pre, double t_post,
                          double factor);
/* Cambio de peso del STDP pairwise para un par de spikes, sin aplicarlo:
 * lo acumula la traza de elegibilidad del aprendizaje por recompensa. */
double chemical_stdp_delta(const ChemicalSynapse *s, double t_pre,
                           double t_post);
/* Triplet STDP (simplificado, Pfister & Gerstner): las trazas se dejan
 * decaer con chemical_trace_decay y se actualizan con pre/post. */
void chemical_trace_decay(ChemicalSynapse *s, double dt);
void chemical_triplet_pre(ChemicalSynapse *s);
void chemical_triplet_post(ChemicalSynapse *s);
/* BCM: delta_w = eta * r_pre * actividad_post * (actividad_post - theta),
 * con eta fija interna (0.001); clamp a [w_min, w_max]. */
void chemical_bcm_post(ChemicalSynapse *s, double r_pre,
                       double activity_post, double theta);

#ifdef __cplusplus
}
#endif

/* Un decaimiento exponencial nunca llega a 0: tras unos segundos quieta,
 * una conductancia o una traza cae a numeros desnormales, que la CPU opera
 * unas 100 veces mas lento (era el 90 % del tiempo del dialogo de la VM).
 * Por debajo de SYN_FLUSH se da por terminado. Es tan pequeño que no mueve
 * ni un bit de un voltaje o de un peso, y una sinapsis que vuelve a 0 entra
 * en el atajo de las que estan quietas. */
#define SYN_FLUSH 1e-200
/* Las trazas de triplet/BCM ya se han apagado (ver la sinapsis quieta en
 * sim.c y vm_do_tick: mientras no, hay que seguir haciendolas decaer). */
#define chemical_traces_zero(s) \
    ((s)->r_pre == 0.0 && (s)->r_post == 0.0 && (s)->r_post2 == 0.0)
static inline double syn_flush(double x)
{
    return (x < SYN_FLUSH && x > -SYN_FLUSH) ? 0.0 : x;
}

#endif /* SOMA_SYNAPSE_H */
