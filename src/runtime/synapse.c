#include "synapse.h"

#include <math.h>

/* --------------------------- Sinapsis basica ----------------------------- */

void synapse_init(Synapse *s, double delay, double conductance,
                  double reversal, int target_id)
{
    if (s == 0) {
        return;
    }
    s->delay = delay;
    s->conductance = conductance;
    s->reversal = reversal;
    s->target_id = target_id;
    s->pending = 0.0;
    s->delivery_time = 0.0;
    s->scheduled = 0;
}

void synapse_schedule(Synapse *s, double t_pre)
{
    if (s == 0) {
        return;
    }
    double when = t_pre + s->delay;
    if (!s->scheduled) {
        s->delivery_time = when;
        s->scheduled = 1;
    } else if (when < s->delivery_time) {
        s->delivery_time = when;
    }
    s->pending += s->conductance;
}

int synapse_deliver(Synapse *s, double t_now, double *out_conductance_ns)
{
    if (s == 0 || !s->scheduled) {
        return 0;
    }
    if (t_now + 1e-9 < s->delivery_time) {
        return 0;
    }
    if (out_conductance_ns != 0) {
        *out_conductance_ns = s->pending;
    }
    s->pending = 0.0;
    s->scheduled = 0;
    return 1;
}

/* -------------------------- Sinapsis quimica ----------------------------- */

void chemical_init(ChemicalSynapse *s, double delay, double conductance,
                   double tau_rise, double tau_decay, double reversal,
                   int target_id)
{
    if (s == 0) {
        return;
    }
    s->delay = delay;
    s->conductance = conductance;
    s->tau_rise = tau_rise;
    s->tau_decay = tau_decay;
    s->reversal = reversal;
    s->target_id = target_id;
    s->g = 0.0;
    s->g_rise = 0.0;
    s->nmda = 0;
    s->r_pre = 0.0;
    s->r_post = 0.0;
    s->r_post2 = 0.0;
    s->pending_delivery_time = 0.0;
    s->pending_count = 0;
    s->pending_scheduled = 0;
    s->t_pre_spike = -1.0;
    /* STDP defaults: valores típicos para AMPA */
    s->w = 0.5;            /* peso inicial (nS) */
    s->A_plus = 0.01;      /* factor de potenciación */
    s->A_minus = 0.012;    /* factor de depresión */
    s->tau_plus = 20.0;    /* constante de tiempo de potenciacion (ms) */
    s->tau_minus = 30.0;   /* constante de tiempo de depresion (ms) */
    s->w_min = 0.001;      /* peso minimo (nS) */
    s->w_max = 1.0;        /* peso maximo (nS) */
    s->t_post_spike = -1.0; /* ultimo tiempo de spike postsinaptico */
}

void chemical_activate(ChemicalSynapse *s)
{
    if (s == 0) {
        return;
    }
    /* Doble exponencial: g y g_rise arrancan iguales y decaen con
     * tau_decay y tau_rise respectivamente, asi que (g - g_rise) vale 0
     * en el instante de activacion, sube hasta el pico y luego decae.
     * chemical_conductance_ns() normaliza ese pico a `conductance`. */
    s->g += 1.0;
    s->g_rise += 1.0;
}

void chemical_schedule(ChemicalSynapse *s, double t_pre)
{
    if (s == 0) {
        return;
    }
    double when = t_pre + s->delay;
    if (!s->pending_scheduled) {
        s->pending_delivery_time = when;
        s->pending_scheduled = 1;
        s->pending_count = 0;
    } else if (when < s->pending_delivery_time) {
        s->pending_delivery_time = when;
    }
    s->pending_count++;
}

int chemical_deliver(ChemicalSynapse *s, double t_now)
{
    if (s == 0 || !s->pending_scheduled) {
        return 0;
    }
    if (t_now + 1e-9 < s->pending_delivery_time) {
        return 0;
    }
    int n = s->pending_count;
    s->pending_count = 0;
    s->pending_scheduled = 0;
    for (int i = 0; i < n; ++i) {
        chemical_activate(s);
    }
    return n;
}

void chemical_decay(ChemicalSynapse *s, double dt)
{
    if (s == 0 || dt <= 0.0 || s->tau_rise <= 0.0 || s->tau_decay <= 0.0) {
        return;
    }
    s->g = syn_flush(s->g * exp(-dt / s->tau_decay));
    s->g_rise = syn_flush(s->g_rise * exp(-dt / s->tau_rise));
}

static double chemical_peak_raw(double tau_rise, double tau_decay)
{
    if (tau_rise <= 0.0 || tau_decay <= tau_rise) {
        return 0.0;
    }
    double t_peak = (tau_rise * tau_decay / (tau_decay - tau_rise))
                    * log(tau_decay / tau_rise);
    double raw = exp(-t_peak / tau_decay) - exp(-t_peak / tau_rise);
    return raw > 0.0 ? raw : 0.0;
}

double chemical_normalization_peak(const ChemicalSynapse *s)
{
    if (s == 0) {
        return 0.0;
    }
    return chemical_peak_raw(s->tau_rise, s->tau_decay);
}

double chemical_conductance_ns(const ChemicalSynapse *s)
{
    if (s == 0) {
        return 0.0;
    }
    double peak = chemical_peak_raw(s->tau_rise, s->tau_decay);
    if (peak <= 0.0) {
        return 0.0;
    }
    /* El peso STDP escala la conductancia: con w = 0.5 (inicial) el factor
     * es 1 y se conserva el comportamiento sin aprendizaje. */
    const double w_ref = 0.5;
    double value = s->conductance * (s->w / w_ref) * (s->g - s->g_rise) / peak;
    return value > 0.0 ? value : 0.0;
}

double chemical_current_pa_peak(const ChemicalSynapse *s, double v_post_mv,
                                double peak)
{
    if (s == 0 || peak <= 0.0) {
        return 0.0;
    }
    const double w_ref = 0.5;
    double g = s->conductance * (s->w / w_ref) * (s->g - s->g_rise) / peak;
    if (g <= 0.0) {
        return 0.0;
    }
    if (s->nmda) {
        /* Bloqueo Mg2+ (Jahr & Stevens): B(V) con [Mg]=1 mM. */
        double block = 1.0 / (1.0 + exp(-0.062 * v_post_mv) / 3.57);
        g *= block;
    }
    return g * (s->reversal - v_post_mv);
}

double chemical_current_pa(const ChemicalSynapse *s, double v_post_mv)
{
    if (s == 0) {
        return 0.0;
    }
    return chemical_current_pa_peak(s, v_post_mv,
                                    chemical_peak_raw(s->tau_rise,
                                                      s->tau_decay));
}

/* ----------------------- STDP pairwise classic ----------------------- */

void chemical_stdp(ChemicalSynapse *s, double t_pre, double t_post)
{
    chemical_stdp_scaled(s, t_pre, t_post, 1.0);
}

void chemical_stdp_scaled(ChemicalSynapse *s, double t_pre, double t_post,
                          double factor)
{
    if (s == 0) {
        return;
    }
    /* Usar los tiempos pasados por parámetro; si son -1, no hacer nada. */
    if (t_pre < 0.0 || t_post < 0.0) {
        return;
    }

    double dt = t_post - t_pre; /* tiempo post menos tiempo pre */

    /* STDP pairwise clásico (Bi & Poo): causal (pre antes que post,
     * dt > 0) potencia; anticausal (post antes que pre, dt < 0) deprime.
     * En el caso anticausal dt es negativo y exp(dt/tau_minus) < 1. */
    if (dt > 0.0) {
        s->w += factor * s->A_plus * exp(-dt / s->tau_plus);
    } else if (dt < 0.0) {
        s->w -= factor * s->A_minus * exp(dt / s->tau_minus);
    }

    /* Aplica límites duros de peso. */
    if (s->w < s->w_min) {
        s->w = s->w_min;
    }
    if (s->w > s->w_max) {
        s->w = s->w_max;
    }
}

double chemical_stdp_delta(const ChemicalSynapse *s, double t_pre,
                           double t_post)
{
    if (s == 0 || t_pre < 0.0 || t_post < 0.0) return 0.0;
    double dt = t_post - t_pre;
    if (dt > 0.0) return s->A_plus * exp(-dt / s->tau_plus);
    if (dt < 0.0) return -s->A_minus * exp(dt / s->tau_minus);
    return 0.0;
}

/* ----------------------- Triplet STDP (simplificado) ------------------- */

void chemical_trace_decay(ChemicalSynapse *s, double dt)
{
    if (s == 0 || dt <= 0.0) return;
    s->r_pre = syn_flush(s->r_pre * exp(-dt / s->tau_plus));
    s->r_post = syn_flush(s->r_post * exp(-dt / s->tau_minus));
    s->r_post2 = syn_flush(s->r_post2 * exp(-dt / 100.0)); /* tau_slow del triplet */
}

static void chemical_clamp_w(ChemicalSynapse *s)
{
    if (s->w < s->w_min) s->w = s->w_min;
    if (s->w > s->w_max) s->w = s->w_max;
}

void chemical_triplet_pre(ChemicalSynapse *s)
{
    if (s == 0) return;
    s->w -= s->A_minus * s->r_post;
    chemical_clamp_w(s);
    s->r_pre = 1.0;
}

void chemical_triplet_post(ChemicalSynapse *s)
{
    if (s == 0) return;
    /* El termino lento r_post2 hace que las rafagas post potencien mas
     * que spikes aislados a igual emparejamiento pre (propiedad clave
     * del triplet frente al pairwise). */
    s->w += s->A_plus * s->r_pre * (1.0 + s->r_post2);
    chemical_clamp_w(s);
    s->r_post = 1.0;
    s->r_post2 = 1.0;
}

void chemical_bcm_post(ChemicalSynapse *s, double r_pre,
                       double activity_post, double theta)
{
    if (s == 0) return;
    s->w += 0.001 * r_pre * activity_post * (activity_post - theta);
    chemical_clamp_w(s);
}

/* ----------------------- Sinapsis basica STDP ------------------------ */
/* Placeholder: sin peso ni STDP en la sinapsis basica simple. */
