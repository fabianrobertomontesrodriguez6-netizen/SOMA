#include "neuron.h"

#include <math.h>

/* ------------------------------- LIF ------------------------------------ */

void lif_init(LIF *n, double tau_m, double v_rest, double v_thresh,
              double v_reset, double r_m)
{
    if (n == 0) {
        return;
    }
    n->tau_m = tau_m;
    n->v_rest = v_rest;
    n->v_thresh = v_thresh;
    n->v_reset = v_reset;
    n->r_m = r_m;
    n->v = v_rest;
    n->i_ext = 0.0;
    n->t_last_spike = -1.0;
}

void lif_integrate_i(LIF *n, double dt, double i_total_pa)
{
    if (n == 0 || n->tau_m <= 0.0) {
        return;
    }
    /* R_m * I en mV: (MOhm * pA) * 1e-3 = mV. */
    double drive_mv = n->r_m * i_total_pa * 1e-3;
    n->v += (dt / n->tau_m) * (drive_mv - (n->v - n->v_rest));
}

static double lif_deriv(const LIF *n, double v, double i_total_pa)
{
    double drive_mv = n->r_m * i_total_pa * 1e-3;
    return (drive_mv - (v - n->v_rest)) / n->tau_m;
}

void lif_integrate_midpoint_i(LIF *n, double dt, double i_total_pa)
{
    if (n == 0 || n->tau_m <= 0.0) return;
    double k1 = lif_deriv(n, n->v, i_total_pa);
    double v_mid = n->v + 0.5 * dt * k1;
    n->v += dt * lif_deriv(n, v_mid, i_total_pa);
}

void lif_integrate_rk4_i(LIF *n, double dt, double i_total_pa)
{
    if (n == 0 || n->tau_m <= 0.0) return;
    double v = n->v;
    double k1 = lif_deriv(n, v, i_total_pa);
    double k2 = lif_deriv(n, v + 0.5 * dt * k1, i_total_pa);
    double k3 = lif_deriv(n, v + 0.5 * dt * k2, i_total_pa);
    double k4 = lif_deriv(n, v + dt * k3, i_total_pa);
    n->v = v + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
}

void lif_integrate(LIF *n, double dt)
{
    if (n == 0) {
        return;
    }
    lif_integrate_i(n, dt, n->i_ext);
}

int lif_check_spike(LIF *n, double t_now)
{
    if (n == 0) {
        return 0;
    }
    if (n->v >= n->v_thresh) {
        n->v = n->v_reset;
        n->t_last_spike = t_now;
        return 1;
    }
    return 0;
}

/* --------------------------- Izhikevich --------------------------------- */

void izh_init(Izhikevich *n, double a, double b, double c, double d)
{
    if (n == 0) {
        return;
    }
    n->a = a;
    n->b = b;
    n->c = c;
    n->d = d;
    n->v = -70.0;
    n->u = b * n->v;
    n->i_ext = 0.0;
    n->t_last_spike = -1.0;
}

void izh_integrate(Izhikevich *n, double dt)
{
    if (n == 0) {
        return;
    }
    /* Runge-Kutta de orden 2 (punto medio). */
    double v = n->v;
    double u = n->u;
    double i = n->i_ext;

    double dv1 = 0.04 * v * v + 5.0 * v + 140.0 - u + i;
    double du1 = n->a * (n->b * v - u);

    double v_mid = v + 0.5 * dt * dv1;
    double u_mid = u + 0.5 * dt * du1;

    double dv2 = 0.04 * v_mid * v_mid + 5.0 * v_mid + 140.0 - u_mid + i;
    double du2 = n->a * (n->b * v_mid - u_mid);

    n->v = v + dt * dv2;
    n->u = u + dt * du2;
}

int izh_check_spike(Izhikevich *n, double t_now)
{
    if (n == 0) {
        return 0;
    }
    if (n->v >= 30.0) {
        n->v = n->c;
        n->u += n->d;
        n->t_last_spike = t_now;
        return 1;
    }
    return 0;
}

/* --------------------------- AdEx ---------------------------------------- */

void adex_init(AdEx *n, double tau_m, double v_rest, double v_thresh,
               double v_reset, double r_m, double delta_t, double tau_w,
               double a, double b)
{
    if (n == 0) return;
    n->tau_m = tau_m;
    n->v_rest = v_rest;
    n->v_thresh = v_thresh;
    n->v_reset = v_reset;
    n->r_m = r_m;
    n->delta_t = delta_t;
    n->tau_w = tau_w;
    n->a = a;
    n->b = b;
    n->v = v_rest;
    n->w = 0.0;
    n->i_ext = 0.0;
    n->t_last_spike = -1.0;
}

void adex_integrate_i(AdEx *n, double dt, double i_total_pa)
{
    if (n == 0 || n->tau_m <= 0.0 || n->delta_t <= 0.0) return;
    double arg = (n->v - n->v_thresh) / n->delta_t;
    if (arg > 50.0) arg = 50.0;
    double exp_term = n->delta_t * exp(arg);
    double drive_mv = n->r_m * (i_total_pa - n->w) * 1e-3;
    n->v += (dt / n->tau_m) * (-(n->v - n->v_rest) + exp_term + drive_mv);
    if (n->tau_w > 0.0) {
        n->w += (dt / n->tau_w) * (n->a * (n->v - n->v_rest) - n->w);
    }
}

void adex_integrate(AdEx *n, double dt)
{
    if (n == 0) return;
    adex_integrate_i(n, dt, n->i_ext);
}

int adex_check_spike(AdEx *n, double t_now)
{
    if (n == 0) return 0;
    if (n->v >= n->v_thresh) {
        n->v = n->v_reset;
        n->w += n->b;
        n->t_last_spike = t_now;
        return 1;
    }
    return 0;
}

/* --------------------------- Hodgkin-Huxley ------------------------------ */

static double hh_vtrap(double x, double t)
{
    if (fabs(x) < 1e-6) return t;
    return x / (exp(x / t) - 1.0);
}

static void hh_rates(double v, double *am, double *bm,
                     double *ah, double *bh, double *an, double *bn)
{
    *am = 0.1 * hh_vtrap(-(v + 40.0), 10.0);
    *bm = 4.0 * exp(-(v + 65.0) / 18.0);
    *ah = 0.07 * exp(-(v + 65.0) / 20.0);
    *bh = 1.0 / (1.0 + exp(-(v + 35.0) / 10.0));
    *an = 0.01 * hh_vtrap(-(v + 55.0), 10.0);
    *bn = 0.125 * exp(-(v + 65.0) / 80.0);
}

void hh_init(HodgkinHuxley *n)
{
    if (n == 0) return;
    n->g_na = 120.0;
    n->g_k = 36.0;
    n->g_l = 0.3;
    n->v = -65.0;
    n->prev_v = n->v;
    n->crossed = 0;
    double am, bm, ah, bh, an, bn;
    hh_rates(n->v, &am, &bm, &ah, &bh, &an, &bn);
    n->m = am / (am + bm);
    n->h = ah / (ah + bh);
    n->n = an / (an + bn);
    n->i_ext = 0.0;
    n->t_last_spike = -1.0;
}

void hh_integrate_i(HodgkinHuxley *n, double dt, double i_total)
{
    if (n == 0 || dt <= 0.0) return;
    long sub = (long)ceil(dt / 0.025);
    if (sub < 1) sub = 1;
    double h = dt / (double)sub;
    const double e_na = 50.0;
    const double e_k = -77.0;
    const double e_l = -54.387;
    /* El cruce de 0 mV puede caer en cualquier subpaso, no solo en el
     * ultimo: antes solo se miraba ese y con dt 0.1 se perdian casi 3 de
     * cada 4 spikes. */
    n->prev_v = n->v;
    n->crossed = 0;
    for (long s = 0; s < sub; ++s) {
        double am, bm, ah, bh, an, bn;
        hh_rates(n->v, &am, &bm, &ah, &bh, &an, &bn);
        n->m += h * (am * (1.0 - n->m) - bm * n->m);
        n->h += h * (ah * (1.0 - n->h) - bh * n->h);
        n->n += h * (an * (1.0 - n->n) - bn * n->n);
        double m3 = n->m * n->m * n->m;
        double n4 = n->n * n->n * n->n * n->n;
        double i_ion = n->g_na * m3 * n->h * (n->v - e_na)
                     + n->g_k * n4 * (n->v - e_k)
                     + n->g_l * (n->v - e_l);
        double before = n->v;
        n->v += h * (i_total - i_ion); /* Cm = 1 uF/cm2 */
        if (before < 0.0 && n->v >= 0.0) n->crossed = 1;
    }
}

void hh_integrate(HodgkinHuxley *n, double dt)
{
    if (n == 0) return;
    hh_integrate_i(n, dt, n->i_ext);
}

int hh_check_spike(HodgkinHuxley *n, double t_now)
{
    if (n == 0) return 0;
    if (n->crossed) {
        n->crossed = 0;
        n->t_last_spike = t_now;
        return 1;
    }
    return 0;
}

/* ---------------------- Bicompartimental (Multi2) ------------------------ */

void multi2_init(Multi2 *n, double tau_m, double v_rest_s, double v_thresh,
                 double v_reset, double r_m, double tau_d, double v_rest_d,
                 double r_d, double g_c)
{
    if (n == 0) return;
    n->tau_m = tau_m;
    n->v_rest_s = v_rest_s;
    n->v_thresh = v_thresh;
    n->v_reset = v_reset;
    n->r_m = r_m;
    n->tau_d = tau_d;
    n->v_rest_d = v_rest_d;
    n->r_d = r_d;
    n->g_c = g_c;
    n->v_s = v_rest_s;
    n->v_d = v_rest_d;
    n->i_soma = 0.0;
    n->i_dend = 0.0;
    n->t_last_spike = -1.0;
}

void multi2_integrate_i(Multi2 *n, double dt, double i_soma_pa,
                        double i_dend_pa)
{
    if (n == 0 || n->tau_m <= 0.0 || n->tau_d <= 0.0) return;
    double i_coup = n->g_c * (n->v_d - n->v_s); /* pA: dend -> soma (+) */
    double drive_s = n->r_m * (i_soma_pa + i_coup) * 1e-3;
    double drive_d = n->r_d * (i_dend_pa - i_coup) * 1e-3;
    n->v_s += (dt / n->tau_m) * (drive_s - (n->v_s - n->v_rest_s));
    n->v_d += (dt / n->tau_d) * (drive_d - (n->v_d - n->v_rest_d));
}

void multi2_integrate(Multi2 *n, double dt)
{
    if (n == 0) return;
    multi2_integrate_i(n, dt, n->i_soma, n->i_dend);
}

int multi2_check_spike(Multi2 *n, double t_now)
{
    if (n == 0) return 0;
    if (n->v_s >= n->v_thresh) {
        n->v_s = n->v_reset;
        n->t_last_spike = t_now;
        return 1;
    }
    return 0;
}
