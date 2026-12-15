#include "neuron.h"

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
