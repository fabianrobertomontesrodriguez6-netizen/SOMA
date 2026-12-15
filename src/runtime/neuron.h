#ifndef SOMA_NEURON_H
#define SOMA_NEURON_H

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Unidades del runtime:
 *   tiempo      -> ms
 *   voltaje     -> mV
 *   corriente   -> pA
 *   resistencia -> MOhm
 *
 * Conversion: 1 MOhm * 1 pA = 1 uV = 1e-3 mV.
 */

typedef struct {
    double tau_m, v_rest, v_thresh, v_reset, r_m;
    double v, i_ext, t_last_spike;
} LIF;

void lif_init(LIF *n, double tau_m, double v_rest, double v_thresh,
              double v_reset, double r_m);
void lif_integrate(LIF *n, double dt);
/* Igual que lif_integrate, pero con una corriente total (pA) dada:
 * permite sumar corrientes sinapticas sin mutar n->i_ext. */
void lif_integrate_i(LIF *n, double dt, double i_total_pa);
int  lif_check_spike(LIF *n, double t_now);

typedef struct {
    double a, b, c, d;
    double v, u, i_ext;
    double t_last_spike;
} Izhikevich;

void izh_init(Izhikevich *n, double a, double b, double c, double d);
void izh_integrate(Izhikevich *n, double dt);
int  izh_check_spike(Izhikevich *n, double t_now);

#ifdef __cplusplus
}
#endif

#endif /* SOMA_NEURON_H */
