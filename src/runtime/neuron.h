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
/* Variantes de solver para LIF con corriente total constante por paso
 * (punto medio RK2 y RK4 clasico; Euler es lif_integrate_i). */
void lif_integrate_midpoint_i(LIF *n, double dt, double i_total_pa);
void lif_integrate_rk4_i(LIF *n, double dt, double i_total_pa);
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

/* -------------------- AdEx (Brette & Gerstner 2005) ---------------------- */
/* C dV/dt = -gL(V-EL) + gL*DeltaT*exp((V-VT)/DeltaT) + I - w
 * dw/dt   = (a(V-EL) - w) / tau_w ; spike al cruzar v_thresh (corte),
 * reset a v_reset y w += b.  a en nS, b y w en pA. */
typedef struct {
    double tau_m, v_rest, v_thresh, v_reset, r_m;
    double delta_t, tau_w, a, b;
    double v, w, i_ext, t_last_spike;
} AdEx;

void adex_init(AdEx *n, double tau_m, double v_rest, double v_thresh,
               double v_reset, double r_m, double delta_t, double tau_w,
               double a, double b);
void adex_integrate(AdEx *n, double dt);
void adex_integrate_i(AdEx *n, double dt, double i_total_pa);
int  adex_check_spike(AdEx *n, double t_now);

/* --------------------- Hodgkin-Huxley (1952) ----------------------------- */
/* Unidades propias del modelo: V en mV (absoluto, reposo ~-65),
 * I en uA/cm2, conductancias en mS/cm2, Cm=1 uF/cm2. Constantes clasicas
 * del axon gigante (E_Na=50, E_K=-77, E_L=-54.387). Integracion con
 * subpasos internos de <=0.025 ms. Spike: cruce ascendente de 0 mV en
 * cualquiera de esos subpasos (crossed); prev_v es el voltaje al empezar
 * el paso. */
typedef struct {
    double v, m, h, n;
    double g_na, g_k, g_l;
    double prev_v;
    double i_ext, t_last_spike;
    int crossed;
} HodgkinHuxley;

void hh_init(HodgkinHuxley *n);
void hh_integrate(HodgkinHuxley *n, double dt);
void hh_integrate_i(HodgkinHuxley *n, double dt, double i_total);
int  hh_check_spike(HodgkinHuxley *n, double t_now);

/* ----------------- Bicompartimental (soma + dendrita) -------------------- */
/* Soma LIF acoplada a una dendrita LIF por conductancia g_c (nS):
 * la corriente sinaptica entra por la dendrita (i_dend) y la corriente
 * externa i_soma va al soma. Unidades como LIF. */
typedef struct {
    double tau_m, v_rest_s, v_thresh, v_reset, r_m;
    double tau_d, v_rest_d, r_d;
    double g_c;
    double v_s, v_d, i_soma, i_dend, t_last_spike;
} Multi2;

void multi2_init(Multi2 *n, double tau_m, double v_rest_s, double v_thresh,
                 double v_reset, double r_m, double tau_d, double v_rest_d,
                 double r_d, double g_c);
void multi2_integrate(Multi2 *n, double dt);
void multi2_integrate_i(Multi2 *n, double dt, double i_soma_pa,
                        double i_dend_pa);
int  multi2_check_spike(Multi2 *n, double t_now);

#ifdef __cplusplus
}
#endif

#endif /* SOMA_NEURON_H */
