#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "neuron.h"
#include "sim.h"
#include "vm.h"
#include "voz.h"

static void usage(FILE *out)
{
    fprintf(out,
        "Soma — runtime neuronal\n"
        "\n"
        "Uso:\n"
        "  soma_sim --version                            version de Soma\n"
        "  soma_sim alive\n"
        "  soma_sim lif [opciones]\n"
        "  soma_sim izh [opciones]\n"
        "  soma_sim two [opciones]\n"
        "  soma_sim network [opciones]\n"
        "  soma_sim adex [opciones]\n"
        "  soma_sim hh [opciones] (i-ext en uA/cm2)\n"
        "  soma_sim multi [opciones]\n"
        "  soma_sim vm PROGRAMA.txt [DB]   VM de pila + memoria SQLite\n"
        "  soma_sim script-save DB NOMBRE PROGRAMA.txt [AUTOR]  guardar script en BD (autor: $SOMA_AUTHOR si se omite)\n"
        "  soma_sim script-info DB NOMBRE               version/hash/padre/autor del script\n"
        "  soma_sim script-run DB NOMBRE [TIMEOUT_S]    ejecutar script recuperado en sandbox (proceso hijo, BD solo lectura)\n"
        "  soma_sim escuchar [WAV]                      escribir lo que se dice al microfono (o en el WAV)\n"
        "  soma_sim decir TEXTO [WAV]                   decir TEXTO por el altavoz (o escribirlo en el WAV)\n"
        "  soma_sim grabar WAV                          grabar del microfono como escuchar(), sin transcribir\n"
        "\n"
        "Opciones comunes:\n"
        "  --duration MS   duracion de la simulacion en ms\n"
        "  --dt MS         paso temporal en ms\n"
        "  --i-ext VALOR   corriente inyectada (pA en LIF; unidades del modelo en Izhikevich)\n"
        "  --out FILE      CSV de salida; '-' para stdout (por defecto run.csv)\n"
        "  --spikes        solo tiempos de spike (una fila por spike; sin traza de voltaje)\n"
        "                  (en network la salida es siempre por eventos: time_ms,neuron)\n"
        "\n"
        "Opciones LIF (valores por defecto):\n"
        "  --tau-m MS      constante de membrana (20)\n"
        "  --v-rest MV     potencial de reposo (-70)\n"
        "  --v-thresh MV   umbral (-55)\n"
        "  --v-reset MV    potencial de reset (-75)\n"
        "  --r-m MOHM      resistencia de membrana (100)\n"
        "\n"
        "Opciones Izhikevich (valores por defecto):\n"
        "  --a N           (0.02)\n"
        "  --b N           (0.2)\n"
        "  --c MV          (-65)\n"
        "  --d N           (8)\n"
        "  --v0 MV         potencial inicial (-70)\n"
        "\n"
        "Opciones two (par LIF pre -> post):\n"
        "  --kind TIPO     chemical (AMPA, defecto), basic, nmda, gabaa, gabab o electrical\n"
        "  --duration MS   duracion (100)\n"
        "  --dt MS         paso temporal (0.1)\n"
        "  --pre-i-ext PA  corriente presinaptica (250)\n"
        "  --post-i-ext PA corriente postsinaptica (0)\n"
        "  --pre-tau-m/--pre-v-rest/--pre-v-thresh/--pre-v-reset/--pre-r-m\n"
        "  --post-tau-m/--post-v-rest/--post-v-thresh/--post-v-reset/--post-r-m\n"
        "                  parametros LIF de cada neurona (defecto 20/-70/-55/-75/100)\n"
        "  --delay MS      retardo sinaptico (5)\n"
        "  --conductance NS conductancia (50 chemical; 1000 basic si no se indica)\n"
        "  --reversal MV   potencial de inversion (0)\n"
        "  --tau-rise MS   subida AMPA (0.5)\n"
        "  --tau-decay MS  decaimiento AMPA (5)\n"
        "  --out FILE      CSV de salida (run.csv)\n"
        "\n"
        "Opciones network (red recurrente LIF, eventos time_ms,neuron):\n"
        "  --n N            neuronas (1000)\n"
        "  --p PROB         probabilidad de conexion pre->post (0.01)\n"
        "  --seed SEMILLA   semilla de la conectividad (1; reproducible)\n"
        "  --kind TIPO      chemical con STDP (defecto), basic, nmda, gabaa, gabab o electrical\n"
        "  --duration MS    duracion (1000)\n"
        "  --dt MS          paso temporal (0.1)\n"
        "  --i-ext PA       corriente externa a las neuronas conducidas (250)\n"
        "  --driven-frac F  fraccion conducida, 0..1 (1.0: todas)\n"
        "  --inhibitory-frac F fraccion inhibidora, 0..1 (0.2)\n"
        "  --inhibitory-reversal MV reversal inhibidor (-80)\n"
        "  --inhibitory-conductance NS conductancia inhibidora (50)\n"
        "  --inhibitory-delay MS retardo inhibidor (2)\n"
        "  --inhibitory-tau-rise MS subida inhibidora (0.3)\n"
        "  --inhibitory-tau-decay MS decaimiento inhibidor (3)\n"
        "  --i-ext-spread F dispersion de corriente por neurona (0.5)\n"
        "  --tau-spread F dispersion de tau_m por neurona (0.3)\n"
        "  --conductance-spread F dispersion de conductancia por sinapsis (0.5)\n"
        "  --topology random|spatial|smallworld|scalefree|layered (random)\n"
        "  --topo-param X sigma/beta/m/capas segun topologia (defecto de cada una)\n"
        "  --dopamine F factor modulador STDP (1)\n"
        "  --plasticity pairwise|triplet|bcm (pairwise)\n"
        "  --homeo-target HZ homeostasis de umbral a tasa objetivo (0=off)\n"
        "  --prune-period N poda estructural cada N pasos (0=off)\n"
        "  --record IDX   traza time_ms,v_mv de la neurona IDX (defecto: eventos)\n"
        "  --event        kernel dirigido por eventos (quimica LIF pairwise)\n"
        "  --tau-m/--v-rest/--v-thresh/--v-reset/--r-m params LIF base (20/-70/-55/-75/100)\n"
        "  --noise-sigma PA sigma de ruido gaussiano por paso (0)\n"
        "  --corr-noise-frac F fraccion de varianza de ruido compartida (0)\n"
        "  --adapt-step PA adaptacion por spike en pA (0)\n"
        "  --adapt-tau MS constante de la adaptacion (100)\n"
        "  --delay MS       retardo sinaptico (5)\n"
        "  --conductance NS conductancia (50)\n"
        "  --reversal MV    potencial de inversion (0)\n"
        "  --tau-rise MS    subida AMPA (0.5)\n"
        "  --tau-decay MS   decaimiento AMPA (5)\n"
        "  --out FILE       CSV de eventos (run_network.csv)\n");
}

static int next_double(int argc, char **argv, int *i, const char *flag, double *dst)
{
    if (*i + 1 >= argc) {
        fprintf(stderr, "error: falta valor para %s\n", flag);
        return -1;
    }
    const char *text = argv[++(*i)];
    char *end = 0;
    errno = 0;
    double value = strtod(text, &end);
    if (errno != 0 || end == text || *end != '\0') {
        fprintf(stderr, "error: valor invalido para %s: '%s'\n", flag, text);
        return -1;
    }
    *dst = value;
    return 0;
}

static int next_string(int argc, char **argv, int *i, const char *flag, const char **dst)
{
    if (*i + 1 >= argc) {
        fprintf(stderr, "error: falta valor para %s\n", flag);
        return -1;
    }
    *dst = argv[++(*i)];
    return 0;
}

static int next_long(int argc, char **argv, int *i, const char *flag, long *dst)
{
    if (*i + 1 >= argc) {
        fprintf(stderr, "error: falta valor para %s\n", flag);
        return -1;
    }
    const char *text = argv[++(*i)];
    char *end = 0;
    errno = 0;
    long value = strtol(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0') {
        fprintf(stderr, "error: valor invalido para %s: '%s'\n", flag, text);
        return -1;
    }
    *dst = value;
    return 0;
}

static FILE *open_output(const char *path, int *to_stdout)
{
    *to_stdout = strcmp(path, "-") == 0;
    if (*to_stdout) {
        return stdout;
    }
    FILE *f = fopen(path, "w");
    if (f == 0) {
        fprintf(stderr, "error: no se pudo abrir '%s' para escritura\n", path);
    }
    return f;
}

static int finish_output(FILE *out, int to_stdout, int spikes, const char *label,
                         double duration, double dt, const char *out_path)
{
    int close_err = to_stdout ? 0 : fclose(out);
    if (spikes < 0 || close_err != 0) {
        fprintf(stderr, "error: fallo al ejecutar la simulacion %s\n", label);
        return 1;
    }
    fprintf(to_stdout ? stderr : stdout,
            "%s: %d spikes en %.3f ms (dt=%.4f ms) -> %s\n",
            label, spikes, duration, dt, out_path);
    return 0;
}

static int cmd_lif(int argc, char **argv)
{
    double tau_m = 20.0;
    double v_rest = -70.0;
    double v_thresh = -55.0;
    double v_reset = -75.0;
    double r_m = 100.0;
    double i_ext = 250.0;
    double duration = 100.0;
    double dt = 0.1;
    const char *out_path = "run.csv";
    int spikes_only = 0;

    for (int i = 2; i < argc; ++i) {
        const char *arg = argv[i];
        if (strcmp(arg, "--duration") == 0) {
            if (next_double(argc, argv, &i, arg, &duration) != 0) return 2;
        } else if (strcmp(arg, "--dt") == 0) {
            if (next_double(argc, argv, &i, arg, &dt) != 0) return 2;
        } else if (strcmp(arg, "--i-ext") == 0) {
            if (next_double(argc, argv, &i, arg, &i_ext) != 0) return 2;
        } else if (strcmp(arg, "--spikes") == 0) {
            spikes_only = 1;
        } else if (strcmp(arg, "--tau-m") == 0) {
            if (next_double(argc, argv, &i, arg, &tau_m) != 0) return 2;
        } else if (strcmp(arg, "--v-rest") == 0) {
            if (next_double(argc, argv, &i, arg, &v_rest) != 0) return 2;
        } else if (strcmp(arg, "--v-thresh") == 0) {
            if (next_double(argc, argv, &i, arg, &v_thresh) != 0) return 2;
        } else if (strcmp(arg, "--v-reset") == 0) {
            if (next_double(argc, argv, &i, arg, &v_reset) != 0) return 2;
        } else if (strcmp(arg, "--r-m") == 0) {
            if (next_double(argc, argv, &i, arg, &r_m) != 0) return 2;
        } else if (strcmp(arg, "--out") == 0) {
            if (next_string(argc, argv, &i, arg, &out_path) != 0) return 2;
        } else {
            fprintf(stderr, "error: opcion desconocida para lif: %s\n", arg);
            return 2;
        }
    }

    if (duration <= 0.0 || dt <= 0.0 || tau_m <= 0.0) {
        fprintf(stderr, "error: --duration, --dt y --tau-m deben ser positivos\n");
        return 2;
    }

    LIF n;
    lif_init(&n, tau_m, v_rest, v_thresh, v_reset, r_m);
    n.i_ext = i_ext;

    int to_stdout = 0;
    FILE *out = open_output(out_path, &to_stdout);
    if (out == 0) {
        return 1;
    }

    int spikes = sim_run_lif_ex(out, &n, duration, dt, spikes_only);
    return finish_output(out, to_stdout, spikes, "LIF", duration, dt, out_path);
}

static int cmd_izh(int argc, char **argv)
{
    double a = 0.02;
    double b = 0.2;
    double c = -65.0;
    double d = 8.0;
    double v0 = -70.0;
    double i_ext = 10.0;
    double duration = 200.0;
    double dt = 0.1;
    const char *out_path = "run.csv";
    int spikes_only = 0;

    for (int i = 2; i < argc; ++i) {
        const char *arg = argv[i];
        if (strcmp(arg, "--duration") == 0) {
            if (next_double(argc, argv, &i, arg, &duration) != 0) return 2;
        } else if (strcmp(arg, "--dt") == 0) {
            if (next_double(argc, argv, &i, arg, &dt) != 0) return 2;
        } else if (strcmp(arg, "--i-ext") == 0) {
            if (next_double(argc, argv, &i, arg, &i_ext) != 0) return 2;
        } else if (strcmp(arg, "--spikes") == 0) {
            spikes_only = 1;
        } else if (strcmp(arg, "--a") == 0) {
            if (next_double(argc, argv, &i, arg, &a) != 0) return 2;
        } else if (strcmp(arg, "--b") == 0) {
            if (next_double(argc, argv, &i, arg, &b) != 0) return 2;
        } else if (strcmp(arg, "--c") == 0) {
            if (next_double(argc, argv, &i, arg, &c) != 0) return 2;
        } else if (strcmp(arg, "--d") == 0) {
            if (next_double(argc, argv, &i, arg, &d) != 0) return 2;
        } else if (strcmp(arg, "--v0") == 0) {
            if (next_double(argc, argv, &i, arg, &v0) != 0) return 2;
        } else if (strcmp(arg, "--out") == 0) {
            if (next_string(argc, argv, &i, arg, &out_path) != 0) return 2;
        } else {
            fprintf(stderr, "error: opcion desconocida para izh: %s\n", arg);
            return 2;
        }
    }

    if (duration <= 0.0 || dt <= 0.0) {
        fprintf(stderr, "error: --duration y --dt deben ser positivos\n");
        return 2;
    }

    Izhikevich n;
    izh_init(&n, a, b, c, d);
    n.v = v0;
    n.u = b * v0;
    n.i_ext = i_ext;

    int to_stdout = 0;
    FILE *out = open_output(out_path, &to_stdout);
    if (out == 0) {
        return 1;
    }

    int spikes = sim_run_izh_ex(out, &n, duration, dt, spikes_only);
    return finish_output(out, to_stdout, spikes, "Izhikevich", duration, dt, out_path);
}

static int cmd_adex(int argc, char **argv)
{
    double tau_m = 20.0, v_rest = -70.0, v_thresh = -50.0, v_reset = -60.0;
    double r_m = 100.0, delta_t = 2.0, tau_w = 30.0, a = 2.0, b = 60.0;
    double i_ext = 250.0, duration = 100.0, dt = 0.1;
    const char *out_path = "run.csv";
    int spikes_only = 0;
    for (int i = 2; i < argc; ++i) {
        const char *arg = argv[i];
        if (strcmp(arg, "--duration") == 0) {
            if (next_double(argc, argv, &i, arg, &duration) != 0) return 2;
        } else if (strcmp(arg, "--dt") == 0) {
            if (next_double(argc, argv, &i, arg, &dt) != 0) return 2;
        } else if (strcmp(arg, "--i-ext") == 0) {
            if (next_double(argc, argv, &i, arg, &i_ext) != 0) return 2;
        } else if (strcmp(arg, "--spikes") == 0) {
            spikes_only = 1;
        } else if (strcmp(arg, "--tau-m") == 0) {
            if (next_double(argc, argv, &i, arg, &tau_m) != 0) return 2;
        } else if (strcmp(arg, "--v-rest") == 0) {
            if (next_double(argc, argv, &i, arg, &v_rest) != 0) return 2;
        } else if (strcmp(arg, "--v-thresh") == 0) {
            if (next_double(argc, argv, &i, arg, &v_thresh) != 0) return 2;
        } else if (strcmp(arg, "--v-reset") == 0) {
            if (next_double(argc, argv, &i, arg, &v_reset) != 0) return 2;
        } else if (strcmp(arg, "--r-m") == 0) {
            if (next_double(argc, argv, &i, arg, &r_m) != 0) return 2;
        } else if (strcmp(arg, "--delta-t") == 0) {
            if (next_double(argc, argv, &i, arg, &delta_t) != 0) return 2;
        } else if (strcmp(arg, "--tau-w") == 0) {
            if (next_double(argc, argv, &i, arg, &tau_w) != 0) return 2;
        } else if (strcmp(arg, "--a") == 0) {
            if (next_double(argc, argv, &i, arg, &a) != 0) return 2;
        } else if (strcmp(arg, "--b") == 0) {
            if (next_double(argc, argv, &i, arg, &b) != 0) return 2;
        } else if (strcmp(arg, "--out") == 0) {
            if (next_string(argc, argv, &i, arg, &out_path) != 0) return 2;
        } else {
            fprintf(stderr, "error: opcion desconocida para adex: %s\n", arg);
            return 2;
        }
    }
    AdEx n;
    adex_init(&n, tau_m, v_rest, v_thresh, v_reset, r_m, delta_t, tau_w, a, b);
    n.i_ext = i_ext;
    int to_stdout = 0;
    FILE *out = open_output(out_path, &to_stdout);
    if (out == 0) return 1;
    int spikes = sim_run_adex_ex(out, &n, duration, dt, spikes_only);
    return finish_output(out, to_stdout, spikes, "AdEx", duration, dt, out_path);
}

static int cmd_hh(int argc, char **argv)
{
    double i_ext = 10.0, duration = 200.0, dt = 0.1;
    const char *out_path = "run.csv";
    int spikes_only = 0;
    for (int i = 2; i < argc; ++i) {
        const char *arg = argv[i];
        if (strcmp(arg, "--duration") == 0) {
            if (next_double(argc, argv, &i, arg, &duration) != 0) return 2;
        } else if (strcmp(arg, "--dt") == 0) {
            if (next_double(argc, argv, &i, arg, &dt) != 0) return 2;
        } else if (strcmp(arg, "--i-ext") == 0) {
            if (next_double(argc, argv, &i, arg, &i_ext) != 0) return 2;
        } else if (strcmp(arg, "--spikes") == 0) {
            spikes_only = 1;
        } else if (strcmp(arg, "--out") == 0) {
            if (next_string(argc, argv, &i, arg, &out_path) != 0) return 2;
        } else {
            fprintf(stderr, "error: opcion desconocida para hh: %s\n", arg);
            return 2;
        }
    }
    HodgkinHuxley n;
    hh_init(&n);
    n.i_ext = i_ext;
    int to_stdout = 0;
    FILE *out = open_output(out_path, &to_stdout);
    if (out == 0) return 1;
    int spikes = sim_run_hh_ex(out, &n, duration, dt, spikes_only);
    return finish_output(out, to_stdout, spikes, "HodgkinHuxley", duration, dt, out_path);
}

static int cmd_multi(int argc, char **argv)
{
    double tau_m = 20.0, v_rest = -70.0, v_thresh = -55.0, v_reset = -75.0;
    double r_m = 100.0, tau_d = 20.0, r_d = 100.0, g_c = 10.0;
    double i_soma = 250.0, i_dend = 0.0, duration = 100.0, dt = 0.1;
    const char *out_path = "run.csv";
    int spikes_only = 0;
    for (int i = 2; i < argc; ++i) {
        const char *arg = argv[i];
        if (strcmp(arg, "--duration") == 0) {
            if (next_double(argc, argv, &i, arg, &duration) != 0) return 2;
        } else if (strcmp(arg, "--dt") == 0) {
            if (next_double(argc, argv, &i, arg, &dt) != 0) return 2;
        } else if (strcmp(arg, "--i-ext") == 0) {
            if (next_double(argc, argv, &i, arg, &i_soma) != 0) return 2;
        } else if (strcmp(arg, "--i-dend") == 0) {
            if (next_double(argc, argv, &i, arg, &i_dend) != 0) return 2;
        } else if (strcmp(arg, "--spikes") == 0) {
            spikes_only = 1;
        } else if (strcmp(arg, "--tau-m") == 0) {
            if (next_double(argc, argv, &i, arg, &tau_m) != 0) return 2;
        } else if (strcmp(arg, "--v-rest") == 0) {
            if (next_double(argc, argv, &i, arg, &v_rest) != 0) return 2;
        } else if (strcmp(arg, "--v-thresh") == 0) {
            if (next_double(argc, argv, &i, arg, &v_thresh) != 0) return 2;
        } else if (strcmp(arg, "--v-reset") == 0) {
            if (next_double(argc, argv, &i, arg, &v_reset) != 0) return 2;
        } else if (strcmp(arg, "--r-m") == 0) {
            if (next_double(argc, argv, &i, arg, &r_m) != 0) return 2;
        } else if (strcmp(arg, "--tau-d") == 0) {
            if (next_double(argc, argv, &i, arg, &tau_d) != 0) return 2;
        } else if (strcmp(arg, "--r-d") == 0) {
            if (next_double(argc, argv, &i, arg, &r_d) != 0) return 2;
        } else if (strcmp(arg, "--g-c") == 0) {
            if (next_double(argc, argv, &i, arg, &g_c) != 0) return 2;
        } else if (strcmp(arg, "--out") == 0) {
            if (next_string(argc, argv, &i, arg, &out_path) != 0) return 2;
        } else {
            fprintf(stderr, "error: opcion desconocida para multi: %s\n", arg);
            return 2;
        }
    }
    Multi2 n;
    multi2_init(&n, tau_m, v_rest, v_thresh, v_reset, r_m, tau_d, v_rest, r_d, g_c);
    n.i_soma = i_soma;
    n.i_dend = i_dend;
    int to_stdout = 0;
    FILE *out = open_output(out_path, &to_stdout);
    if (out == 0) return 1;
    int spikes = sim_run_multi2_ex(out, &n, duration, dt, spikes_only);
    return finish_output(out, to_stdout, spikes, "Multi2", duration, dt, out_path);
}

static int parse_solver_arg(const char *text, int *out)
{
    if (strcmp(text, "euler") == 0) *out = SOMA_SOLVER_EULER;
    else if (strcmp(text, "midpoint") == 0) *out = SOMA_SOLVER_MIDPOINT;
    else if (strcmp(text, "rk4") == 0) *out = SOMA_SOLVER_RK4;
    else return -1;
    return 0;
}

static int cmd_two(int argc, char **argv)
{
    PairConfig cfg;
    pair_config_default(&cfg);
    int conductance_set = 0;
    int rev_set = 0;
    int tau_set = 0;
    int spikes_only = 0;
    const char *out_path = "run.csv";

    for (int i = 2; i < argc; ++i) {
        const char *arg = argv[i];
        if (strcmp(arg, "--kind") == 0) {
            const char *kind = 0;
            if (next_string(argc, argv, &i, arg, &kind) != 0) return 2;
            if (strcmp(kind, "chemical") == 0) {
                cfg.synapse_kind = SOMA_SYNAPSE_CHEMICAL;
            } else if (strcmp(kind, "basic") == 0) {
                cfg.synapse_kind = SOMA_SYNAPSE_BASIC;
            } else if (strcmp(kind, "nmda") == 0) {
                cfg.synapse_kind = SOMA_SYNAPSE_NMDA;
            } else if (strcmp(kind, "gabaa") == 0) {
                cfg.synapse_kind = SOMA_SYNAPSE_GABAA;
            } else if (strcmp(kind, "gabab") == 0) {
                cfg.synapse_kind = SOMA_SYNAPSE_GABAB;
            } else if (strcmp(kind, "electrical") == 0) {
                cfg.synapse_kind = SOMA_SYNAPSE_ELECTRICAL;
            } else {
                fprintf(stderr, "error: --kind debe ser 'basic', 'chemical', 'nmda', 'gabaa', 'gabab' o 'electrical'\n");
                return 2;
            }
        } else if (strcmp(arg, "--duration") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.duration_ms) != 0) return 2;
        } else if (strcmp(arg, "--dt") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.dt_ms) != 0) return 2;
        } else if (strcmp(arg, "--pre-i-ext") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.pre_i_ext) != 0) return 2;
        } else if (strcmp(arg, "--post-i-ext") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.post_i_ext) != 0) return 2;
        } else if (strcmp(arg, "--pre-tau-m") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.pre_params.tau_m) != 0) return 2;
        } else if (strcmp(arg, "--pre-v-rest") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.pre_params.v_rest) != 0) return 2;
        } else if (strcmp(arg, "--pre-v-thresh") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.pre_params.v_thresh) != 0) return 2;
        } else if (strcmp(arg, "--pre-v-reset") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.pre_params.v_reset) != 0) return 2;
        } else if (strcmp(arg, "--pre-r-m") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.pre_params.r_m) != 0) return 2;
        } else if (strcmp(arg, "--post-tau-m") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.post_params.tau_m) != 0) return 2;
        } else if (strcmp(arg, "--post-v-rest") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.post_params.v_rest) != 0) return 2;
        } else if (strcmp(arg, "--post-v-thresh") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.post_params.v_thresh) != 0) return 2;
        } else if (strcmp(arg, "--post-v-reset") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.post_params.v_reset) != 0) return 2;
        } else if (strcmp(arg, "--post-r-m") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.post_params.r_m) != 0) return 2;
        } else if (strcmp(arg, "--delay") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.delay_ms) != 0) return 2;
        } else if (strcmp(arg, "--conductance") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.conductance_ns) != 0) return 2;
            conductance_set = 1;
        } else if (strcmp(arg, "--reversal") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.reversal_mv) != 0) return 2;
            rev_set = 1;
        } else if (strcmp(arg, "--tau-rise") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.tau_rise_ms) != 0) return 2;
            tau_set = 1;
        } else if (strcmp(arg, "--tau-decay") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.tau_decay_ms) != 0) return 2;
            tau_set = 1;
        } else if (strcmp(arg, "--dopamine") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.dopamine) != 0) return 2;
        } else if (strcmp(arg, "--plasticity") == 0) {
            const char *pl = 0;
            if (next_string(argc, argv, &i, arg, &pl) != 0) return 2;
            if (strcmp(pl, "pairwise") == 0) cfg.plasticity_mode = SOMA_PLASTICITY_PAIRWISE;
            else if (strcmp(pl, "triplet") == 0) cfg.plasticity_mode = SOMA_PLASTICITY_TRIPLET;
            else if (strcmp(pl, "bcm") == 0) cfg.plasticity_mode = SOMA_PLASTICITY_BCM;
            else { fprintf(stderr, "error: --plasticity debe ser 'pairwise', 'triplet' o 'bcm'\n"); return 2; }
        } else if (strcmp(arg, "--solver") == 0) {
            const char *sv = 0;
            if (next_string(argc, argv, &i, arg, &sv) != 0) return 2;
            if (parse_solver_arg(sv, &cfg.solver) != 0) {
                fprintf(stderr, "error: --solver debe ser 'euler', 'midpoint' o 'rk4'\n");
                return 2;
            }
        } else if (strcmp(arg, "--spikes") == 0) {
            spikes_only = 1;
        } else if (strcmp(arg, "--out") == 0) {
            if (next_string(argc, argv, &i, arg, &out_path) != 0) return 2;
        } else {
            fprintf(stderr, "error: opcion desconocida para two: %s\n", arg);
            return 2;
        }
    }

    /* Presets de subtipo chemical si el usuario no fijo esos parametros. */
    if (cfg.synapse_kind == SOMA_SYNAPSE_NMDA && !tau_set) {
        cfg.tau_rise_ms = 50.0;
        cfg.tau_decay_ms = 100.0;
    }
    if (cfg.synapse_kind == SOMA_SYNAPSE_GABAA && !rev_set) {
        cfg.reversal_mv = -80.0;
    }
    if (cfg.synapse_kind == SOMA_SYNAPSE_GABAB) {
        if (!rev_set) cfg.reversal_mv = -90.0;
        if (!tau_set) { cfg.tau_rise_ms = 50.0; cfg.tau_decay_ms = 100.0; }
    }
    if (!conductance_set) {
        cfg.conductance_ns = (cfg.synapse_kind == SOMA_SYNAPSE_BASIC) ? 1000.0 : 50.0;
    }
    if (cfg.duration_ms <= 0.0 || cfg.dt_ms <= 0.0) {
        fprintf(stderr, "error: --duration y --dt deben ser positivos\n");
        return 2;
    }
    if (cfg.delay_ms < 0.0 || cfg.conductance_ns < 0.0) {
        fprintf(stderr, "error: --delay y --conductance deben ser no negativos\n");
        return 2;
    }
    if (cfg.synapse_kind >= SOMA_SYNAPSE_CHEMICAL &&
        cfg.synapse_kind <= SOMA_SYNAPSE_GABAB &&
        (cfg.tau_rise_ms <= 0.0 || cfg.tau_decay_ms <= cfg.tau_rise_ms)) {
        fprintf(stderr, "error: la sinapsis quimica requiere tau_decay > tau_rise > 0\n");
        return 2;
    }

    int to_stdout = 0;
    FILE *out = open_output(out_path, &to_stdout);
    if (out == 0) {
        return 1;
    }

    PairResult res;
    int rc = sim_run_pair_ex(out, &cfg, &res, spikes_only);
    int close_err = to_stdout ? 0 : fclose(out);
    if (rc != 0 || close_err != 0) {
        fprintf(stderr, "error: fallo al ejecutar la simulacion de dos neuronas\n");
        return 1;
    }

    fprintf(to_stdout ? stderr : stdout,
            "two: pre %d spikes, post %d spikes (primer spike pre=%.3f ms, "
            "post=%.3f ms; retardo=%.3f ms) -> %s\n",
            res.pre_spikes, res.post_spikes,
            res.pre_first_spike, res.post_first_spike,
            cfg.delay_ms, out_path);
    return 0;
}

static int cmd_network(int argc, char **argv)
{
    NetworkConfig cfg;
    network_config_default(&cfg);
    const char *out_path = "run_network.csv";
    int rev_set = 0;
    int tau_set = 0;

    for (int i = 2; i < argc; ++i) {
        const char *arg = argv[i];
        long lv = 0;
        if (strcmp(arg, "--n") == 0) {
            if (next_long(argc, argv, &i, arg, &lv) != 0) return 2;
            if (lv <= 0 || lv > 10000000) {
                fprintf(stderr, "error: --n fuera de rango (1..10000000)\n");
                return 2;
            }
            cfg.n_neurons = (int)lv;
        } else if (strcmp(arg, "--p") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.connect_prob) != 0) return 2;
        } else if (strcmp(arg, "--seed") == 0) {
            if (next_long(argc, argv, &i, arg, &lv) != 0) return 2;
            cfg.seed = (unsigned long)lv;
        } else if (strcmp(arg, "--kind") == 0) {
            const char *kind = 0;
            if (next_string(argc, argv, &i, arg, &kind) != 0) return 2;
            if (strcmp(kind, "chemical") == 0) {
                cfg.synapse_kind = SOMA_SYNAPSE_CHEMICAL;
            } else if (strcmp(kind, "basic") == 0) {
                cfg.synapse_kind = SOMA_SYNAPSE_BASIC;
            } else if (strcmp(kind, "nmda") == 0) {
                cfg.synapse_kind = SOMA_SYNAPSE_NMDA;
            } else if (strcmp(kind, "gabaa") == 0) {
                cfg.synapse_kind = SOMA_SYNAPSE_GABAA;
            } else if (strcmp(kind, "gabab") == 0) {
                cfg.synapse_kind = SOMA_SYNAPSE_GABAB;
            } else if (strcmp(kind, "electrical") == 0) {
                cfg.synapse_kind = SOMA_SYNAPSE_ELECTRICAL;
            } else {
                fprintf(stderr, "error: --kind debe ser 'basic', 'chemical', 'nmda', 'gabaa', 'gabab' o 'electrical'\n");
                return 2;
            }
        } else if (strcmp(arg, "--duration") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.duration_ms) != 0) return 2;
        } else if (strcmp(arg, "--dt") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.dt_ms) != 0) return 2;
        } else if (strcmp(arg, "--i-ext") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.i_ext_pa) != 0) return 2;
        } else if (strcmp(arg, "--driven-frac") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.driven_fraction) != 0) return 2;
        } else if (strcmp(arg, "--inhibitory-frac") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.inhibitory_fraction) != 0) return 2;
        } else if (strcmp(arg, "--inhibitory-reversal") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.inhibitory_reversal_mv) != 0) return 2;
        } else if (strcmp(arg, "--inhibitory-conductance") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.inhibitory_conductance_ns) != 0) return 2;
        } else if (strcmp(arg, "--inhibitory-delay") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.inhibitory_delay_ms) != 0) return 2;
        } else if (strcmp(arg, "--inhibitory-tau-rise") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.inhibitory_tau_rise_ms) != 0) return 2;
        } else if (strcmp(arg, "--inhibitory-tau-decay") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.inhibitory_tau_decay_ms) != 0) return 2;
        } else if (strcmp(arg, "--i-ext-spread") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.i_ext_spread) != 0) return 2;
        } else if (strcmp(arg, "--tau-spread") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.tau_spread) != 0) return 2;
        } else if (strcmp(arg, "--conductance-spread") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.conductance_spread) != 0) return 2;
        } else if (strcmp(arg, "--tau-m") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.lif_params.tau_m) != 0) return 2;
        } else if (strcmp(arg, "--v-rest") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.lif_params.v_rest) != 0) return 2;
        } else if (strcmp(arg, "--v-thresh") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.lif_params.v_thresh) != 0) return 2;
        } else if (strcmp(arg, "--v-reset") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.lif_params.v_reset) != 0) return 2;
        } else if (strcmp(arg, "--r-m") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.lif_params.r_m) != 0) return 2;
        } else if (strcmp(arg, "--noise-sigma") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.noise_sigma_pa) != 0) return 2;
        } else if (strcmp(arg, "--corr-noise-frac") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.corr_noise_frac) != 0) return 2;
            if (cfg.corr_noise_frac < 0.0 || cfg.corr_noise_frac > 1.0) {
                fprintf(stderr, "error: --corr-noise-frac fuera de [0,1]\n");
                return 2;
            }
        } else if (strcmp(arg, "--adapt-step") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.adapt_step_pa) != 0) return 2;
        } else if (strcmp(arg, "--adapt-tau") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.adapt_tau_ms) != 0) return 2;
        } else if (strcmp(arg, "--delay") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.delay_ms) != 0) return 2;
        } else if (strcmp(arg, "--conductance") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.conductance_ns) != 0) return 2;
        } else if (strcmp(arg, "--reversal") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.reversal_mv) != 0) return 2;
            rev_set = 1;
        } else if (strcmp(arg, "--tau-rise") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.tau_rise_ms) != 0) return 2;
            tau_set = 1;
        } else if (strcmp(arg, "--tau-decay") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.tau_decay_ms) != 0) return 2;
            tau_set = 1;
        } else if (strcmp(arg, "--dopamine") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.dopamine) != 0) return 2;
        } else if (strcmp(arg, "--plasticity") == 0) {
            const char *pl = 0;
            if (next_string(argc, argv, &i, arg, &pl) != 0) return 2;
            if (strcmp(pl, "pairwise") == 0) cfg.plasticity_mode = SOMA_PLASTICITY_PAIRWISE;
            else if (strcmp(pl, "triplet") == 0) cfg.plasticity_mode = SOMA_PLASTICITY_TRIPLET;
            else if (strcmp(pl, "bcm") == 0) cfg.plasticity_mode = SOMA_PLASTICITY_BCM;
            else { fprintf(stderr, "error: --plasticity debe ser 'pairwise', 'triplet' o 'bcm'\n"); return 2; }
        } else if (strcmp(arg, "--solver") == 0) {
            const char *sv = 0;
            if (next_string(argc, argv, &i, arg, &sv) != 0) return 2;
            if (parse_solver_arg(sv, &cfg.solver) != 0) {
                fprintf(stderr, "error: --solver debe ser 'euler', 'midpoint' o 'rk4'\n");
                return 2;
            }
        } else if (strcmp(arg, "--topology") == 0) {
            const char *topo = 0;
            if (next_string(argc, argv, &i, arg, &topo) != 0) return 2;
            if (strcmp(topo, "random") == 0) cfg.topology = SOMA_TOPOLOGY_RANDOM;
            else if (strcmp(topo, "spatial") == 0) cfg.topology = SOMA_TOPOLOGY_SPATIAL;
            else if (strcmp(topo, "smallworld") == 0) cfg.topology = SOMA_TOPOLOGY_SMALLWORLD;
            else if (strcmp(topo, "scalefree") == 0) cfg.topology = SOMA_TOPOLOGY_SCALE_FREE;
            else if (strcmp(topo, "layered") == 0) cfg.topology = SOMA_TOPOLOGY_LAYERED;
            else { fprintf(stderr, "error: --topology debe ser 'random', 'spatial', 'smallworld', 'scalefree' o 'layered'\n"); return 2; }
        } else if (strcmp(arg, "--topo-param") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.topo_param) != 0) return 2;
        } else if (strcmp(arg, "--homeo-target") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.homeo_target_hz) != 0) return 2;
        } else if (strcmp(arg, "--homeo-eta") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.homeo_eta) != 0) return 2;
        } else if (strcmp(arg, "--homeo-tau") == 0) {
            if (next_double(argc, argv, &i, arg, &cfg.homeo_tau_ms) != 0) return 2;
        } else if (strcmp(arg, "--prune-period") == 0) {
            if (next_long(argc, argv, &i, arg, &lv) != 0) return 2;
            if (lv < 0) { fprintf(stderr, "error: --prune-period negativo\n"); return 2; }
            cfg.prune_period_steps = lv;
        } else if (strcmp(arg, "--record") == 0) {
            if (next_long(argc, argv, &i, arg, &lv) != 0) return 2;
            if (lv < 0 || lv >= cfg.n_neurons) {
                fprintf(stderr, "error: --record fuera de rango\n");
                return 2;
            }
            cfg.record_idx = (int)lv;
        } else if (strcmp(arg, "--event") == 0) {
            cfg.event_driven = 1;
        } else if (strcmp(arg, "--spikes") == 0) {
            /* La red siempre escribe eventos; se acepta por compatibilidad. */
        } else if (strcmp(arg, "--out") == 0) {
            if (next_string(argc, argv, &i, arg, &out_path) != 0) return 2;
        } else {
            fprintf(stderr, "error: opcion desconocida para network: %s\n", arg);
            return 2;
        }
    }

    /* Presets de subtipo chemical si el usuario no fijo esos parametros. */
    if (cfg.synapse_kind == SOMA_SYNAPSE_NMDA && !tau_set) {
        cfg.tau_rise_ms = 50.0;
        cfg.tau_decay_ms = 100.0;
    }
    if (cfg.synapse_kind == SOMA_SYNAPSE_GABAA && !rev_set) {
        cfg.reversal_mv = -80.0;
    }
    if (cfg.synapse_kind == SOMA_SYNAPSE_GABAB) {
        if (!rev_set) cfg.reversal_mv = -90.0;
        if (!tau_set) { cfg.tau_rise_ms = 50.0; cfg.tau_decay_ms = 100.0; }
    }
    if (cfg.connect_prob < 0.0 || cfg.connect_prob > 1.0) {
        fprintf(stderr, "error: --p debe estar entre 0 y 1\n");
        return 2;
    }
    if (cfg.driven_fraction < 0.0 || cfg.driven_fraction > 1.0) {
        fprintf(stderr, "error: --driven-frac debe estar entre 0 y 1\n");
        return 2;
    }
    if (cfg.inhibitory_fraction < 0.0 || cfg.inhibitory_fraction > 1.0) {
        fprintf(stderr, "error: --inhibitory-frac debe estar entre 0 y 1\n");
        return 2;
    }
    if (cfg.i_ext_spread < 0.0 || cfg.i_ext_spread > 0.95 ||
        cfg.tau_spread < 0.0 || cfg.tau_spread > 0.9 ||
        cfg.conductance_spread < 0.0 || cfg.conductance_spread > 0.95) {
        fprintf(stderr, "error: dispersiones fuera de rango (i-ext/conductance 0..0.95, tau 0..0.9)\n");
        return 2;
    }
    if (cfg.synapse_kind >= SOMA_SYNAPSE_CHEMICAL &&
        cfg.synapse_kind <= SOMA_SYNAPSE_GABAB &&
        (cfg.tau_rise_ms <= 0.0 || cfg.tau_decay_ms <= cfg.tau_rise_ms)) {
        fprintf(stderr, "error: la sinapsis quimica requiere tau_decay > tau_rise > 0\n");
        return 2;
    }

    int to_stdout = 0;
    FILE *out = open_output(out_path, &to_stdout);
    if (out == 0) {
        return 1;
    }

    NetworkResult res;
    int rc = sim_run_network(out, &cfg, &res);
    int close_err = to_stdout ? 0 : fclose(out);
    if (rc != 0 || close_err != 0) {
        fprintf(stderr, "error: fallo al ejecutar la simulacion de red\n");
        return 1;
    }

    fprintf(to_stdout ? stderr : stdout,
            "network: %d neuronas, %ld sinapsis, %ld spikes "
            "(duration=%.3f ms, dt=%.4f ms) -> %s\n",
            res.n_neurons, res.n_synapses, res.total_spikes,
            cfg.duration_ms, cfg.dt_ms, out_path);
    return 0;
}

static int cmd_vm_impl(const char *prog_path, const char *db_path, int readonly)
{
    FILE *f = fopen(prog_path, "rb");
    if (f == NULL) {
        fprintf(stderr, "error: no se pudo abrir '%s'\n", prog_path);
        return 1;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return 1;
    }
    long size = ftell(f);
    if (size < 0) {
        fclose(f);
        return 1;
    }
    rewind(f);
    char *text = (char *)malloc((size_t)size + 1);
    if (text == NULL) {
        fclose(f);
        return 1;
    }
    size_t readn = fread(text, 1, (size_t)size, f);
    text[readn] = '\0';
    fclose(f);

    VmInstr *code = NULL;
    size_t len = 0;
    if (vm_load_text(text, &code, &len) != 0) {
        fprintf(stderr, "error: no se pudo ensamblar '%s'\n", prog_path);
        free(text);
        return 1;
    }
    free(text);

    Vm *vm = readonly ? vm_create_readonly(db_path) : vm_create(db_path);
    if (vm == NULL) {
        fprintf(stderr, "error: no se pudo abrir la base de datos VM\n");
        vm_free_program(code, len);
        return 1;
    }
    int rc = vm_run(vm, code, len);
    if (rc != 0) {
        int line = 0;
        int column = 0;
        const char *file = vm_error_file(vm);
        if (vm_error_position(vm, &line, &column)) {
            fprintf(stderr, "error VM %s%sl%d:c%d: %s\n",
                    file != NULL ? file : "", file != NULL ? " " : "",
                    line, column, vm_error(vm));
        } else {
            fprintf(stderr, "error VM: %s\n", vm_error(vm));
        }
    }
    vm_destroy(vm);
    vm_free_program(code, len);
    return (rc == 0) ? 0 : 1;
}

static int cmd_vm(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "Uso: soma_sim vm PROGRAMA.txt [DB]\n");
        return 2;
    }
    return cmd_vm_impl(argv[2], (argc >= 4) ? argv[3] : NULL, 0);
}

/* Hijo interno del sandbox: el padre (vm_run_script_sandboxed) ya puso
 * los rlimits; aqui solo se abre la BD en solo lectura y se ejecuta. */
static int cmd_vm_sandbox_child(int argc, char **argv)
{
    if (argc < 3) {
        return 2;
    }
    return cmd_vm_impl(argv[2], (argc >= 4) ? argv[3] : NULL, 1);
}

static char *read_entire_file(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (f == NULL) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long size = ftell(f);
    if (size < 0) { fclose(f); return NULL; }
    rewind(f);
    char *buf = (char *)malloc((size_t)size + 1);
    if (buf == NULL) { fclose(f); return NULL; }
    size_t n = fread(buf, 1, (size_t)size, f);
    buf[n] = '\0';
    fclose(f);
    return buf;
}

static int cmd_script_save(int argc, char **argv)
{
    if (argc < 5) {
        fprintf(stderr, "Uso: soma_sim script-save DB NOMBRE PROGRAMA.txt [AUTOR]\n");
        return 2;
    }
    char *body = read_entire_file(argv[4]);
    if (body == NULL) {
        fprintf(stderr, "error: no se pudo leer '%s'\n", argv[4]);
        return 1;
    }
    Vm *vm = vm_create(argv[2]);
    if (vm == NULL) {
        fprintf(stderr, "error: no se pudo abrir la base de datos\n");
        free(body);
        return 1;
    }
    int rc = vm_script_save_ex(vm, argv[3], body,
                               (argc >= 6) ? argv[5] : NULL, NULL);
    vm_destroy(vm);
    free(body);
    if (rc != 0) {
        fprintf(stderr, "error: no se pudo guardar el script\n");
        return 1;
    }
    printf("script guardado: %s\n", argv[3]);
    return 0;
}

static int cmd_script_info(int argc, char **argv)
{
    if (argc < 4) {
        fprintf(stderr, "Uso: soma_sim script-info DB NOMBRE\n");
        return 2;
    }
    Vm *vm = vm_create(argv[2]);
    if (vm == NULL) {
        fprintf(stderr, "error: no se pudo abrir la base de datos\n");
        return 1;
    }
    int version = 0;
    char hash[64];
    char parent[64];
    char author[256];
    int rc = vm_script_info(vm, argv[3], &version,
                            hash, sizeof(hash), parent, sizeof(parent),
                            author, sizeof(author));
    vm_destroy(vm);
    if (rc != 0) {
        fprintf(stderr, "error: script no encontrado: %s\n", argv[3]);
        return 1;
    }
    printf("version=%d\n", version);
    printf("hash=%s\n", hash);
    printf("parent_hash=%s\n", parent);
    printf("author=%s\n", author);
    return 0;
}

static int cmd_script_run(int argc, char **argv)
{
    if (argc < 4) {
        fprintf(stderr, "Uso: soma_sim script-run DB NOMBRE [TIMEOUT_S]\n");
        return 2;
    }
    double timeout = 5.0;
    if (argc >= 5) {
        char *end = NULL;
        timeout = strtod(argv[4], &end);
        if (end == argv[4] || *end != '\0' || timeout <= 0.0) {
            fprintf(stderr, "error: timeout invalido '%s'\n", argv[4]);
            return 2;
        }
    }
    static char out_buf[65536];
    int rc = vm_run_script_sandboxed(argv[2], argv[3], timeout,
                                     out_buf, sizeof(out_buf));
    fputs(out_buf, stdout);
    if (rc == 1) {
        fprintf(stderr, "sandbox: timeout tras %.3f s\n", timeout);
        return 1;
    }
    if (rc != 0) {
        fprintf(stderr, "sandbox: el script fallo (rc=%d)\n", rc);
        return 1;
    }
    return 0;
}

static int cmd_escuchar(int argc, char **argv)
{
    char err[512] = "";
    float *pcm = NULL;
    size_t n = 0;
    int rc = argc >= 3 ? voz_leer_wav(argv[2], &pcm, &n, err, sizeof(err))
                       : voz_grabar(10.0, 30.0, &pcm, &n, err, sizeof(err));
    char *texto = NULL;
    if (rc == 0 && n > 0) rc = voz_transcribir(pcm, n, &texto, err, sizeof(err));
    free(pcm);
    if (rc != 0) {
        fprintf(stderr, "error: %s\n", err);
        return 1;
    }
    puts(texto != NULL ? texto : "");
    free(texto);
    voz_cerrar();
    return 0;
}

/* Graba como escuchar() (espera a que se hable, corta tras 0.8 s de
 * silencio) y guarda el audio: para probar modelos con la misma voz. */
static int cmd_grabar(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "Uso: soma_sim grabar WAV\n");
        return 2;
    }
    char err[512] = "";
    float *pcm = NULL;
    size_t n = 0;
    int rc = voz_grabar(10.0, 30.0, &pcm, &n, err, sizeof(err));
    if (rc == 0 && n == 0) {
        fprintf(stderr, "no se oyo nada en 10 s\n");
        return 1;
    }
    if (rc == 0) rc = voz_escribir_wav(argv[2], pcm, n, VOZ_RATE, err, sizeof(err));
    free(pcm);
    if (rc != 0) {
        fprintf(stderr, "error: %s\n", err);
        return 1;
    }
    fprintf(stderr, "%.1f s grabados\n", (double)n / VOZ_RATE);
    return 0;
}

static int cmd_decir(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "Uso: soma_sim decir TEXTO [WAV]\n");
        return 2;
    }
    char err[512] = "";
    float *pcm = NULL;
    size_t n = 0;
    int rate = 0;
    int rc = voz_sintetizar(argv[2], &pcm, &n, &rate, err, sizeof(err));
    if (rc == 0) {
        rc = argc >= 4 ? voz_escribir_wav(argv[3], pcm, n, rate, err, sizeof(err))
                       : voz_reproducir(pcm, n, rate, err, sizeof(err));
    }
    free(pcm);
    voz_cerrar();
    if (rc != 0) {
        fprintf(stderr, "error: %s\n", err);
        return 1;
    }
    return 0;
}

#ifndef SOMA_VERSION
#define SOMA_VERSION "desconocida"
#endif

int main(int argc, char **argv)
{
    if (argc < 2) {
        usage(stderr);
        return 1;
    }
    if (strcmp(argv[1], "alive") == 0) {
        puts("Soma alive");
        return 0;
    }
    if (strcmp(argv[1], "lif") == 0) {
        return cmd_lif(argc, argv);
    }
    if (strcmp(argv[1], "izh") == 0) {
        return cmd_izh(argc, argv);
    }
    if (strcmp(argv[1], "adex") == 0) {
        return cmd_adex(argc, argv);
    }
    if (strcmp(argv[1], "hh") == 0) {
        return cmd_hh(argc, argv);
    }
    if (strcmp(argv[1], "multi") == 0) {
        return cmd_multi(argc, argv);
    }
    if (strcmp(argv[1], "two") == 0) {
        return cmd_two(argc, argv);
    }
    if (strcmp(argv[1], "network") == 0) {
        return cmd_network(argc, argv);
    }
    if (strcmp(argv[1], "vm") == 0) {
        return cmd_vm(argc, argv);
    }
    if (strcmp(argv[1], "vm-sandbox-child") == 0) {
        return cmd_vm_sandbox_child(argc, argv);
    }
    if (strcmp(argv[1], "script-save") == 0) {
        return cmd_script_save(argc, argv);
    }
    if (strcmp(argv[1], "script-info") == 0) {
        return cmd_script_info(argc, argv);
    }
    if (strcmp(argv[1], "script-run") == 0) {
        return cmd_script_run(argc, argv);
    }
    if (strcmp(argv[1], "escuchar") == 0) {
        return cmd_escuchar(argc, argv);
    }
    if (strcmp(argv[1], "grabar") == 0) {
        return cmd_grabar(argc, argv);
    }
    if (strcmp(argv[1], "decir") == 0) {
        return cmd_decir(argc, argv);
    }
    if (strcmp(argv[1], "--version") == 0) {
        printf("soma_sim %s\n", SOMA_VERSION);
        return 0;
    }
    if (strcmp(argv[1], "--help") == 0 || strcmp(argv[1], "-h") == 0) {
        usage(stdout);
        return 0;
    }
    fprintf(stderr, "error: comando desconocido: %s\n", argv[1]);
    usage(stderr);
    return 2;
}
