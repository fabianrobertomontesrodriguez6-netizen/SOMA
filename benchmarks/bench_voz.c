/* Mide whisper sobre WAVs: carga el modelo una vez (SOMA_WHISPER_MODEL) y
 * transcribe cada fichero, cronometrando aparte la carga y cada
 * transcripcion. Lo compila y lanza benchmarks/bench_voz.py.
 *
 *   build/bench_voz A.wav [B.wav...]
 * Salida por stdout, una linea por WAV: segundos_audio <TAB> ms <TAB> texto
 * y al final «carga <TAB> ms». */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "voz.h"

static double ahora_ms(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "Uso: bench_voz A.wav [B.wav...]\n");
        return 2;
    }
    char err[512] = "";
    /* La carga se mide con un segundo de tono: whisper ignora el silencio
     * puro (voz_transcribir no lo llega a mandar). */
    float tono[VOZ_RATE];
    for (int i = 0; i < VOZ_RATE; ++i) tono[i] = (i / 40) % 2 ? 0.1f : -0.1f;
    char *texto = NULL;
    double t0 = ahora_ms();
    if (voz_transcribir(tono, VOZ_RATE, &texto, err, sizeof(err)) != 0) {
        fprintf(stderr, "error: %s\n", err);
        return 1;
    }
    double carga = ahora_ms() - t0;
    free(texto);
    for (int f = 1; f < argc; ++f) {
        float *pcm = NULL;
        size_t n = 0;
        if (voz_leer_wav(argv[f], &pcm, &n, err, sizeof(err)) != 0) {
            fprintf(stderr, "error: %s\n", err);
            return 1;
        }
        t0 = ahora_ms();
        int rc = voz_transcribir(pcm, n, &texto, err, sizeof(err));
        double ms = ahora_ms() - t0;
        free(pcm);
        if (rc != 0) {
            fprintf(stderr, "error: %s\n", err);
            return 1;
        }
        printf("%.2f\t%.0f\t%s\n", (double)n / VOZ_RATE, ms, texto);
        fflush(stdout);
        free(texto);
    }
    printf("carga\t%.0f\n", carga);
    voz_cerrar();
    return 0;
}
