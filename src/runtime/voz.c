#define _POSIX_C_SOURCE 200809L /* readlink con -std=c11 estricto */

#include "voz.h"

#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <pulse/error.h>
#include <pulse/simple.h>

#include "whisper.h"

static int voz_fail(char *err, size_t errlen, const char *fmt, ...)
{
    if (err != NULL && errlen > 0) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(err, errlen, fmt, ap);
        va_end(ap);
    }
    return -1;
}

/* --- WAV ---------------------------------------------------------------- */

static uint32_t rd32(const unsigned char *p)
{
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 |
           (uint32_t)p[3] << 24;
}

static uint16_t rd16(const unsigned char *p)
{
    return (uint16_t)(p[0] | p[1] << 8);
}

/* Pasa `n` muestras mono de `rate` a VOZ_RATE por interpolacion lineal.
 * Basta para voz: whisper filtra por encima de 8 kHz de todos modos. */
static float *voz_resample(const float *in, size_t n, int rate, size_t *out_n)
{
    if (rate == VOZ_RATE) {
        float *copy = (float *)malloc((n > 0 ? n : 1) * sizeof(float));
        if (copy != NULL && n > 0) memcpy(copy, in, n * sizeof(float));
        *out_n = n;
        return copy;
    }
    size_t m = (size_t)((double)n * VOZ_RATE / rate);
    float *out = (float *)malloc((m > 0 ? m : 1) * sizeof(float));
    if (out == NULL) return NULL;
    double step = (double)rate / VOZ_RATE;
    for (size_t i = 0; i < m; ++i) {
        double pos = (double)i * step;
        size_t j = (size_t)pos;
        double frac = pos - (double)j;
        float a = in[j < n ? j : n - 1];
        float b = in[j + 1 < n ? j + 1 : n - 1];
        out[i] = (float)(a + (b - a) * frac);
    }
    *out_n = m;
    return out;
}

int voz_leer_wav(const char *path, float **pcm, size_t *n,
                 char *err, size_t errlen)
{
    *pcm = NULL;
    *n = 0;
    FILE *f = fopen(path, "rb");
    if (f == NULL) return voz_fail(err, errlen, "no se puede abrir %s", path);
    unsigned char head[12];
    if (fread(head, 1, 12, f) != 12 || memcmp(head, "RIFF", 4) != 0 ||
        memcmp(head + 8, "WAVE", 4) != 0) {
        fclose(f);
        return voz_fail(err, errlen, "%s no es un WAV", path);
    }
    int format = 0, channels = 0, rate = 0, bits = 0;
    unsigned char *data = NULL;
    uint32_t data_len = 0;
    unsigned char ch[8];
    while (fread(ch, 1, 8, f) == 8) {
        uint32_t len = rd32(ch + 4);
        if (memcmp(ch, "fmt ", 4) == 0 && len >= 16 && len < 4096) {
            unsigned char fmt[4096];
            if (fread(fmt, 1, len, f) != len) break;
            format = rd16(fmt);
            channels = rd16(fmt + 2);
            rate = (int)rd32(fmt + 4);
            bits = rd16(fmt + 14);
            if (format == 0xFFFE && len >= 26) format = rd16(fmt + 24);
        } else if (memcmp(ch, "data", 4) == 0 && data == NULL) {
            data = (unsigned char *)malloc(len > 0 ? len : 1);
            if (data == NULL) break;
            data_len = (uint32_t)fread(data, 1, len, f);
        } else if (fseek(f, (long)len, SEEK_CUR) != 0) {
            break;
        }
        if (len & 1) fseek(f, 1, SEEK_CUR); /* los trozos van alineados a 2 */
        if (data != NULL && format != 0) break;
    }
    fclose(f);
    if (data == NULL || channels <= 0 || rate <= 0 ||
        !((format == 1 && bits == 16) || (format == 3 && bits == 32))) {
        free(data);
        return voz_fail(err, errlen, "%s: solo WAV PCM de 16 bits o float de"
                        " 32", path);
    }
    size_t frame = (size_t)channels * (size_t)(bits / 8);
    size_t frames = data_len / frame;
    float *mono = (float *)malloc((frames > 0 ? frames : 1) * sizeof(float));
    if (mono == NULL) {
        free(data);
        return voz_fail(err, errlen, "sin memoria para el audio");
    }
    for (size_t i = 0; i < frames; ++i) {
        double sum = 0.0;
        for (int c = 0; c < channels; ++c) {
            const unsigned char *p = data + i * frame + (size_t)c * (bits / 8);
            if (bits == 16) {
                sum += (int16_t)rd16(p) / 32768.0;
            } else {
                float v;
                memcpy(&v, p, sizeof(v));
                sum += v;
            }
        }
        mono[i] = (float)(sum / channels);
    }
    free(data);
    *pcm = voz_resample(mono, frames, rate, n);
    free(mono);
    if (*pcm == NULL) return voz_fail(err, errlen, "sin memoria para el audio");
    return 0;
}

int voz_escribir_wav(const char *path, const float *pcm, size_t n, int rate,
                     char *err, size_t errlen)
{
    FILE *f = fopen(path, "wb");
    if (f == NULL) return voz_fail(err, errlen, "no se puede crear %s", path);
    uint32_t data_len = (uint32_t)(n * 2);
    unsigned char h[44];
    memcpy(h, "RIFF", 4);
    uint32_t v = 36 + data_len;
    for (int i = 0; i < 4; ++i) h[4 + i] = (unsigned char)(v >> (8 * i));
    memcpy(h + 8, "WAVEfmt ", 8);
    const uint32_t fmt_vals[] = {16};
    for (int i = 0; i < 4; ++i) h[16 + i] = (unsigned char)(fmt_vals[0] >> (8 * i));
    h[20] = 1; h[21] = 0;               /* PCM */
    h[22] = 1; h[23] = 0;               /* mono */
    for (int i = 0; i < 4; ++i) h[24 + i] = (unsigned char)((uint32_t)rate >> (8 * i));
    v = (uint32_t)rate * 2;
    for (int i = 0; i < 4; ++i) h[28 + i] = (unsigned char)(v >> (8 * i));
    h[32] = 2; h[33] = 0;               /* bytes por muestra */
    h[34] = 16; h[35] = 0;              /* bits */
    memcpy(h + 36, "data", 4);
    for (int i = 0; i < 4; ++i) h[40 + i] = (unsigned char)(data_len >> (8 * i));
    int ok = fwrite(h, 1, 44, f) == 44;
    for (size_t i = 0; ok && i < n; ++i) {
        float x = pcm[i];
        if (x > 1.0f) x = 1.0f;
        if (x < -1.0f) x = -1.0f;
        int16_t s = (int16_t)lrintf(x * 32767.0f);
        unsigned char b[2] = {(unsigned char)(s & 0xFF),
                              (unsigned char)((s >> 8) & 0xFF)};
        ok = fwrite(b, 1, 2, f) == 2;
    }
    if (fclose(f) != 0) ok = 0;
    return ok ? 0 : voz_fail(err, errlen, "no se pudo escribir %s", path);
}

/* --- Microfono y altavoz -------------------------------------------------- */

static double voz_rms(const float *x, size_t n)
{
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += (double)x[i] * x[i];
    return n > 0 ? sqrt(s / (double)n) : 0.0;
}

/* SOMA_VOZ_DEBUG=1: escuchar cuenta por stderr el nivel del microfono, el
 * umbral y por que devuelve "" (para ajustar la ganancia o el umbral). */
static int voz_debug(void)
{
    const char *d = getenv("SOMA_VOZ_DEBUG");
    return d != NULL && d[0] != '\0' && strcmp(d, "0") != 0;
}

int voz_grabar(double max_espera_s, double max_s, float **pcm, size_t *n,
               char *err, size_t errlen)
{
    *pcm = NULL;
    *n = 0;
    pa_sample_spec spec = {PA_SAMPLE_FLOAT32LE, VOZ_RATE, 1};
    pa_buffer_attr attr;
    memset(&attr, 0xFF, sizeof(attr)); /* (uint32_t)-1: lo decide el servidor */
    attr.fragsize = (uint32_t)(sizeof(float) * VOZ_RATE / 10);
    int pe = 0;
    pa_simple *s = pa_simple_new(NULL, "soma", PA_STREAM_RECORD, NULL,
                                 "escuchar", &spec, NULL, &attr, &pe);
    if (s == NULL) {
        return voz_fail(err, errlen, "no se puede abrir el microfono: %s",
                        pa_strerror(pe));
    }
    const size_t chunk = VOZ_RATE / 10;          /* 100 ms */
    const size_t preroll = 3;                     /* 300 ms antes de hablar */
    size_t cap = (size_t)(max_s * VOZ_RATE) + preroll * chunk + chunk;
    float *buf = (float *)malloc(cap * sizeof(float));
    if (buf == NULL) {
        pa_simple_free(s);
        return voz_fail(err, errlen, "sin memoria para grabar");
    }
    size_t len = 0;
    double floor_sum = 0.0;
    int floor_n = 0;
    int started = 0;
    int silent = 0;
    long waited = 0;
    long max_wait = (long)(max_espera_s * 10.0);
    int failed = 0;
    while (len + chunk <= cap) {
        float *dst = buf + len;
        if (pa_simple_read(s, dst, chunk * sizeof(float), &pe) < 0) {
            failed = 1;
            break;
        }
        double rms = voz_rms(dst, chunk);
        if (floor_n < 3) { /* los primeros 300 ms miden el ruido de fondo */
            floor_sum += rms;
            floor_n++;
        }
        double thr = fmax(0.015, 3.0 * floor_sum / floor_n);
        if (voz_debug()) {
            fprintf(stderr, "voz: rms %.4f umbral %.4f%s\n", rms, thr,
                    started ? "" : " (esperando voz)");
        }
        if (!started) {
            if (rms > thr && floor_n >= 3) {
                started = 1;
                len += chunk;
            } else {
                /* conserva solo los ultimos `preroll` trozos */
                len += chunk;
                if (len > preroll * chunk) {
                    memmove(buf, buf + chunk, (len - chunk) * sizeof(float));
                    len -= chunk;
                }
                if (++waited > max_wait) break;
            }
            continue;
        }
        len += chunk;
        silent = rms > thr ? 0 : silent + 1;
        if (silent >= 8) break;                   /* 0.8 s de silencio */
    }
    pa_simple_free(s);
    if (failed) {
        free(buf);
        return voz_fail(err, errlen, "error al leer el microfono: %s",
                        pa_strerror(pe));
    }
    if (!started) {
        if (voz_debug()) {
            fprintf(stderr, "voz: nadie supero el umbral en %.0f s\n",
                    max_espera_s);
        }
        free(buf);
        return 0;
    }
    if (voz_debug()) {
        fprintf(stderr, "voz: grabados %.1f s\n", (double)len / VOZ_RATE);
    }
    *pcm = buf;
    *n = len;
    return 0;
}

int voz_reproducir(const float *pcm, size_t n, int rate,
                   char *err, size_t errlen)
{
    pa_sample_spec spec = {PA_SAMPLE_FLOAT32LE, (uint32_t)rate, 1};
    int pe = 0;
    pa_simple *s = pa_simple_new(NULL, "soma", PA_STREAM_PLAYBACK, NULL,
                                 "decir", &spec, NULL, NULL, &pe);
    if (s == NULL) {
        return voz_fail(err, errlen, "no se puede abrir el altavoz: %s",
                        pa_strerror(pe));
    }
    int rc = 0;
    if (n > 0 && pa_simple_write(s, pcm, n * sizeof(float), &pe) < 0) rc = -1;
    if (rc == 0 && pa_simple_drain(s, &pe) < 0) rc = -1;
    pa_simple_free(s);
    if (rc != 0) {
        return voz_fail(err, errlen, "error al reproducir: %s", pa_strerror(pe));
    }
    return 0;
}

/* --- Sintesis (espeak-ng) ------------------------------------------------ */

/* libespeak-ng esta instalada sin su paquete -dev: se declaran a mano las
 * pocas funciones que se usan (speak_lib.h, API estable desde espeak 1.4x)
 * y se enlaza con -l:libespeak-ng.so.1. */
typedef struct espeak_EVENT espeak_EVENT;
typedef int (t_espeak_callback)(short *, int, espeak_EVENT *);
int espeak_Initialize(int output, int buflength, const char *path,
                      int options);
void espeak_SetSynthCallback(t_espeak_callback *cb);
int espeak_SetVoiceByName(const char *name);
int espeak_SetParameter(int parameter, int value, int relative);
int espeak_Synth(const void *text, size_t size, unsigned int position,
                 int position_type, unsigned int end_position,
                 unsigned int flags, unsigned int *unique_identifier,
                 void *user_data);
int espeak_Synchronize(void);
#define VOZ_ESPEAK_SYNCHRONOUS 2       /* AUDIO_OUTPUT_SYNCHRONOUS */
#define VOZ_ESPEAK_DONT_EXIT 0x8000    /* espeakINITIALIZE_DONT_EXIT */
#define VOZ_ESPEAK_RATE 1              /* espeakRATE: palabras por minuto */
#define VOZ_ESPEAK_PITCH 3             /* espeakPITCH: tono, 0-100 */
#define VOZ_ESPEAK_POS_CHARACTER 1
#define VOZ_ESPEAK_CHARS_UTF8 1

static int voz_tts_rate = 0;           /* 0: sin iniciar; -1: fallo */
static short *voz_tts_buf = NULL;      /* lo que va sintetizando espeak */
static size_t voz_tts_len = 0, voz_tts_cap = 0;
static int voz_tts_oom = 0;
/* Voz pedida por el programa (bloque persona); vacia/0 = la del entorno.
 * voz_cfg_pendiente: hay que aplicarla antes de la siguiente sintesis. */
static char voz_cfg_nombre[64] = "";
static int voz_cfg_velocidad = 0, voz_cfg_tono = -1;
static int voz_cfg_pendiente = 1;

static int voz_tts_callback(short *wav, int n, espeak_EVENT *events)
{
    (void)events;
    if (wav == NULL || n <= 0) return 0;
    if (voz_tts_len + (size_t)n > voz_tts_cap) {
        size_t cap = voz_tts_cap > 0 ? voz_tts_cap : 16384;
        while (cap < voz_tts_len + (size_t)n) cap *= 2;
        short *grown = (short *)realloc(voz_tts_buf, cap * sizeof(short));
        if (grown == NULL) {
            voz_tts_oom = 1;
            return 1; /* para la sintesis */
        }
        voz_tts_buf = grown;
        voz_tts_cap = cap;
    }
    memcpy(voz_tts_buf + voz_tts_len, wav, (size_t)n * sizeof(short));
    voz_tts_len += (size_t)n;
    return 0;
}

/* espeak-ng se inicia una vez por proceso. */
static void voz_tts_iniciar(void)
{
    if (voz_tts_rate != 0) return;
    int r = espeak_Initialize(VOZ_ESPEAK_SYNCHRONOUS, 0, NULL,
                              VOZ_ESPEAK_DONT_EXIT);
    voz_tts_rate = r > 0 ? r : -1;
    if (r > 0) espeak_SetSynthCallback(voz_tts_callback);
}

int voz_sintetizar(const char *texto, float **pcm, size_t *n, int *rate,
                   char *err, size_t errlen)
{
    *pcm = NULL;
    *n = 0;
    *rate = 0;
    voz_tts_iniciar();
    if (voz_tts_rate > 0 && voz_cfg_pendiente) {
        /* la voz del programa manda; si no hay, la del entorno */
        const char *voz = voz_cfg_nombre[0] != '\0' ? voz_cfg_nombre
                                                    : getenv("SOMA_VOZ");
        if (voz == NULL || voz[0] == '\0') voz = "es";
        if (espeak_SetVoiceByName(voz) != 0) {
            return voz_fail(err, errlen, "espeak-ng no tiene la voz %s", voz);
        }
        /* cambiar de voz devuelve velocidad y tono a los de esa voz */
        const char *vel = getenv("SOMA_VOZ_VELOCIDAD");
        int v = voz_cfg_velocidad > 0 ? voz_cfg_velocidad
              : (vel != NULL ? atoi(vel) : 0);
        if (v > 0) espeak_SetParameter(VOZ_ESPEAK_RATE, v, 0);
        if (voz_cfg_tono >= 0) {
            espeak_SetParameter(VOZ_ESPEAK_PITCH, voz_cfg_tono, 0);
        }
        voz_cfg_pendiente = 0;
    }
    if (voz_tts_rate < 0) {
        return voz_fail(err, errlen, "no se pudo iniciar espeak-ng (voz)");
    }
    voz_tts_len = 0;
    voz_tts_oom = 0;
    size_t tl = strlen(texto);
    if (tl > 0 &&
        (espeak_Synth(texto, tl + 1, 0, VOZ_ESPEAK_POS_CHARACTER, 0,
                      VOZ_ESPEAK_CHARS_UTF8, NULL, NULL) != 0 ||
         espeak_Synchronize() != 0)) {
        return voz_fail(err, errlen, "espeak-ng no pudo sintetizar el texto");
    }
    if (voz_tts_oom) return voz_fail(err, errlen, "sin memoria para la voz");
    float *out = (float *)malloc((voz_tts_len > 0 ? voz_tts_len : 1) *
                                 sizeof(float));
    if (out == NULL) return voz_fail(err, errlen, "sin memoria para la voz");
    for (size_t i = 0; i < voz_tts_len; ++i) out[i] = voz_tts_buf[i] / 32768.0f;
    *pcm = out;
    *n = voz_tts_len;
    *rate = voz_tts_rate;
    return 0;
}

/* --- Whisper -------------------------------------------------------------- */

static struct whisper_context *voz_ctx = NULL;

static void voz_log_silencio(enum ggml_log_level level, const char *text,
                             void *user)
{
    (void)level;
    (void)text;
    (void)user;
}

/* Ruta del modelo: SOMA_WHISPER_MODEL, ../modelos junto al ejecutable, la
 * carpeta modelos del repo en que se compilo o ./modelos. 0 si existe. */
static int voz_ruta_modelo(char *out, size_t cap)
{
    const char *env = getenv("SOMA_WHISPER_MODEL");
    if (env != NULL && env[0] != '\0') {
        snprintf(out, cap, "%s", env);
        return access(out, R_OK) == 0 ? 0 : -1;
    }
    const char *name = "modelos/ggml-small-q5_1.bin";
    char exe[4096];
    ssize_t k = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    if (k > 0) {
        exe[k] = '\0';
        char *slash = strrchr(exe, '/');
        if (slash != NULL) {
            *slash = '\0';
            snprintf(out, cap, "%s/../%s", exe, name);
            if (access(out, R_OK) == 0) return 0;
        }
    }
#ifdef SOMA_MODELOS_DIR
    /* la carpeta del repo donde se compilo (para el soma_sim instalado) */
    snprintf(out, cap, "%s/ggml-small-q5_1.bin", SOMA_MODELOS_DIR);
    if (access(out, R_OK) == 0) return 0;
#endif
    snprintf(out, cap, "%s", name);
    return access(out, R_OK) == 0 ? 0 : -1;
}

int voz_transcribir(const float *pcm, size_t n, char **texto,
                    char *err, size_t errlen)
{
    *texto = NULL;
    /* Sin energia no hay voz: whisper se inventaria «[Musica]» o similar */
    float peak = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float a = fabsf(pcm[i]);
        if (a > peak) peak = a;
    }
    if (voz_debug()) fprintf(stderr, "voz: pico %.4f\n", peak);
    if (peak < 0.003f) {
        if (voz_debug()) fprintf(stderr, "voz: pico < 0.003, sin voz\n");
        *texto = (char *)calloc(1, 1);
        return *texto != NULL ? 0 : voz_fail(err, errlen, "sin memoria");
    }
    if (voz_ctx == NULL) {
        char path[4200];
        if (voz_ruta_modelo(path, sizeof(path)) != 0) {
            return voz_fail(err, errlen, "falta el modelo de voz %s (ver "
                            "make modelos o SOMA_WHISPER_MODEL)", path);
        }
        whisper_log_set(voz_log_silencio, NULL);
        struct whisper_context_params cp = whisper_context_default_params();
        cp.use_gpu = false;
        voz_ctx = whisper_init_from_file_with_params(path, cp);
        if (voz_ctx == NULL) {
            return voz_fail(err, errlen, "no se pudo cargar el modelo %s",
                            path);
        }
    }
    /* whisper necesita al menos 1 s: se rellena con silencio */
    size_t m = n < VOZ_RATE + VOZ_RATE / 10 ? VOZ_RATE + VOZ_RATE / 10 : n;
    float *buf = (float *)calloc(m, sizeof(float));
    if (buf == NULL) return voz_fail(err, errlen, "sin memoria para el audio");
    if (n > 0) memcpy(buf, pcm, n * sizeof(float));

    struct whisper_full_params p =
        whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    const char *lang = getenv("SOMA_VOZ_IDIOMA");
    p.language = (lang != NULL && lang[0] != '\0') ? lang : "es";
    /* Hilos: SOMA_VOZ_HILOS, o todos los nucleos menos uno (hasta 8): los
     * hilos de ggml se esperan entre si y, si compiten con otros programas
     * por todos los nucleos, va mucho mas lento. */
    const char *hilos = getenv("SOMA_VOZ_HILOS");
    long cpus = sysconf(_SC_NPROCESSORS_ONLN);
    long nt = (hilos != NULL && atoi(hilos) > 0) ? atoi(hilos)
            : (cpus > 1 ? cpus - 1 : 1);
    p.n_threads = (int)(nt < 8 ? nt : 8);
    /* Con una frase corta whisper puede entrar en bucle («Hola. Hola. Hola…»)
     * hasta agotar los tokens, y eso es lo que mas tarda: se limita a lo que
     * cabe en esa duracion (unos 8 tokens por segundo hablado) y cada frase
     * se decodifica sin el contexto de la anterior. */
    p.no_context = true;
    p.single_segment = true;
    p.max_tokens = (int)((double)n / VOZ_RATE * 8.0) + 16;
    p.no_timestamps = true;
    p.print_progress = false;
    p.print_realtime = false;
    p.print_special = false;
    p.print_timestamps = false;
    p.translate = false;
    /* El codificador trabaja siempre sobre 30 s (1500 posiciones, 50 por
     * segundo); con una frase corta basta su duracion y un margen de 64
     * posiciones: unas 7 veces mas rapido (small: ~3 s por frase en 4
     * nucleos frente a ~21 s) y algo menos preciso en frases muy cortas.
     * SOMA_VOZ_COMPLETO=1 usa siempre los 30 s. */
    const char *completo = getenv("SOMA_VOZ_COMPLETO");
    int full = completo != NULL && completo[0] != '\0' &&
               strcmp(completo, "0") != 0;
    if (!full && m < (size_t)VOZ_RATE * 28) {
        p.audio_ctx = (int)((double)m / VOZ_RATE * 50.0) + 64;
    }
    int rc = whisper_full(voz_ctx, p, buf, (int)m);
    free(buf);
    if (rc != 0) return voz_fail(err, errlen, "whisper no pudo transcribir");

    size_t cap = 1, len = 0;
    char *out = (char *)malloc(cap);
    if (out == NULL) return voz_fail(err, errlen, "sin memoria");
    out[0] = '\0';
    int segs = whisper_full_n_segments(voz_ctx);
    for (int i = 0; i < segs; ++i) {
        /* lo que whisper cree que no es habla (ruido, musica) no cuenta */
        const char *t = whisper_full_get_segment_text(voz_ctx, i);
        float nsp = whisper_full_get_segment_no_speech_prob(voz_ctx, i);
        if (voz_debug()) {
            fprintf(stderr, "voz: whisper «%s» (no_speech %.2f)\n", t, nsp);
        }
        if (nsp > 0.6f) continue;
        size_t tl = strlen(t);
        char *grown = (char *)realloc(out, len + tl + 1);
        if (grown == NULL) {
            free(out);
            return voz_fail(err, errlen, "sin memoria");
        }
        out = grown;
        memcpy(out + len, t, tl + 1);
        len += tl;
    }
    /* Fuera las anotaciones que whisper aprendio de los subtitulos:
     * «[Musica]», «(risas)», «*aplausos*». */
    size_t w = 0;
    char close = 0;
    for (size_t r = 0; r < len; ++r) {
        char c = out[r];
        if (close != 0) {
            if (c == close) close = 0;
            continue;
        }
        if (c == '[') close = ']';
        else if (c == '(') close = ')';
        else if (c == '*') close = '*';
        else out[w++] = c;
    }
    len = w;
    out[len] = '\0';
    /* sin espacios alrededor */
    size_t a = 0;
    while (out[a] == ' ' || out[a] == '\n') a++;
    while (len > a && (out[len - 1] == ' ' || out[len - 1] == '\n')) len--;
    memmove(out, out + a, len - a);
    out[len - a] = '\0';
    *texto = out;
    return 0;
}

int voz_configurar(const char *voz, int velocidad, int tono,
                   char *err, size_t errlen)
{
    if (voz != NULL && strlen(voz) >= sizeof(voz_cfg_nombre)) {
        return voz_fail(err, errlen, "nombre de voz demasiado largo");
    }
    if (velocidad != 0 && (velocidad < 80 || velocidad > 450)) {
        return voz_fail(err, errlen, "la velocidad va de 80 a 450 palabras "
                        "por minuto");
    }
    if (tono != -1 && (tono < 0 || tono > 100)) {
        return voz_fail(err, errlen, "el tono va de 0 a 100");
    }
    /* una voz que no existe se dice aqui, donde se pide, y no en el
     * primer decir */
    if (voz != NULL && voz[0] != '\0') {
        voz_tts_iniciar();
        if (voz_tts_rate < 0) {
            return voz_fail(err, errlen, "no se pudo iniciar espeak-ng (voz)");
        }
        if (espeak_SetVoiceByName(voz) != 0) {
            return voz_fail(err, errlen, "espeak-ng no tiene la voz %s", voz);
        }
    }
    snprintf(voz_cfg_nombre, sizeof(voz_cfg_nombre), "%s",
             voz != NULL ? voz : "");
    voz_cfg_velocidad = velocidad;
    voz_cfg_tono = tono;
    voz_cfg_pendiente = 1;
    return 0;
}

void voz_cerrar(void)
{
    if (voz_ctx != NULL) {
        whisper_free(voz_ctx);
        voz_ctx = NULL;
    }
    free(voz_tts_buf);
    voz_tts_buf = NULL;
    voz_tts_len = voz_tts_cap = 0;
}
