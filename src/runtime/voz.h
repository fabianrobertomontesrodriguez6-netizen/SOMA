#ifndef SOMA_VOZ_H
#define SOMA_VOZ_H

#include <stddef.h>

/* Voz de Soma, dentro del propio proceso (sin programas externos):
 *   - oir: whisper.cpp (third_party/whisper.cpp) pasa audio a texto.
 *   - hablar: libespeak-ng pasa texto a audio (voz SOMA_VOZ, "es" por
 *     defecto; palabras por minuto en SOMA_VOZ_VELOCIDAD).
 *   - audio: el microfono y el altavoz van por PulseAudio/PipeWire
 *     (libpulse-simple); los ficheros, en WAV.
 * El audio es siempre mono, float en [-1, 1], a VOZ_RATE muestras por
 * segundo. Las funciones devuelven 0 si todo va bien y -1 con el motivo
 * en `err` (texto en español). */

#define VOZ_RATE 16000

/* Lee un WAV (PCM de 16 bits o float de 32, cualquier frecuencia y numero
 * de canales) y lo deja mono a VOZ_RATE. *pcm es de malloc. */
int voz_leer_wav(const char *path, float **pcm, size_t *n,
                 char *err, size_t errlen);

/* Escribe un WAV mono de 16 bits a `rate` muestras por segundo. */
int voz_escribir_wav(const char *path, const float *pcm, size_t n, int rate,
                     char *err, size_t errlen);

/* Graba del microfono hasta que la persona deja de hablar: espera a que
 * empiece (hasta max_espera_s) y corta tras 0.8 s de silencio o max_s. Si
 * nadie habla devuelve 0 con *n == 0. *pcm es de malloc. */
int voz_grabar(double max_espera_s, double max_s, float **pcm, size_t *n,
               char *err, size_t errlen);

/* Reproduce audio mono a `rate` por el altavoz y espera a que acabe. */
int voz_reproducir(const float *pcm, size_t n, int rate,
                   char *err, size_t errlen);

/* Texto dicho en `pcm` (VOZ_RATE, mono). Carga el modelo la primera vez:
 * SOMA_WHISPER_MODEL o modelos/ggml-small-q5_1.bin junto al ejecutable
 * (../modelos), en el repo donde se compilo o en el directorio actual. Idioma: SOMA_VOZ_IDIOMA (es);
 * hilos: SOMA_VOZ_HILOS; SOMA_VOZ_COMPLETO=1, mas preciso y ~7x mas lento.
 * *texto es de malloc, sin espacios alrededor; "" si no se entendio nada. */
int voz_transcribir(const float *pcm, size_t n, char **texto,
                    char *err, size_t errlen);

/* Audio de `texto` dicho por espeak-ng: mono a *rate (22050 en espeak-ng).
 * *pcm es de malloc; texto vacio da *n == 0. */
int voz_sintetizar(const char *texto, float **pcm, size_t *n, int *rate,
                   char *err, size_t errlen);

/* Voz con la que habla voz_sintetizar a partir de ahora (bloque persona):
 * nombre de voz de espeak-ng (NULL o "" = SOMA_VOZ o "es"), velocidad en
 * palabras por minuto (0 = SOMA_VOZ_VELOCIDAD o la de la voz; si no, 80-450)
 * y tono 0-100 (-1 = el de la voz). Comprueba ya que espeak-ng tenga esa
 * voz; se aplica en la siguiente sintesis. */
int voz_configurar(const char *voz, int velocidad, int tono,
                   char *err, size_t errlen);

/* Libera el modelo cargado (opcional: al salir del proceso da igual). */
void voz_cerrar(void);

#endif
