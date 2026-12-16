#ifndef SOMA_LEXICON_H
#define SOMA_LEXICON_H

#include <stddef.h>

/* Lexico espanol para relacionar palabras: lemas (llamo ~ llama, pero libro
 * y libre son palabras distintas) y sinonimos (coche ~ automovil).
 *
 * Los datos estan en extensions/ y los genera tools/build_lexico.py. Se
 * buscan en SOMA_LEXICO_DIR, en ../extensions junto al ejecutable y en
 * ./extensions. Si faltan, se comparan solo plurales y terminaciones.
 *
 * lexico_es.bin: "SOMALEX1", numero de arcos, estado inicial y arcos, todo
 * en uint32 little-endian. Arco = byte | ultimo<<8 | final<<9 | destino<<10.
 * Reconoce entradas `forma 0x01 clase quitar final`: clase N (nominal) o V
 * (verbal); el lema es la forma sin sus (quitar-'A') ultimas letras mas
 * `final`. */

#define LEX_QUERY_WORDS 32

typedef struct Lexicon Lexicon;
typedef struct LexQuery LexQuery;

/* Byte que forma parte de una palabra en la salida de lex_normalize. */
int lex_is_word_byte(unsigned char c);
/* Minusculas en ASCII y en las letras latinas U+00C0..U+00DE, en el sitio. */
void lex_lowercase(char *text);
/* Copia para comparar palabras: minusculas sin tildes (la enye pasa a n,
 * como en el indice FTS5) y un espacio por signo. malloc, o NULL. */
char *lex_normalize(const char *text);
/* Siguiente palabra de un texto normalizado desde *p; 0 si no quedan. */
int lex_next_word(const char **p, const char **word, size_t *len);

/* Nunca es NULL salvo falta de memoria: sin datos queda vacio. */
Lexicon *lex_open(void);
void lex_close(Lexicon *lex);
/* 1 si se cargo el automata de formas. */
int lex_has_forms(const Lexicon *lex);

/* Analiza una consulta: sus palabras con contenido o, si no tiene ninguna
 * ("quien soy"), todas. NULL si falta memoria. `lex` debe vivir mas. */
LexQuery *lex_query_new(const Lexicon *lex, const char *text);
void lex_query_free(LexQuery *query);
size_t lex_query_size(const LexQuery *query);
/* Compara una palabra normalizada con cada una de la consulta, sube a su
 * parecido los `best` menores y devuelve el mayor parecido:
 * 1 igual, 0.9 misma palabra en otra forma, 0.7 raiz aparente de palabras
 * desconocidas, 0.6 sinonimos, 0 sin relacion. `best` puede ser NULL. */
double lex_query_match(const LexQuery *query, const char *word, size_t len,
                       double best[LEX_QUERY_WORDS]);

#endif
