#define _POSIX_C_SOURCE 200809L
#include "lexicon.h"

#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define LEX_MAX_WORD 64
#define LEX_MAX_READINGS 12
#define LEX_MAX_FILE ((long)64 << 20)

struct Lexicon {
    uint32_t *arcs;     /* NULL si no hay automata */
    uint32_t n_arcs;
    uint32_t root;
    char *synonyms;     /* lineas "lema sin sin" ordenadas por lema */
    size_t synonyms_len;
    char *extra;        /* grupos normalizados, uno por linea */
};

typedef struct {
    char lemma[LEX_MAX_WORD];
    size_t len;
    char kind;          /* 'N' o 'V' */
} Reading;

typedef struct {
    const char *s;
    size_t len;
    Reading readings[LEX_MAX_READINGS];
    int n_readings;     /* 0: palabra desconocida */
    int nominal;        /* alguna lectura es nominal */
} Analysis;

typedef struct {
    const char *s;      /* dentro de los datos del lexico */
    size_t len;
    char kind;
} Synonym;

typedef struct {
    Analysis a;
    Synonym *synonyms;
    size_t n_synonyms;
    size_t cap_synonyms;
} QueryWord;

struct LexQuery {
    const Lexicon *lex;
    char *text;
    size_t n;
    QueryWord words[LEX_QUERY_WORDS];
};

/* --- Texto ------------------------------------------------------------- */

int lex_is_word_byte(unsigned char c)
{
    return isalnum(c) || c >= 0x80;
}

/* Minusculas en ASCII y en las letras latinas con tilde, dieresis o ene
 * (U+00C0..U+00DE, dos bytes en UTF-8); el resto queda igual. */
void lex_lowercase(char *text)
{
    for (unsigned char *p = (unsigned char *)text; *p != '\0'; ++p) {
        if (*p >= 'A' && *p <= 'Z') {
            *p = (unsigned char)(*p + 32);
        } else if (*p == 0xC3 && p[1] >= 0x80 && p[1] <= 0x9E &&
                   p[1] != 0x97) { /* 0x97 es el signo de multiplicar */
            p[1] = (unsigned char)(p[1] + 0x20);
            ++p;
        }
    }
}

/* Copia de `text` para comparar palabras: minusculas, sin tildes ni
 * dieresis (la enye pasa a n, como en el indice FTS5) y con un espacio por
 * cada signo, incluidos los de fuera de ASCII. Fuera del latin basico las
 * letras quedan como estan. Memoria de malloc, o NULL. */
char *lex_normalize(const char *text)
{
    /* U+00C0..U+00DF; U+00E0..U+00FF son sus minusculas. '.' = se copia. */
    static const char base[33] = "aaaaaa.ceeeeiiii.nooooo .uuuuy..";
    static const unsigned char latin_words[] = { /* U+0080..U+00BF */
        0xAA, 0xB2, 0xB3, 0xB5, 0xB9, 0xBA, 0xBC, 0xBD, 0xBE, 0
    };
    char *out = (char *)malloc(strlen(text) + 1);
    if (out == NULL) return NULL;
    size_t n = 0;
    const unsigned char *p = (const unsigned char *)text;
    while (*p != '\0') {
        unsigned char c = *p;
        unsigned char next = p[1];
        if (c < 0x80) {
            out[n++] = isalnum(c) ? (char)tolower(c) : ' ';
            p++;
        } else if (c == 0xC2 && (next & 0xC0) == 0x80) {
            if (strchr((const char *)latin_words, next) != NULL) {
                out[n++] = (char)c;
                out[n++] = (char)next;
            } else {
                out[n++] = ' ';
            }
            p += 2;
        } else if (c == 0xC3 && (next & 0xC0) == 0x80) {
            char plain = base[next & 0x1F];
            if (next == 0xBF) plain = 'y'; /* y con dieresis */
            if (plain == '.') {
                out[n++] = (char)c;
                /* 0x9F es la eszett, sin mayuscula en este bloque. */
                out[n++] = (char)(next < 0x9F ? next + 0x20 : next);
            } else {
                out[n++] = plain;
            }
            p += 2;
        } else if ((c == 0xCC && (next & 0xC0) == 0x80) ||
                   (c == 0xCD && next >= 0x80 && next <= 0xAF)) {
            p += 2; /* tilde suelta (texto descompuesto): no separa */
        } else if ((c == 0xE2 && next >= 0x80 && next <= 0xAF) ||
                   (c == 0xE3 && next == 0x80) ||
                   (c == 0xF0 && next == 0x9F)) {
            out[n++] = ' '; /* comillas, rayas, simbolos y emojis */
            p++;
            while ((*p & 0xC0) == 0x80) p++;
        } else {
            out[n++] = (char)c;
            p++;
        }
    }
    out[n] = '\0';
    return out;
}

int lex_next_word(const char **p, const char **word, size_t *len)
{
    while (**p != '\0' && !lex_is_word_byte((unsigned char)**p)) ++*p;
    *word = *p;
    while (lex_is_word_byte((unsigned char)**p)) ++*p;
    *len = (size_t)(*p - *word);
    return *len > 0;
}

/* --- Carga ------------------------------------------------------------- */

static char *lex_read_file(const char *dir, const char *name, size_t *out_len)
{
    char path[4096];
    int w = snprintf(path, sizeof(path), "%s/%s", dir, name);
    if (w < 0 || (size_t)w >= sizeof(path)) return NULL;
    FILE *f = fopen(path, "rb");
    if (f == NULL) return NULL;
    char *data = NULL;
    long size = -1;
    if (fseek(f, 0, SEEK_END) == 0) size = ftell(f);
    if (size >= 0 && size <= LEX_MAX_FILE && fseek(f, 0, SEEK_SET) == 0) {
        data = (char *)malloc((size_t)size + 1);
        if (data != NULL && fread(data, 1, (size_t)size, f) != (size_t)size) {
            free(data);
            data = NULL;
        }
    }
    fclose(f);
    if (data == NULL) return NULL;
    data[size] = '\0';
    *out_len = (size_t)size;
    return data;
}

static uint32_t lex_u32(const unsigned char *p)
{
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 |
           (uint32_t)p[3] << 24;
}

static void lex_load_forms(Lexicon *lex, const char *dir)
{
    size_t len = 0;
    char *data = lex_read_file(dir, "lexico_es.bin", &len);
    if (data == NULL) return;
    const unsigned char *p = (const unsigned char *)data;
    if (len >= 16 && memcmp(p, "SOMALEX1", 8) == 0) {
        uint32_t n = lex_u32(p + 8);
        uint32_t root = lex_u32(p + 12);
        if (n > 0 && root < n && (len - 16) / 4 == n && len % 4 == 0) {
            lex->arcs = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
            if (lex->arcs != NULL) {
                /* Cada arco apunta siempre hacia atras: no hay ciclos. */
                uint32_t i = 0;
                for (; i < n; ++i) {
                    lex->arcs[i] = lex_u32(p + 16 + (size_t)i * 4);
                    if (i > 0 && lex->arcs[i] >> 10 >= i) break;
                }
                lex->n_arcs = n;
                lex->root = root;
                if (i < n) {
                    free(lex->arcs);
                    lex->arcs = NULL;
                }
            }
        }
    }
    if (lex->arcs == NULL) {
        fprintf(stderr, "lexico: %s/lexico_es.bin no es valido\n", dir);
    }
    free(data);
}

/* Grupos escritos a mano: sin comentarios y con cada linea normalizada. */
static char *lex_load_extra(const char *dir)
{
    size_t len = 0;
    char *data = lex_read_file(dir, "sinonimos_extra_es.txt", &len);
    if (data == NULL) return NULL;
    char *out = (char *)malloc(len + 2);
    size_t n = 0;
    char *line = data;
    while (out != NULL && line != NULL) {
        char *end = strchr(line, '\n');
        if (end != NULL) *end = '\0';
        char *comment = strchr(line, '#');
        if (comment != NULL) *comment = '\0';
        char *norm = lex_normalize(line);
        if (norm == NULL) break;
        size_t nl = strlen(norm); /* nunca mas larga que la original */
        memcpy(out + n, norm, nl);
        n += nl;
        out[n++] = '\n';
        free(norm);
        line = (end != NULL) ? end + 1 : NULL;
    }
    if (out != NULL) out[n] = '\0';
    free(data);
    return out;
}

static int lex_load_dir(Lexicon *lex, const char *dir)
{
    lex_load_forms(lex, dir);
    if (lex->arcs == NULL) return 0;
    lex->synonyms = lex_read_file(dir, "sinonimos_es.txt",
                                  &lex->synonyms_len);
    lex->extra = lex_load_extra(dir);
    return 1;
}

Lexicon *lex_open(void)
{
    Lexicon *lex = (Lexicon *)calloc(1, sizeof(Lexicon));
    if (lex == NULL) return NULL;
    const char *env = getenv("SOMA_LEXICO_DIR");
    if (env != NULL && *env != '\0') {
        lex_load_dir(lex, env); /* explicito: sin rutas de reserva */
        return lex;
    }
    char exe[2048];
    ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    if (n > 0) {
        exe[n] = '\0';
        char *slash = strrchr(exe, '/');
        if (slash != NULL) {
            *slash = '\0';
            char dir[2100];
            snprintf(dir, sizeof(dir), "%s/../extensions", exe);
            if (lex_load_dir(lex, dir)) return lex;
        }
    }
    lex_load_dir(lex, "extensions");
    return lex;
}

void lex_close(Lexicon *lex)
{
    if (lex == NULL) return;
    free(lex->arcs);
    free(lex->synonyms);
    free(lex->extra);
    free(lex);
}

int lex_has_forms(const Lexicon *lex)
{
    return lex != NULL && lex->arcs != NULL;
}

/* --- Lemas ------------------------------------------------------------- */

/* Arco de `state` con ese byte, o 0. El 0 no se usa en los datos. */
static uint32_t lex_arc(const Lexicon *lex, uint32_t state, unsigned char byte)
{
    if (state == 0) return 0;
    for (uint32_t i = state; i < lex->n_arcs; ++i) {
        uint32_t arc = lex->arcs[i];
        if ((arc & 0xFF) == byte) return arc;
        if (arc & 0x100) break;
    }
    return 0;
}

static void lex_add_reading(Analysis *a, const char *word, size_t len,
                            const char *code, size_t code_len)
{
    if (code_len < 2 || a->n_readings >= LEX_MAX_READINGS) return;
    int strip = code[1] - 'A';
    if (strip < 0 || (size_t)strip > len) return;
    size_t keep = len - (size_t)strip;
    size_t total = keep + code_len - 2;
    if (total == 0 || total >= LEX_MAX_WORD) return;
    Reading *r = &a->readings[a->n_readings++];
    memcpy(r->lemma, word, keep);
    memcpy(r->lemma + keep, code + 2, code_len - 2);
    r->lemma[total] = '\0';
    r->len = total;
    r->kind = code[0];
    if (r->kind == 'N') a->nominal = 1;
}

/* Recorre todas las continuaciones de un estado: cada una es una lectura.
 * `budget` acota los pasos si los datos estan danados. */
static void lex_collect(const Lexicon *lex, uint32_t state, const char *word,
                        size_t len, char *code, size_t depth, int *budget,
                        Analysis *a)
{
    if (state == 0 || depth >= LEX_MAX_WORD) return;
    for (uint32_t i = state; i < lex->n_arcs && --*budget > 0; ++i) {
        uint32_t arc = lex->arcs[i];
        code[depth] = (char)(arc & 0xFF);
        if (arc & 0x200) lex_add_reading(a, word, len, code, depth + 1);
        if (a->n_readings >= LEX_MAX_READINGS) return;
        lex_collect(lex, arc >> 10, word, len, code, depth + 1, budget, a);
        if (arc & 0x100) break;
    }
}

static void lex_lookup(const Lexicon *lex, const char *word, size_t len,
                       Analysis *a)
{
    a->n_readings = 0;
    a->nominal = 0;
    if (!lex_has_forms(lex) || len >= LEX_MAX_WORD) return;
    uint32_t state = lex->root;
    for (size_t i = 0; i < len; ++i) {
        state = lex_arc(lex, state, (unsigned char)word[i]) >> 10;
        if (state == 0) return;
    }
    state = lex_arc(lex, state, 0x01) >> 10;
    char code[LEX_MAX_WORD];
    int budget = 2000;
    lex_collect(lex, state, word, len, code, 0, &budget, a);
}

/* Diminutivo de un nombre conocido: gatita, cochecito, panecito. */
static void lex_lookup_diminutive(const Lexicon *lex, const char *word,
                                  size_t len, Analysis *a)
{
    size_t plural = (len > 0 && word[len - 1] == 's') ? 1 : 0;
    if (len >= LEX_MAX_WORD || len < 6 + plural) return;
    const char *end = word + len - plural; /* tras la o/a final */
    if (end[-3] != 'i' || end[-2] != 't' ||
        (end[-1] != 'o' && end[-1] != 'a')) {
        return;
    }
    char base[LEX_MAX_WORD];
    size_t stem = (size_t)(end - 3 - word);
    memcpy(base, word, stem);
    base[stem] = end[-1];
    lex_lookup(lex, base, stem + 1, a);               /* perr-ito */
    if (!a->nominal && base[stem - 1] == 'c') {
        lex_lookup(lex, base, stem - 1, a);           /* coche-cito */
        if (!a->nominal && stem > 4 && base[stem - 2] == 'e') {
            lex_lookup(lex, base, stem - 2, a);       /* pan-ecito */
        }
    }
    int kept = 0;
    for (int r = 0; r < a->n_readings; ++r) {
        if (a->readings[r].kind == 'N') a->readings[kept++] = a->readings[r];
    }
    a->n_readings = kept;
}

/* Lemas de una palabra. A las desconocidas se les busca el diminutivo y se
 * les quitan hasta dos pronombres pegados (cuentame, comprartelo) si lo que
 * queda es un verbo. */
static void lex_analyze(const Lexicon *lex, const char *word, size_t len,
                        Analysis *a)
{
    static const char *const clitics[] = {
        "nos", "los", "las", "les", "me", "te", "se", "lo", "la", "le", "os"
    };
    a->s = word;
    a->len = len;
    lex_lookup(lex, word, len, a);
    if (a->n_readings == 0) lex_lookup_diminutive(lex, word, len, a);
    size_t rest = len;
    for (int cut = 0; cut < 2 && a->n_readings == 0; ++cut) {
        size_t i = 0;
        size_t n = sizeof(clitics) / sizeof(clitics[0]);
        for (; i < n; ++i) {
            size_t cl = strlen(clitics[i]);
            if (rest >= cl + 2 &&
                memcmp(word + rest - cl, clitics[i], cl) == 0) {
                rest -= cl;
                break;
            }
        }
        if (i == n) return;
        lex_lookup(lex, word, rest, a);
        int kept = 0;
        for (int r = 0; r < a->n_readings; ++r) {
            if (a->readings[r].kind == 'V') a->readings[kept++] = a->readings[r];
        }
        a->n_readings = kept;
        a->nominal = 0;
    }
}

/* --- Sinonimos --------------------------------------------------------- */

static int lex_push_synonym(QueryWord *q, const char *s, size_t len, char kind)
{
    if (q->n_synonyms == q->cap_synonyms) {
        size_t cap = (q->cap_synonyms == 0) ? 32 : q->cap_synonyms * 2;
        Synonym *grown = (Synonym *)realloc(q->synonyms,
                                            cap * sizeof(Synonym));
        if (grown == NULL) return -1;
        q->synonyms = grown;
        q->cap_synonyms = cap;
    }
    q->synonyms[q->n_synonyms].s = s;
    q->synonyms[q->n_synonyms].len = len;
    q->synonyms[q->n_synonyms].kind = kind;
    q->n_synonyms++;
    return 0;
}

/* Siguiente palabra de una linea acabada en '\n' o '\0'. */
static int lex_line_word(const char **p, const char **word, size_t *len)
{
    while (**p == ' ') ++*p;
    *word = *p;
    while (**p != ' ' && **p != '\n' && **p != '\0') ++*p;
    *len = (size_t)(*p - *word);
    return *len > 0;
}

/* Linea del tesauro que empieza por el lema (busqueda binaria), o NULL. */
static const char *lex_synonym_line(const Lexicon *lex, const Reading *r)
{
    size_t lo = 0;
    size_t hi = lex->synonyms_len;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        while (mid > lo && lex->synonyms[mid - 1] != '\n') mid--;
        const char *line = lex->synonyms + mid;
        const char *p = line;
        const char *head;
        size_t len;
        lex_line_word(&p, &head, &len);
        size_t common = len < r->len ? len : r->len;
        int cmp = memcmp(r->lemma, head, common);
        if (cmp == 0) cmp = (r->len > len) - (r->len < len);
        if (cmp == 0) return p;
        if (cmp < 0) {
            hi = mid;
        } else {
            const char *end = strchr(p, '\n');
            if (end == NULL) return NULL;
            lo = (size_t)(end - lex->synonyms) + 1;
        }
    }
    return NULL;
}

/* La palabra tal cual o uno de sus lemas. */
static int lex_names(const Analysis *a, const char *word, size_t len)
{
    if (a->len == len && memcmp(a->s, word, len) == 0) return 1;
    for (int i = 0; i < a->n_readings; ++i) {
        const Reading *r = &a->readings[i];
        if (a->nominal && r->kind != 'N') continue;
        if (r->len == len && memcmp(r->lemma, word, len) == 0) return 1;
    }
    return 0;
}

static int lex_find_synonyms(const Lexicon *lex, QueryWord *q)
{
    const char *word;
    size_t len;
    for (int i = 0; lex->synonyms != NULL && i < q->a.n_readings; ++i) {
        const Reading *r = &q->a.readings[i];
        const char *p = lex_synonym_line(lex, r);
        while (p != NULL && lex_line_word(&p, &word, &len)) {
            if (lex_push_synonym(q, word, len, r->kind) != 0) return -1;
        }
    }
    for (const char *line = lex->extra; line != NULL && *line != '\0';) {
        const char *p = line;
        int member = 0;
        while (!member && lex_line_word(&p, &word, &len)) {
            member = lex_names(&q->a, word, len);
        }
        p = line;
        while (member && lex_line_word(&p, &word, &len)) {
            /* 0: la lista propia puede mezclar nombres, verbos y palabras
             * que no estan en el diccionario. */
            if (lex_push_synonym(q, word, len, 0) != 0) return -1;
        }
        line = strchr(line, '\n');
        if (line != NULL) line++;
    }
    return 0;
}

/* --- Consulta ---------------------------------------------------------- */

/* Palabras tan comunes que compartirlas no relaciona dos frases: articulos,
 * pronombres, preposiciones, interrogativos, auxiliares. */
static int lex_is_stopword(const char *word, size_t len)
{
    static const char list[] =
        " a al algo alguien algun alguna algunas alguno algunos ante aquel"
        " aquella aquellas aquello aquellos aqui asi aun aunque cada como con"
        " contra cual cuales cualquier cuando cuanta cuantas cuanto cuantos"
        " de del desde donde durante e el ella ellas ello ellos en entre era"
        " eran eras eres es esa esas ese eso esos esta estaba estaban estan"
        " estar estas este esto estos estoy fue fueron fui ha habia hace"
        " hacia han has hasta hay he la las le les lo los mas me mi mia mias"
        " mio mios mis mucha muchas mucho muchos muy nada ni no nos nosotros"
        " nuestra nuestras nuestro nuestros o os otra otras otro otros para"
        " pero poco por porque pues que quien quienes se sea ser si sido sin"
        " sobre solo somos son soy su sus suya suyo tal tambien tampoco tan"
        " tanto te tengo ti tiene tienen tienes toda todas todo todos tu tus"
        " tuya tuyo u un una unas uno unos usted ustedes va y ya yo ";
    char key[16];
    if (len + 3 > sizeof(key)) return 0;
    key[0] = ' ';
    memcpy(key + 1, word, len);
    key[len + 1] = ' ';
    key[len + 2] = '\0';
    return strstr(list, key) != NULL;
}

LexQuery *lex_query_new(const Lexicon *lex, const char *text)
{
    LexQuery *q = (LexQuery *)calloc(1, sizeof(LexQuery));
    if (q == NULL) return NULL;
    q->lex = lex;
    q->text = lex_normalize(text);
    if (q->text == NULL) {
        free(q);
        return NULL;
    }
    for (int common = 0; common <= 1 && q->n == 0; ++common) {
        const char *p = q->text;
        const char *word;
        size_t len;
        while (q->n < LEX_QUERY_WORDS && lex_next_word(&p, &word, &len)) {
            if (!common && lex_is_stopword(word, len)) continue;
            size_t i = 0;
            while (i < q->n && (q->words[i].a.len != len ||
                                memcmp(q->words[i].a.s, word, len) != 0)) {
                i++;
            }
            if (i < q->n) continue;
            lex_analyze(lex, word, len, &q->words[q->n].a);
            /* Una palabra comun no busca sinonimos: solo a si misma. */
            if (!common && lex_find_synonyms(lex, &q->words[q->n]) != 0) {
                q->n++;
                lex_query_free(q);
                return NULL;
            }
            q->n++;
        }
    }
    return q;
}

void lex_query_free(LexQuery *query)
{
    if (query == NULL) return;
    for (size_t i = 0; i < query->n; ++i) free(query->words[i].synonyms);
    free(query->text);
    free(query);
}

size_t lex_query_size(const LexQuery *query)
{
    return query->n;
}

static int lex_has_digit(const Analysis *a)
{
    for (size_t i = 0; i < a->len; ++i) {
        if (isdigit((unsigned char)a->s[i])) return 1;
    }
    return 0;
}

/* Parecido por la forma, para palabras que no estan en el diccionario:
 * plurales y, con `stems`, 4 letras comunes y terminaciones de hasta 2. */
static double lex_match_shape(const Analysis *a, const Analysis *b, int stems)
{
    if (a->len > b->len) {
        const Analysis *t = a;
        a = b;
        b = t;
    }
    size_t common = 0;
    size_t letters = 0;
    while (common < a->len && a->s[common] == b->s[common]) {
        if (((unsigned char)a->s[common] & 0xC0) != 0x80) letters++;
        common++;
    }
    size_t rest = b->len - common;
    if (letters >= 3 && common == a->len && b->s[b->len - 1] == 's' &&
        (rest == 1 || (rest == 2 && b->s[common] == 'e'))) {
        return 0.9;
    }
    return (stems && letters >= 4 && rest <= 2) ? 0.7 : 0.0;
}

static double lex_match(const QueryWord *q, const Analysis *d)
{
    const Analysis *a = &q->a;
    if (a->len == d->len && memcmp(a->s, d->s, a->len) == 0) return 1.0;
    if (lex_has_digit(a) || lex_has_digit(d)) return 0.0;
    double own = 0.0;
    for (size_t j = 0; own == 0.0 && j < q->n_synonyms; ++j) {
        const Synonym *s = &q->synonyms[j];
        if (s->kind == 0 && lex_names(d, s->s, s->len)) own = 0.6;
    }
    if (a->n_readings == 0 || d->n_readings == 0) {
        double shape = lex_match_shape(a, d, a->n_readings == d->n_readings);
        return shape > own ? shape : own;
    }
    /* Si las dos pueden ser nombres, solo cuentan como nombres: libro y
     * libre coinciden en el verbo librar, pero nadie se refiere a el. Si
     * una solo es verbo, si: trabajo ~ trabajas. */
    int only_nominal = a->nominal && d->nominal;
    double best = own;
    for (int i = 0; i < d->n_readings; ++i) {
        const Reading *rd = &d->readings[i];
        if (only_nominal && rd->kind != 'N') continue;
        for (int j = 0; j < a->n_readings; ++j) {
            const Reading *ra = &a->readings[j];
            if (only_nominal && ra->kind != 'N') continue;
            if (ra->len == rd->len &&
                memcmp(ra->lemma, rd->lemma, ra->len) == 0) {
                return 0.9;
            }
        }
        for (size_t j = 0; best == 0.0 && j < q->n_synonyms; ++j) {
            const Synonym *s = &q->synonyms[j];
            if (s->len != rd->len || s->s[0] != rd->lemma[0]) continue;
            if (s->kind != rd->kind) continue;
            if (memcmp(s->s, rd->lemma, s->len) == 0) best = 0.6;
        }
    }
    return best;
}

double lex_query_match(const LexQuery *query, const char *word, size_t len,
                       double best[LEX_QUERY_WORDS])
{
    Analysis d;
    double top = 0.0;
    lex_analyze(query->lex, word, len, &d);
    for (size_t i = 0; i < query->n; ++i) {
        double m = lex_match(&query->words[i], &d);
        if (best != NULL && m > best[i]) best[i] = m;
        if (m > top) top = m;
    }
    return top;
}
