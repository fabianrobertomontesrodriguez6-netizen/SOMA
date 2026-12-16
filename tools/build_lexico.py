#!/usr/bin/env python3
"""Genera el lexico espanol que usa `recuperar_similar`.

    python3 tools/build_lexico.py [--hunspell DIR] [--mythes FICHERO]

Entrada (paquetes hunspell-es y mythes-es, o los ficheros de
https://github.com/LibreOffice/dictionaries/tree/master/es):
  es_ES.dic, es_ES.aff   palabras y reglas de flexion
  th_es_*_v2.dat         tesauro

Salida, en extensions/ (licencias en extensions/LEXICO.md):
  lexico_es.bin      automata minimo forma -> lema (formato en lexicon.h)
  sinonimos_es.txt   una linea por lema: lema y sus sinonimos, ordenadas

`sinonimos_extra_es.txt` se edita a mano y no pasa por aqui.
"""
import argparse
import collections
import re
import struct
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "extensions"

VERBAL = set("REIXD")       # conjugacion y participios
NOMINAL = set("SGNUH")      # numero, genero, diminutivos y aumentativos
DERIVED = set("ABCFJKLMOPQT")  # compra -> comprador, feliz -> felicidad...

# Verbos que el diccionario trae como formas sueltas, sin decir de cual son.
IRREGULAR = {
    "jugar": "jugar juego juegas juega jugamos jugais juegan jugue jugaste "
             "jugo jugasteis jugaron jugaba jugabas jugabamos jugaban jugare "
             "jugaras jugara jugaremos jugaran jugaria jugarias jugariamos "
             "jugarian juegue juegues juguemos jueguen jugando jugado jugase",
    "poder": "poder puedo puedes puede podemos podeis pueden pude pudiste "
             "pudo pudimos pudieron podia podias podiamos podian podre podras "
             "podra podremos podran podria podrias podriamos podrian pueda "
             "puedas podamos puedan pudiera pudieras pudieran pudiese "
             "pudiendo podido",
    "andar": "andar ando andas anda andamos andais andan anduve anduviste "
             "anduvo anduvimos anduvieron andaba andabas andaban andare "
             "andara andaria ande andes anden anduviera andando andado",
    "dar": "dar doy das da damos dais dan di diste dio dimos dieron daba "
           "dabas daban dare daras dara daremos daran daria darian des den "
           "diera dieran dando dado",
    "ir": "ir voy vas va vamos vais van iba ibas ibamos iban ire iras ira "
          "iremos iran iria irias irian vaya vayas vayamos vayan yendo ido "
          "fui fuiste fue fuimos fueron fuera fueran",
    "hacer": "hice hiciste hizo hicimos hicieron hiciera hicieran haz",
}

# Las que si lo son, aunque el diccionario no les de plural.
KEEP_NOUN = {"juego"}

# Femeninos de las reglas que en realidad son otra palabra.
NOT_FEMININE = {("sala", "sal"), ("partida", "partido"), ("bota", "boto"),
                ("ora", "oro"), ("revista", "revisto"), ("tanga", "tango"),
                ("auditoria", "auditorio"), ("salva", "salvo"),
                ("montera", "montero")}

# Verbos tan generales que sus sinonimos solo anaden ruido.
TOO_GENERAL = set("ser estar haber tener hacer ir dar poner poder decir "
                  "cosa bien mal bueno malo".split())
# Parte minima de sinonimos que dos palabras deben compartir para serlo: el
# tesauro mezcla acepciones (llamar ~ gustar, por "apetecer").
MIN_OVERLAP = 0.2


def norm(word):
    """Como vm_normalize_words: minusculas sin tildes; None si no es ASCII."""
    text = "".join(c for c in unicodedata.normalize("NFD", word.lower())
                   if not unicodedata.combining(c))
    return text if re.fullmatch(r"[a-z]+", text) else None


def read_affixes(path):
    """(reglas de sufijo, reglas de prefijo) por letra."""
    rules = collections.defaultdict(list)
    prefixes = collections.defaultdict(list)
    for line in path.read_text(encoding="utf-8").splitlines():
        p = line.split()
        if len(p) < 4 or p[0] not in ("SFX", "PFX") or (p[2] in "YN" and p[3].isdigit()):
            continue
        strip = "" if p[2] == "0" else p[2]
        add, _, flags = p[3].partition("/")
        add = "" if add == "0" else add
        cond = p[4] if len(p) > 4 else "."
        if p[0] == "PFX":
            prefixes[p[1]].append((add, re.compile(cond)))
            continue
        cond = re.compile("(?:" + cond + ")$")
        rules[p[1]].append((strip, add, flags, cond))
    return rules, prefixes


def expand(word, flags, rules):
    """(forma, regla, base): base es el derivado del que sale la forma."""
    for flag in flags:
        for strip, add, more, cond in rules.get(flag, ()):
            if word.endswith(strip) and cond.search(word):
                form = word[:len(word) - len(strip)] + add
                yield form, flag, form
                for f2, _, _ in expand(form, more, rules):
                    yield f2, flag, form


def read_forms(directory):
    """{(forma, clase, lema)}; clase N (nominal) o V (verbal)."""
    rules, prefixes = read_affixes(directory / "es_ES.aff")
    wanted = VERBAL | NOMINAL | DERIVED
    out = set()
    bare = set()
    lines = (directory / "es_ES.dic").read_text(encoding="utf-8").splitlines()
    for line in lines[1:]:
        if not line.strip():
            continue
        word, _, flags = line.split()[0].partition("/")
        lemma = norm(word)
        if lemma is None:
            continue
        kind = "V" if VERBAL & set(flags) else "N"
        found = {(word, kind, word)}
        for form, flag, base in expand(word, [f for f in flags if f in wanted],
                                 rules):
            found.add((form, "V" if flag in VERBAL else "N", word))
            if flag in DERIVED:  # celebraciones es tambien de celebracion
                found.add((form, "N", base))
        if not flags:
            bare.add(lemma)
        for before in [""] + [add for f in flags
                              for add, cond in prefixes.get(f, ())
                              if cond.match(word)]:
            for form, kind, base in found:
                form = norm(before + form)
                if form is not None:
                    out.add((form, kind, norm(before + base)))
    for lemma, forms in IRREGULAR.items():
        out.update((form, "V", lemma) for form in forms.split())
    # Una forma verbal suelta no es ademas un nombre (juegas, hice, traer).
    inflected = {f for f, kind, _ in out if kind == "V"}
    named = {f for f, kind, lemma in out if kind == "N" and f == lemma}
    for form in bare & inflected & named:
        if form not in KEEP_NOUN:
            out.discard((form, "N", form))
    return {x for x in out if (x[0], x[2]) not in NOT_FEMININE}


def entry(form, kind, lemma):
    """forma 0x01 clase quitar final: el lema sale de cortar y anadir."""
    common = 0
    while (common < min(len(form), len(lemma))
           and form[common] == lemma[common]):
        common += 1
    return (form.encode() + b"\x01" + kind.encode()
            + bytes([ord("A") + len(form) - common]) + lemma[common:].encode())


class Automaton:
    """Automata aciclico minimo a partir de entradas ordenadas (Daciuk)."""

    def __init__(self):
        self.register = {}
        self.arcs = [0]     # la 0 no se usa: destino 0 = sin continuacion
        self.path = [[]]    # por nivel: [(byte, final, destino)]
        self.finals = []
        self.previous = b""

    def _freeze(self, arcs):
        if not arcs:
            return 0
        key = tuple(arcs)
        at = self.register.get(key)
        if at is None:
            at = len(self.arcs)
            self.register[key] = at
            for i, (label, final, target) in enumerate(arcs):
                last = i == len(arcs) - 1
                self.arcs.append(label | last << 8 | final << 9 | target << 10)
        return at

    def _close(self, depth):
        while len(self.path) > depth + 1:
            target = self._freeze(self.path.pop())
            final = self.finals.pop()
            self.path[-1].append(
                (self.previous[len(self.path) - 1], final, target))

    def add(self, data):
        common = 0
        while (common < min(len(data), len(self.previous))
               and data[common] == self.previous[common]):
            common += 1
        self._close(common)
        for _ in data[common:]:
            self.path.append([])
            self.finals.append(0)
        self.finals[-1] = 1
        self.previous = data

    def finish(self):
        self._close(0)
        root = self._freeze(self.path[0])
        assert len(self.arcs) < 1 << 22
        return struct.pack(f"<8sII{len(self.arcs)}I", b"SOMALEX1",
                           len(self.arcs), root, *self.arcs)


def read_thesaurus(path):
    """lema -> conjunto de todos los que aparecen con el en el tesauro."""
    raw = path.read_bytes()
    encoding = raw.split(b"\n", 1)[0].decode().strip()
    lines = raw.decode(encoding).split("\n")[1:]
    links = collections.defaultdict(set)
    i = 0
    while i < len(lines):
        head, bar, count = lines[i].rpartition("|")
        i += 1
        if not bar:
            continue
        senses = lines[i:i + int(count)]
        i += int(count)
        head = norm(head)
        if head is None:
            continue
        for sense in senses:
            for term in sense.split("|")[1:]:
                if "(" in term:   # (fig.), (Antonimo), (NoRAE)
                    continue
                term = norm(term.strip())
                if term is not None and term != head:
                    links[head].add(term)
                    links[term].add(head)
    return links


def filter_synonyms(links):
    out = collections.defaultdict(set)
    for a, others in links.items():
        if a in TOO_GENERAL:
            continue
        for b in others:
            if b in TOO_GENERAL:
                continue
            sa, sb = links[a] | {a}, links[b] | {b}
            if len(sa & sb) / len(sa | sb) >= MIN_OVERLAP:
                out[a].add(b)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--hunspell", type=Path,
                    default=Path("/usr/share/hunspell"))
    ap.add_argument("--mythes", type=Path,
                    default=Path("/usr/share/mythes/th_es_ES_v2.dat"))
    args = ap.parse_args()

    forms = read_forms(args.hunspell)
    links = read_thesaurus(args.mythes)
    # Nombres que solo trae el tesauro (avenida seria el participio de
    # avenir) o que no estan en el diccionario.
    known = ({f for f, kind, _ in forms if kind == "N"}
             | {lemma for _, kind, lemma in forms if kind == "V"})
    forms |= {(w, "N", w) for w in links if w not in known}
    automaton = Automaton()
    for data in sorted({entry(*f) for f in forms}):
        automaton.add(data)
    blob = automaton.finish()
    (OUT / "lexico_es.bin").write_bytes(blob)
    print(f"lexico_es.bin: {len(forms)} formas, {len(blob)} bytes")

    synonyms = filter_synonyms(links)
    lines = [" ".join([head, *sorted(synonyms[head])])
             for head in synonyms]
    lines.sort(key=lambda line: line.split(" ", 1)[0])
    text = "\n".join(lines) + "\n"
    (OUT / "sinonimos_es.txt").write_text(text, encoding="ascii")
    print(f"sinonimos_es.txt: {len(lines)} lemas, "
          f"{sum(map(len, synonyms.values()))} enlaces, {len(text)} bytes")


if __name__ == "__main__":
    main()
