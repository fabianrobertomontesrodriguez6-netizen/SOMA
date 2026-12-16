# Léxico español de `recuperar_similar`

| Fichero | Qué es | Origen | Licencia |
|---|---|---|---|
| `lexico_es.bin` | autómata que da el lema de unas 567 000 formas | diccionario hunspell `es_ES` (RLA-ES), © Santiago Bosio y colaboradores | MPL 1.1 (una de las tres que ofrece el original) |
| `sinonimos_es.txt` | sinónimos por lema, filtrados | OpenThesaurus-es, © Marcelo Garrone | LGPL 2.1 |
| `sinonimos_extra_es.txt` | grupos añadidos a mano | Soma | MIT |

Los textos de las licencias están en `licencias/`. Los dos primeros ficheros son
obras derivadas: no los cubre la licencia MIT del resto del repositorio. Los
originales están en <https://github.com/LibreOffice/dictionaries/tree/master/es>
(en Debian y Ubuntu, paquetes `hunspell-es` y `mythes-es`).

## Regenerar

```sh
python3 tools/build_lexico.py     # unos 25 s
```

Cambios respecto a los originales: se quitan tildes y mayúsculas, se omiten las
formas con pronombres pegados (las resuelve `lexicon.c`), se completan verbos
irregulares y se descartan los sinónimos que comparten menos del 20 % de sus
propios sinónimos, porque suelen ser de otra acepción (llamar y gustar, por
«apetecer»).

## Añadir sinónimos

Edita `sinonimos_extra_es.txt`: un grupo por línea, en forma de diccionario. Se
lee al ejecutar; no hay que compilar ni regenerar nada.
