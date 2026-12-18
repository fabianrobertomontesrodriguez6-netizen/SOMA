<p align="center">
  <img src="assets/logo.png" alt="Logo de Soma" width="220">
</p>

# Soma

**Un lenguaje para construir IAs con neuronas de verdad, que aprenden de cada
conversación en lugar de entrenarse antes.**

**Repo:** https://github.com/fabianrobertomontesrodriguez6-netizen/SOMA ·
**Demo (video ~1:48):** [`assets/demo.mp4`](assets/demo.mp4) ·
**Paper (borrador PDF):** [`paper_soma.pdf`](paper_soma.pdf)

Soma no es un asistente: es el lenguaje con el que se escribe uno. Un programa
`.soma` declara neuronas y sinapsis con dinámica biofísica (LIF, Izhikevich,
AdEx, Hodgkin-Huxley; sinapsis químicas, NMDA, GABA, STDP…) y un **cuerpo** que
las usa: variables, funciones, textos, listas y diccionarios, memoria persistente
en SQLite que se recupera por relevancia, aprendizaje por recompensa (R-STDP),
crecimiento de la red, voz (escuchar y hablar), persona, herramientas del sistema
y módulos. Sin modelos preentrenados ni nada externo para entender: lo que el
programa sabe lo aprende su red de las correcciones, en una CPU normal, y lo
recuerda entre sesiones.

Ejemplo: [`examples/asistente.soma`](examples/asistente.soma) es un asistente
escrito en Soma que empieza sin saber nada. Le enseñas con `no: respuesta`, deduce
frases y combinaciones que no le enseñaste, aprende planes de varios pasos (`no: A
; B ; C`), arma el plan para una meta nueva comprobando cada paso con lo aprendido
y para si un paso sale mal. Su red está en la biblioteca
[`lib/aprende.soma`](lib/aprende.soma), también escrita en Soma.

```sh
soma vmrun examples/asistente.soma asistente.db
```

El frontend del lenguaje está en Python (sin dependencias) y el runtime en C11. Un
programa se ejecuta por dos vías:

- **`soma run`**: genera C, lo compila y lo ejecuta. La más rápida para simular redes.
- **`soma vmrun`**: lo compila a bytecode de una VM con memoria persistente en
  SQLite. Es la única que admite el cuerpo (memoria, aprendizaje, voz…).

La guía del lenguaje (sintaxis, modelos, redes, cuerpo, aprendizaje, voz, CLI y VM,
con ejemplos ejecutables) está en [`docs/LENGUAJE.md`](docs/LENGUAJE.md). Cómo
funciona la VM por dentro, pensado para quien vaya a continuar el proyecto, en
[`SOMA_VM_explicada.md`](https://github.com/fabianrobertomontesrodriguez6-netizen/INFORMES-DOCUMENTACION/blob/documentacion-soma/SOMA/SOMA_VM_explicada.md);
los informes de cada etapa, en el mismo repo de documentación. El plan original
y las notas de diseño están en [`NOTAS_COMPLETAS.md`](NOTAS_COMPLETAS.md).

## Estado actual

La versión está en [`VERSION`](VERSION). Hecho y probado (`make test`, también con
ASan/UBSan, en cada subida):

| Parte | Qué hay |
|---|---|
| Simulación | 5 modelos de neurona, sinapsis químicas/eléctricas/NMDA/GABA, STDP pairwise/triplet/BCM, homeostasis, poda, 5 topologías; validada con Brian2 y NEURON |
| Cuerpo | variables, `si`/`mientras`/`para`, `fn` con argumentos por defecto y por nombre, textos, listas, diccionarios, `import` |
| Memoria | recuerdos en SQLite con búsqueda por palabras, sinónimos y vectores (sqlite-vec), memoria episódica (quién dijo qué y cuándo), snapshots de la red |
| Aprendizaje | recompensa (R-STDP), crecer y podar en caliente, aprender casos nuevos sin olvidar los anteriores |
| Interfaz | voz dentro del runtime (whisper.cpp y espeak-ng), persona, herramientas con permisos |
| Programas | diálogo que aprende y generaliza, planes buscados y comprobados (`lib/aprende.soma`, `examples/`) |

Lo que falta está en la guía, §15 («Limitaciones actuales»).

## Instalar (Ubuntu/Debian)

```sh
make deb                                      # construye dist/soma_VERSION_amd64.deb y lo prueba
sudo apt install ./dist/soma_*_amd64.deb  # instala soma y soma_sim con sus dependencias
soma --help
```

O descarga el `.deb` de la página de *Releases*.

Detalles en `docs/LENGUAJE.md`, §1.

## Requisitos (para compilar desde el repo)

- `gcc` (`soma run` lo invoca directamente) y `make`
- Python 3 (el frontend no necesita paquetes adicionales)
- La librería runtime de SQLite 3 (`libsqlite3.so.0`; no hace falta el paquete `-dev`)
- `bash` y `awk` (para los tests de CLI)
- Para la voz: `g++`, `cmake`, `libpulse-dev` y `libespeak-ng1`, más
  `git submodule update --init` y `make modelos` (ver la guía, §1)

## Uso rápido

```sh
make                      # compila build/soma_sim
./build/soma_sim alive    # -> Soma alive

# Programas .soma (desde la raíz del repo)
python3 -m src.soma check examples/example1_neuron.soma        # solo parsea
python3 -m src.soma run   examples/example4_two_chemical.soma  # vía C, escribe run.csv
python3 -m src.soma vmrun examples/vm_body_demo.soma cuerpo.db # vía VM con memoria

make test                 # tests C + CLI + frontend
make demo                 # simulaciones de ejemplo, escribe varios CSV
```

Así se escribe una neurona que dispara:

```
neuron LIF { tau_m: 20ms, v_rest: -70mV, v_thresh: -55mV, v_reset: -75mV, r_m: 100MOhm, i_ext: 250pA }
launch {
    duration 100
    dt 0.1
}
```

### CLI del runtime

`soma_sim` también simula sin pasar por el lenguaje:

| Subcomando | Qué hace |
|---|---|
| `lif`, `izh`, `adex`, `hh`, `multi` | Una neurona de ese modelo |
| `two` | Par pre → post con una sinapsis |
| `network` | Red recurrente LIF con topologías y plasticidad |
| `vm PROGRAMA.txt [DB]` | Ensamblador de la VM |
| `script-save`, `script-info`, `script-run` | Scripts guardados en la base de datos |

`./build/soma_sim --help` lista todas las opciones. `--out -` escribe el CSV a
stdout (el resumen va a stderr).

### Formato del CSV

Con una sola neurona:

```
time_ms,v_mv,spike
0.000000,-70.000000,0
0.100000,-69.875000,0
...
```

En la fila del spike `spike=1` y `v_mv` muestra el potencial ya reseteado.
En las redes la salida es una fila por spike: `time_ms,neuron`.

## Unidades y notas de modelo

- Tiempo en ms, voltaje en mV, corriente en pA, resistencia en MOhm.
- LIF: `v[t+1] = v[t] + (dt/tau_m) * (R_m*I - (v[t] - v_rest))`, con
  `R_m*I` convertido a mV (`1 MOhm * 1 pA = 1e-3 mV`). Por defecto
  `r_m = 100 MOhm`, de modo que `250 pA` produce 25 mV de excitación
  y cruza el umbral de `-55 mV` desde `-70 mV`. Con `0 pA` no dispara.
- Izhikevich: `dv = 0.04v² + 5v + 140 - u + I`, `du = a(bv - u)`,
  integrado con Runge-Kutta de orden 2 (punto medio); al cruzar `v >= 30 mV`
  se resetea `v = c` y `u += d`. Valores por defecto: `a=0.02, b=0.2,
  c=-65, d=8, v0=-70, I=10`.

## Validación con NEURON

`benchmarks/bench_neuron.py` compara la neurona LIF de Soma con una sección
pasiva equivalente en [NEURON](https://www.neuron.yale.edu/). Es opcional y no
forma parte de `make test`. NEURON se instala en un entorno virtual dentro del
repo (`.venv/`, que git ignora), con [`uv`](https://docs.astral.sh/uv/):

```sh
uv venv .venv --python python3
uv pip install --python .venv/bin/python neuron==9.0.2
make
.venv/bin/python benchmarks/bench_neuron.py
```

Resultado con NEURON 9.0.2: 0,023 mV de diferencia en `v` a los 10 ms y
0,05 ms en el primer cruce del umbral de -55 mV.

## Estructura

```
src/
  runtime/
    neuron.h/c     LIF, Izhikevich, AdEx, Hodgkin-Huxley y Multi2 (API y ecuaciones)
    synapse.h/c    Sinapsis (basic, química) y reglas de plasticidad
    sim.h/c        Simulación (neurona, par, red E/I con topologías/plasticidad) y salida CSV/eventos
    vm.h/c         VM de pila + memoria SQLite (cuerpo, colecciones, aprendizaje, sesiones, scripts, snapshots)
    lexicon.h/c    Lemas y sinónimos del español (para recordar por relación)
    voz.h/c        Escuchar (whisper.cpp) y hablar (espeak-ng) dentro del runtime
    main.c         CLI soma_sim (lif/izh/adex/hh/multi/two/network/vm/script-*/escuchar/decir/grabar)
  soma/            Frontend del lenguaje en Python (lexer, parser, codegen C y VM)
assets/            Logo de Soma (logo.webp original, logo.png 512px)
benchmarks/        Rendimiento (red, NumPy/PyTorch) y validación (Brian2, NEURON)
examples/          Programas .soma y demos VM (asistente.soma: todo junto)
lib/               Bibliotecas escritas en Soma (aprende.soma: la red que aprende a responder)
third_party/       whisper.cpp (submódulo, para la voz)
extensions/        vec0.so (sqlite-vec, Linux x86_64): índice vectorial opcional
docs/              LENGUAJE.md: guía de uso del lenguaje (viva)
tests/
  test_*.c         Tests en C (neurona, sinapsis y red, VM)
  test_cli.sh      Tests de integración del CLI
  test_frontend.py Tests del lenguaje y de equivalencia entre las dos vías
Makefile
NOTAS_COMPLETAS.md Plan y notas de referencia
```

## Licencia

Código MIT; especificación CC BY 4.0 (ver [`LICENSE`](LICENSE)). El diccionario y el
tesauro español de `extensions/` conservan sus licencias, MPL 1.1 y LGPL 2.1 (ver
[`extensions/LEXICO.md`](extensions/LEXICO.md)).
