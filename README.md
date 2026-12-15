<p align="center">
  <img src="assets/logo.png" alt="Logo de Soma" width="220">
</p>

# Soma

**Lenguaje para simulación neuronal biofísica que compila a C.**

**Repo:** https://github.com/fabianrobertomontesrodriguez6-netizen/SOMA ·
**Demo (video ~1:48):** [`assets/demo.mp4`](assets/demo.mp4) ·
**Paper (borrador PDF):** [`paper_soma.pdf`](paper_soma.pdf)

Soma v0.2 trata con células excitables que se comunican mediante sinapsis con
dinámica química, retardo y plasticidad. El sustrato de rendimiento es C; el
frontend del lenguaje será Python y generará C (Fase 3).

El plan completo y las notas de diseño están en
[`NOTAS_COMPLETAS.md`](NOTAS_COMPLETAS.md). La guía de uso del lenguaje
(sintaxis, modelos, sinapsis, redes, cuerpo, CLI y VM, con ejemplos) está en
[`docs/LENGUAJE.md`](docs/LENGUAJE.md).

## Estado actual

| Fase | Entregable | Estado |
|---|---|---|
| **Fase 0** | Estructura del proyecto + "Soma alive" | ✅ |
| **Fase 1** | Neurona LIF e Izhikevich en C, tests y `run.csv` | ✅ |
| **Fase 2** | Sinapsis con retardo + AMPA (doble exponencial) | ✅ |
| **Fase 3** | Lexer + parser + AST + codegen C (`.soma` end-to-end, `soma run`) | ✅ |
| **Fase 4** | Redes, STDP, `launch`, benchmarks (`make bench`) | ✅ |
| **Fase 5** | v0.1 pública: docs, ejemplos, paper, demo | ✅ repo público, paper PDF y video demo; falta envío a workshop |

## Requisitos

- `gcc` o `clang`
- `make`
- `bash` y `awk` (para los tests de CLI)

Python 3 será necesario a partir de la Fase 3.

## Uso rápido

```sh
make                      # compila build/soma_sim
./build/soma_sim alive    # -> Soma alive

# Neurona LIF: 100 ms, corriente 250 pA, salida run.csv
./build/soma_sim lif

# Izhikevich: 200 ms con I=10, salida run_izh.csv
./build/soma_sim izh --i-ext 10 --duration 200 --out run_izh.csv

# Tests: unitarios + CLI de punta a punta (genera run.csv)
make test

# Ambos demos
make demo
```

### CLI

```
soma_sim alive
soma_sim lif [--tau-m MS] [--v-rest MV] [--v-thresh MV] [--v-reset MV]
             [--r-m MOHM] [--i-ext PA] [--duration MS] [--dt MS] [--out FILE]
soma_sim izh [--a N] [--b N] [--c MV] [--d N] [--v0 MV]
             [--i-ext VALOR] [--duration MS] [--dt MS] [--out FILE]
```

`--out -` escribe el CSV a stdout (el resumen va a stderr).

### Formato del CSV

```
time_ms,v_mv,spike
0.000000,-70.000000,0
0.100000,-69.875000,0
...
```

En la fila del spike `spike=1` y `v_mv` muestra el potencial ya reseteado.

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

## Estructura

```
src/
  runtime/
    neuron.h/c     LIF, Izhikevich, AdEx, Hodgkin-Huxley y Multi2 (API y ecuaciones)
    sim.h/c        Simulación (neurona, par, red E/I con topologías/plasticidad) y salida CSV/eventos
    vm.h/c         VM de pila + memoria SQLite (5 modelos, §4.7 completo: colecciones/control/nativos, triplet/BCM/homeostasis/poda, replay muestreado, record)
    main.c         CLI soma_sim (lif/izh/adex/hh/multi/two/network/vm/script-info)
  soma/            Frontend del lenguaje en Python (lexer, parser, codegen C y VM)
assets/            Logo de Soma (logo.webp original, logo.png 512px)
benchmarks/        Benchmarks de red y comparativa NumPy/PyTorch
examples/          Programas .soma y demos VM
docs/              LENGUAJE.md: guía de uso del lenguaje (viva)
tests/
  test_neuron.c    Tests unitarios en C
  test_cli.sh      Tests de integración del CLI
Makefile
NOTAS_COMPLETAS.md Plan y notas de referencia
```

## Licencia

Código MIT; especificación CC BY 4.0 (ver [`LICENSE`](LICENSE)).
