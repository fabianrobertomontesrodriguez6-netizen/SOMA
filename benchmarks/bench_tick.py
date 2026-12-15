#!/usr/bin/env python3
"""Verificación del presupuesto de tick de la hipótesis H3 (< 1 ms).

Mide el tiempo de CPU por paso (tick) de `soma_sim network` con
10 000 neuronas para dos conectividades, a partir del tiempo total de
proceso (incluye generación de la red O(N^2) y escritura de spikes,
así que es una cota superior del coste de tick):

  - p=0:    solo integración de neuronas por tick.
  - p=0.001: + ~100k sinapsis chemical/Stdp procesadas por tick
    (régimen por defecto: tormenta síncrona, dominado por la salida).
  - p=0.001 esparso: mismas sinapsis con actividad escasa.

La segunda mitad de H3 (recuperaciones SQL < 50 ms) no se puede medir
aún: la capa SQL es diseño (§5.5 de la TESIS), no implementación.

Uso:  python3 benchmarks/bench_tick.py
"""
import os
import resource
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "build" / "soma_sim"
N = 10000
DURATION = 1000.0
DT = 0.1
STEPS = int(DURATION / DT)


def child_cpu():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def run(prob, extra=()):
    with tempfile.TemporaryDirectory(prefix="soma_tick_") as tmp:
        out = os.path.join(tmp, "spikes.csv")
        args = [
            str(BIN), "network", "--n", str(N), "--p", str(prob),
            "--duration", str(DURATION), "--dt", str(DT),
            "--seed", "1",
        ] + list(extra) + [
            "--out", out,
        ]
        cpu0 = child_cpu()
        t0 = time.perf_counter()
        result = subprocess.run(args, capture_output=True, text=True)
        wall = time.perf_counter() - t0
        cpu = child_cpu() - cpu0
    if result.returncode != 0:
        raise SystemExit(f"falló soma_sim: {result.stderr.strip()}")
    ms_per_tick = cpu / STEPS * 1000.0
    verdict = "CUMPLE" if ms_per_tick < 1.0 else "supera el presupuesto"
    print(f"p={prob:<6} {result.stdout.strip()}")
    print(f"         wall/tick={wall / STEPS * 1000:.3f} ms  "
          f"cpu/tick={ms_per_tick:.3f} ms  -> {verdict} (< 1 ms)")


def main():
    if not BIN.exists():
        raise SystemExit(f"no existe {BIN}; ejecuta antes `make`")
    print(f"Tick H3: N={N} neuronas, {STEPS} pasos de dt={DT} ms")
    run(0)
    run(0.001)
    print("Mismo tamaño con ~10^5 sinapsis en régimen esparso "
          "(conductance=2, driven-frac=0.05):")
    run(0.001, extra=[
        "--conductance", "2", "--driven-frac", "0.05",
        "--inhibitory-frac", "0.2", "--inhibitory-conductance", "2",
    ])


if __name__ == "__main__":
    main()
