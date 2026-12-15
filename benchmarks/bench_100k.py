#!/usr/bin/env python3
"""Escala a 100k neuronas con ~10^6 sinapsis (actividad esparsa).

Configuración de bench_network.py (conductance=2, driven-frac=0.05,
inhibitory-frac=0.2) con N=100000 y p=0.0001 (~10^6 sinapsis dirigidas).
La generación de conectividad es O(E) por salto geométrico (sin el
barrido histórico O(N^2), que costaba ~49 s de CPU a esta escala):
aun así se estima el coste marginal por paso por diferencia entre
dos duraciones (100 y 200 ms biológicos), que cancela cualquier
coste fijo de arranque/generación.

Uso:  make && python3 benchmarks/bench_100k.py
"""
import os
import re
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "build" / "soma_sim"
N = 100000
P = 0.0001
DURATIONS = (100.0, 200.0)


def child_cpu():
    u = resource.getrusage(resource.RUSAGE_CHILDREN)
    return u.ru_utime + u.ru_stime


def run(duration_ms):
    with tempfile.TemporaryDirectory(prefix="soma_100k_") as tmp:
        out = os.path.join(tmp, "spikes.csv")
        args = [
            str(BIN), "network", "--n", str(N), "--p", str(P),
            "--duration", str(duration_ms), "--dt", "0.1",
            "--conductance", "2", "--driven-frac", "0.05",
            "--inhibitory-frac", "0.2", "--inhibitory-conductance", "2",
            "--seed", "1", "--kind", "chemical", "--out", out,
        ]
        cpu0 = child_cpu()
        t0 = time.perf_counter()
        r = subprocess.run(args, capture_output=True, text=True)
        wall = time.perf_counter() - t0
        cpu = child_cpu() - cpu0
        if r.returncode != 0:
            raise SystemExit(f"falló soma_sim: {r.stderr.strip()}")
        m = re.search(r"(\d+) neuronas, (\d+) sinapsis, (\d+) spikes",
                      r.stdout)
        synapses = int(m.group(2))
        spikes = int(m.group(3))
        return wall, cpu, synapses, spikes


def main():
    if not BIN.exists():
        print("falta build/soma_sim (make primero)")
        return 1
    results = []
    for d in DURATIONS:
        wall, cpu, syn, spikes = run(d)
        print(f"dur={d:.0f}ms wall={wall:.1f}s cpu={cpu:.1f}s "
              f"E={syn} spikes={spikes}")
        results.append((d, wall, cpu, syn, spikes))
    (d1, w1, c1, syn, s1), (d2, w2, c2, _, s2) = results
    dcpu = c2 - c1
    dsteps = (d2 - d1) / 0.1
    print(f"marginal por paso: {dcpu / dsteps * 1000:.3f} ms/paso "
          f"(N={N} neuronas, E={syn} sinapsis)")
    print(f"  neuronas-paso/s (marginal): {N * dsteps / dcpu / 1e6:.1f}M")
    print(f"  sinapsis-paso/s (marginal): {syn * dsteps / dcpu / 1e6:.1f}M")
    print("nota: cada corrida incluye la generacion O(E) "
          "(decimas de segundo a esta escala tras el salto geometrico).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
