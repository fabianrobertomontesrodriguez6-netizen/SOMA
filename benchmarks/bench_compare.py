#!/usr/bin/env python3
"""Comparativa del kernel de Soma contra NumPy (y PyTorch si está).

Misma tarea en los tres: integrar neuronas LIF sin sinapsis
(p=0 en Soma, sin red en NumPy/PyTorch), i_ext=250 pA, dt=0.1 ms,
1000 ms biológicos. Se mide tiempo de CPU (proceso) y se normaliza a
neuronas-pasos/s. En Soma el tiempo incluye además: generar la conectividad
(bucle O(N²) de pares aunque p=0), escribir los spikes a fichero y arrancar
el proceso. En NumPy incluye el bucle Python de pasos con overhead por
paso. La comparación es, por tanto, conservadora para Soma a N grande en
generación/salida y favorable a NumPy por vectorización a N grande:
se reporta tal cual, sin normalizar.

Uso:
    python3 benchmarks/bench_compare.py
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "build" / "soma_sim"

TAU_M = 20.0
V_REST = -70.0
V_THRESH = -55.0
V_RESET = -75.0
R_M = 100.0
I_EXT = 250.0
DT = 0.1
DURATION = 1000.0
STEPS = int(DURATION / DT)
DRIVE_MV = R_M * I_EXT * 1e-3  # 25 mV, igual que lif_integrate_i


def child_cpu():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def bench_soma(n):
    with tempfile.TemporaryDirectory(prefix="soma_cmp_") as tmp:
        out = os.path.join(tmp, "spikes.csv")
        args = [
            str(BIN), "network", "--n", str(n), "--p", "0",
            "--duration", str(DURATION), "--dt", str(DT),
            "--i-ext", str(I_EXT), "--driven-frac", "1.0",
            "--inhibitory-frac", "0",
            "--i-ext-spread", "0", "--tau-spread", "0",
            "--conductance-spread", "0", "--seed", "1",
            "--out", out,
        ]
        cpu0 = child_cpu()
        t0 = time.perf_counter()
        result = subprocess.run(args, capture_output=True, text=True)
        wall = time.perf_counter() - t0
        cpu = child_cpu() - cpu0
    if result.returncode != 0:
        raise SystemExit(f"falló soma_sim: {result.stderr.strip()}")
    return wall, cpu, result.stdout.strip()


def bench_numpy(n):
    import numpy as np

    v = np.full(n, V_REST)
    spikes = 0
    cpu0 = time.process_time()
    t0 = time.perf_counter()
    for _ in range(STEPS):
        v += (DT / TAU_M) * (DRIVE_MV - (v - V_REST))
        fired = v >= V_THRESH
        spikes += int(fired.sum())
        v[fired] = V_RESET
    wall = time.perf_counter() - t0
    cpu = time.process_time() - cpu0
    return wall, cpu, spikes


def bench_torch(n):
    import torch

    v = torch.full((n,), V_REST, dtype=torch.float64)
    spikes = 0
    cpu0 = time.process_time()
    t0 = time.perf_counter()
    for _ in range(STEPS):
        v += (DT / TAU_M) * (DRIVE_MV - (v - V_REST))
        fired = v >= V_THRESH
        spikes += int(fired.sum())
        v[fired] = V_RESET
    wall = time.perf_counter() - t0
    cpu = time.process_time() - cpu0
    return wall, cpu, spikes


def main():
    if not BIN.exists():
        raise SystemExit(f"no existe {BIN}; ejecuta antes `make`")
    try:
        import numpy  # noqa: F401
    except ImportError:
        raise SystemExit("numpy no está instalado; no hay comparativa")

    try:
        import torch  # noqa: F401
        have_torch = True
    except ImportError:
        have_torch = False

    print("Comparativa mismo trabajo: LIF sin sinapsis, "
          f"{STEPS} pasos de dt={DT} ms (1 s biológico)\n")
    header = f"{'N':>7} {'impl':<9} {'wall':>8} {'cpu':>8} {'M pasos-neurona/s':>18}"
    print(header)
    print("-" * len(header))
    for n in (1000, 5000, 10000):
        steps_neuron = n * STEPS
        wall, cpu, info = bench_soma(n)
        print(f"{n:>7} {'soma':<9} {wall:8.3f} {cpu:8.3f} "
              f"{steps_neuron / cpu / 1e6:18.1f}   ({info})")
        wall, cpu, spikes = bench_numpy(n)
        print(f"{n:>7} {'numpy':<9} {wall:8.3f} {cpu:8.3f} "
              f"{steps_neuron / cpu / 1e6:18.1f}   ({spikes} spikes)")
        if have_torch:
            wall, cpu, spikes = bench_torch(n)
            print(f"{n:>7} {'torch':<9} {wall:8.3f} {cpu:8.3f} "
                  f"{steps_neuron / cpu / 1e6:18.1f}   ({spikes} spikes)")
        print()
    if not have_torch:
        print("(torch no instalado: comparativa solo con NumPy)")


if __name__ == "__main__":
    main()
