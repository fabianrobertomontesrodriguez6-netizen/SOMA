#!/usr/bin/env python3
"""Barrido de robustez del regimen cortical (preset balanceado).

Mide tasa/CV/sincronia/activas sobre el escenario calibrado de
bench_network.py (N=1000, p=0.01, conductance=1.5, inhibicion rapida
4.5, sigma=150, adaptacion 25/80) variando:
  A) la fraccion de varianza de ruido correlado (i_ext=115 fijo), y
  B) el drive i_ext con correlacion 0.5.
Una configuracion cuenta como "banda asincrona util" si:
  1 <= tasa <= 40 Hz, 0.7 <= CV-ISI <= 1.3, sync < 5, activas >= 900.

Uso:  make && python3 benchmarks/bench_cortical_sweep.py
"""
import collections
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "build" / "soma_sim"
N = 1000
DURATION = 500.0


def analyze(path):
    rows = []
    with open(path) as f:
        next(f)
        for line in f:
            t, neuron = line.rstrip("\n").split(",")
            rows.append((float(t), int(neuron)))
    if not rows:
        return 0.0, 0.0, 0.0, 0
    rate = len(rows) / (N * DURATION / 1000.0)
    by_neuron = collections.defaultdict(list)
    for t, neuron in rows:
        by_neuron[neuron].append(t)
    cvs = []
    for times in by_neuron.values():
        if len(times) >= 4:
            isis = [times[i + 1] - times[i] for i in range(len(times) - 1)]
            mean = statistics.mean(isis)
            if mean > 0:
                cvs.append(statistics.pstdev(isis) / mean)
    bins = collections.Counter(int(t) for t, _ in rows)
    sync = max(bins.values()) / (len(rows) / DURATION)
    cv = statistics.median(cvs) if cvs else 0.0
    return rate, cv, sync, len(by_neuron)


def in_band(rate, cv, sync, active):
    return (1.0 <= rate <= 40.0 and 0.7 <= cv <= 1.3
            and sync < 5.0 and active >= 900)


def run(i_ext, corr):
    with tempfile.TemporaryDirectory(prefix="soma_sweep_") as tmp:
        out = os.path.join(tmp, "spikes.csv")
        args = [
            str(BIN), "network", "--n", str(N), "--p", "0.01",
            "--duration", str(DURATION), "--dt", "0.1",
            "--conductance", "1.5", "--driven-frac", "1.0",
            "--inhibitory-frac", "0.2", "--inhibitory-conductance", "4.5",
            "--noise-sigma", "150", "--corr-noise-frac", str(corr),
            "--adapt-step", "25", "--adapt-tau", "80",
            "--i-ext", str(i_ext), "--seed", "1", "--kind", "chemical",
            "--out", out,
        ]
        result = subprocess.run(args, capture_output=True, text=True)
        if result.returncode != 0:
            raise SystemExit(f"falló soma_sim: {result.stderr.strip()}")
        return analyze(out)


def main():
    if not BIN.exists():
        print("falta build/soma_sim (make primero)")
        return 1
    print("A) Fraccion correlada (i_ext=115):")
    band_a = 0
    for corr in (0.0, 0.25, 0.5, 0.75, 1.0):
        rate, cv, sync, active = run(115, corr)
        band = in_band(rate, cv, sync, active)
        band_a += band
        print(f"  corr={corr:<5} tasa={rate:5.1f}Hz CV={cv:.2f} "
              f"sync={sync:.1f} activas={active} "
              f"{'EN BANDA' if band else 'fuera'}")
    print("B) Drive con corr=0.5:")
    band_b = 0
    for i_ext in (90, 105, 115, 130, 150):
        rate, cv, sync, active = run(i_ext, 0.5)
        band = in_band(rate, cv, sync, active)
        band_b += band
        print(f"  i_ext={i_ext:<4} tasa={rate:5.1f}Hz CV={cv:.2f} "
              f"sync={sync:.1f} activas={active} "
              f"{'EN BANDA' if band else 'fuera'}")
    print(f"Resumen: banda asincrona util en {band_a}/5 de A y "
          f"{band_b}/5 de B (criterio en el docstring).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
