#!/usr/bin/env python3
"""Benchmark de red de Soma (M5): neuronas + sinapsis + STDP.

Mide el tiempo de CPU del proceso `soma_sim network` (getrusage sobre los
hijos), inmune a la carga de la máquina, para redes crecientes con
actividad esparsa (pocos neuronas conducidas con pulsos débiles): así el
número refleja el coste del motor —integrar neuronas y procesar sinapsis
por paso— y no una tormenta síncrona de spikes.

Uso:
    python3 benchmarks/bench_network.py [--quick]
"""
import argparse
import collections
import os
import re
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "build" / "soma_sim"

# (n_neuronas, prob. conexion, duracion_ms)
CONFIGS = [
    (100, 0.01, 1000.0),
    (1000, 0.01, 1000.0),
    (5000, 0.002, 1000.0),
]
QUICK_CONFIGS = [
    (100, 0.01, 200.0),
    (1000, 0.01, 200.0),
]


def child_cpu_seconds():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def analyze_spikes(path, n_neurons, duration_ms):
    """(tasa media por neurona, CV mediano de ISI, sincronia, activas)."""
    rows = []
    with open(path) as f:
        next(f)  # cabecera
        for line in f:
            t, neuron = line.rstrip("\n").split(",")
            rows.append((float(t), int(neuron)))
    if not rows:
        return 0.0, 0.0, 0.0, 0
    rate = len(rows) / (n_neurons * duration_ms / 1000.0)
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
    sync = max(bins.values()) / (len(rows) / duration_ms)
    cv = statistics.median(cvs) if cvs else 0.0
    return rate, cv, sync, len(by_neuron)


def run_one(n, prob, duration_ms, extra=(), metrics=False):
    steps = duration_ms / 0.1
    metrics_line = ""
    with tempfile.TemporaryDirectory(prefix="soma_bench_") as tmp:
        out = os.path.join(tmp, "spikes.csv")
        args = [
            str(BIN), "network",
            "--n", str(n), "--p", str(prob),
            "--duration", str(duration_ms), "--dt", "0.1",
            "--conductance", "2", "--driven-frac", "0.05",
            "--inhibitory-frac", "0.2", "--inhibitory-conductance", "2",
            "--seed", "1", "--kind", "chemical",
        ] + list(extra) + [
            "--out", out,
        ]
        cpu0 = child_cpu_seconds()
        t0 = time.perf_counter()
        result = subprocess.run(args, capture_output=True, text=True)
        wall = time.perf_counter() - t0
        cpu = child_cpu_seconds() - cpu0
        size = os.path.getsize(out) if os.path.exists(out) else 0
        if metrics and os.path.exists(out):
            rate, cv, sync, active = analyze_spikes(out, n, duration_ms)
            metrics_line = (
                f" | tasa={rate:.1f}Hz CV-ISI={cv:.2f} "
                f"sync={sync:.1f} activas={active}/{n}"
            )

    if result.returncode != 0:
        raise SystemExit(f"falló soma_sim: {result.stderr.strip()}")
    summary = result.stdout.strip()
    # "network: N neuronas, E sinapsis, S spikes (...)"
    match = re.search(r"(\d+) neuronas, (\d+) sinapsis, (\d+) spikes", summary)
    if match is None:
        raise SystemExit(f"no pude leer el resumen de soma_sim: {summary!r}")
    synapses = int(match.group(2))
    spikes = int(match.group(3))
    neuron_steps = n * steps
    synapse_steps = synapses * steps
    print(
        f"N={n:<6} E={synapses:<7} spikes={spikes:<8} "
        f"wall={wall:7.3f}s cpu={cpu:7.3f}s "
        f"neuron-pasos/s(cpu)={neuron_steps / cpu / 1e6:7.1f}M "
        f"sinapsis-pasos/s(cpu)={synapse_steps / cpu / 1e6:7.1f}M "
        f"salida={size}B{metrics_line}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true",
                        help="configuraciones cortas (200 ms biológicos)")
    args = parser.parse_args()

    if not BIN.exists():
        raise SystemExit(f"no existe {BIN}; ejecuta antes `make`")

    configs = QUICK_CONFIGS if args.quick else CONFIGS
    print("Benchmark de red Soma (chemical + STDP, actividad esparsa: "
          "conductance=2, driven-frac=0.05, inhibitory-frac=0.2 con "
          "conductance inhibidora=2, dt=0.1)")
    for n, prob, duration in configs:
        run_one(n, prob, duration)

    # Escenario balanceado calibrado (preset del informe de regimen
    # balanceado): drive heterogeneo cerca del umbral + inhibicion rapida
    # + ruido gaussiano y adaptacion por spike.
    print("Escenario balanceado (i-ext=115 heterogeneo, conductance=1.5, "
          "inhibitory-frac=0.2, inhibitory-conductance=4.5, "
          "noise-sigma=150, adapt-step=25, adapt-tau=80):")
    run_one(
        1000, 0.01, 1000.0,
        extra=[
            "--i-ext", "115", "--driven-frac", "1.0",
            "--conductance", "1.5", "--inhibitory-conductance", "4.5",
            "--noise-sigma", "150", "--adapt-step", "25", "--adapt-tau", "80",
        ],
        metrics=True,
    )


if __name__ == "__main__":
    main()
