#!/usr/bin/env python3
"""Tick vs kernel de eventos en regimen esparso (presupuesto H3).

Misma red (N=10000, p=0.001 ~10^5 sinapsis, duracion 200 ms biologicos,
regimen esparso; con p=0.01 la red entra en tormenta sincrona y el
modo tick gana por goleada: el de eventos paga O(grado) por entrega),
configuracion esparsa de bench_network.py) en modo tick y en modo
--event. Mide CPU de proceso (getrusage de hijos) y spikes de salida.
La generacion O(N^2) es igual en ambas y domina en pequeno cuando la
simulacion es corta; se reporta tal cual y tambien el marginal por
paso equivalente del tick (steps de 0.1 ms).

Uso:  make && python3 benchmarks/bench_event.py
"""
import os
import re
import resource
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "build" / "soma_sim"


def child_cpu():
    u = resource.getrusage(resource.RUSAGE_CHILDREN)
    return u.ru_utime + u.ru_stime


def run(extra):
    with tempfile.TemporaryDirectory(prefix="soma_ev_") as tmp:
        out = os.path.join(tmp, "spikes.csv")
        args = [
            str(BIN), "network", "--n", "10000", "--p", "0.001",
            "--duration", "200", "--dt", "0.1",
            "--conductance", "2", "--driven-frac", "0.05",
            "--inhibitory-frac", "0.2", "--inhibitory-conductance", "2",
            "--seed", "1", "--kind", "chemical",
        ] + extra + ["--out", out]
        cpu0 = child_cpu()
        t0 = time.perf_counter()
        r = subprocess.run(args, capture_output=True, text=True)
        wall = time.perf_counter() - t0
        cpu = child_cpu() - cpu0
        if r.returncode != 0:
            raise SystemExit(f"falló soma_sim: {r.stderr.strip()}")
        m = re.search(r"(\d+) neuronas, (\d+) sinapsis, (\d+) spikes",
                      r.stdout)
        return wall, cpu, int(m.group(2)), int(m.group(3))


def main():
    if not BIN.exists():
        print("falta build/soma_sim (make primero)")
        return 1
    wall_t, cpu_t, syn, spikes_t = run([])
    wall_e, cpu_e, _, spikes_e = run(["--event"])
    steps = 2000.0
    print(f"N=10000 E={syn} duracion=200ms steps={int(steps)}")
    print(f"tick:  wall={wall_t:.2f}s cpu={cpu_t:.2f}s spikes={spikes_t} "
          f"({cpu_t / steps * 1000:.3f} ms/paso de proceso)")
    print(f"event: wall={wall_e:.2f}s cpu={cpu_e:.2f}s spikes={spikes_e} "
          f"(speedup cpu x{cpu_t / cpu_e:.2f})")
    print("nota: ambos incluyen la generacion O(N^2) (~0.5 s a N=10000); "
          "en escasez de eventos el modo event no barre neuronas/sinapsis "
          "por paso.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
