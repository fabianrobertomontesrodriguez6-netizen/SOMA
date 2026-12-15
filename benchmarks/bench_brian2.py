#!/usr/bin/env python3
"""Validación y benchmark contra Brian2 (no forma parte de `make test`).

1) Validación: neurona LIF única (tau=20 ms, v_rest=-70 mV,
   thresh=-55 mV, reset=-75 mV, drive 25 mV ≙ 250 pA con R=100 MOhm).
   Se compara el primer tiempo de spike con la vía Soma (18.3 ms a
   dt=0.1 ms). Tolerancia: 1 ms (métodos de integración distintos).

2) Benchmark: red de 1000 LIF con sinapsis exp (decay 5 ms) p=0.01,
   1000 ms biológicos, dt=0.1 ms, sin STDP. Separa tiempo de build
   (generación/ compilación de código de Brian2, cacheable) y de run.

Uso:  python3 benchmarks/bench_brian2.py
"""
import sys
import time

try:
    import brian2 as b2
except ImportError:
    print("Brian2 no está instalado (pip install Brian2): se omite")
    sys.exit(0)

b2.prefs.codegen.target = "numpy"  # sin compilar C: comparable y rápido de arrancar
b2.start_scope()

print(f"Brian2 {b2.__version__} (codegen: numpy)")

# --- 1. Validación neurona única -------------------------------------------
b2.start_scope()
eqs = "dv/dt = (-(v + 70*mV) + 25*mV) / (20*ms) : volt"
group = b2.NeuronGroup(1, eqs, threshold="v > -55*mV",
                       reset="v = -75*mV", method="euler", dt=0.1 * b2.ms)
group.v = -70 * b2.mV  # Brian2 inicializa v=0 por defecto
monitor = b2.SpikeMonitor(group)
b2.run(100 * b2.ms)
first = float(monitor.t[0] / b2.ms) if len(monitor.t) else float("nan")
print(f"LIF única: primer spike Brian2 a {first:.1f} ms (Soma: 18.3 ms) "
      f"-> {'OK' if abs(first - 18.3) <= 1.0 else 'DIFERENCIA FUERA DE TOLERANCIA'}")

# --- 2. Red ------------------------------------------------------------------
b2.start_scope()
t0 = time.perf_counter()
N = 1000
net_eqs = "dv/dt = (-(v + 70*mV) + 25*mV) / (20*ms) : volt"
neurons = b2.NeuronGroup(N, net_eqs, threshold="v > -55*mV",
                         reset="v = -75*mV", method="euler", dt=0.1 * b2.ms)
neurons.v = -70 * b2.mV
# Simplificación declarada: kick instantáneo de 0.35 mV por spike
# presináptico (Soma usa doble exponencial AMPA con retardo y STDP).
syn = b2.Synapses(
    neurons, neurons,
    model="w : volt",
    on_pre="v_post += w",
    method="euler", dt=0.1 * b2.ms,
)
syn.connect(p=0.01)
syn.w = "0.35*mV"
spikes = b2.SpikeMonitor(neurons)
build_s = time.perf_counter() - t0

t0 = time.perf_counter()
b2.run(1000 * b2.ms)
run_s = time.perf_counter() - t0
print(f"red N={N}: build={build_s:.2f}s run={run_s:.2f}s "
      f"spikes={len(spikes.t)} neuron-pasos/s={N * 10000 / run_s / 1e6:.1f}M")
print("(Soma red esparsa equivalente en benchmarks/bench_network.py)")
