#!/usr/bin/env python3
"""Validación cruzada contra NEURON (no forma parte de `make test`).

Mismo experimento que bench_brian2.py pero con NEURON 9: sección
pasiva con tau = cm/g = 20 ms y R = 100 MOhm (geometría elegida para
ambos: cm=1 uF/cm2, g_pas=5e-5 S/cm2, área=2e-4 cm2), inyección
constante de 250 pA (≙ drive de 25 mV en el LIF de Soma).

Se comparan contra `soma_sim lif --i-ext 250`:
  * v a t=10 ms (antes del primer spike), y
  * primer cruce de -55 mV (Soma: spike a 18.3 ms con dt=0.1).

Uso (NEURON en un venv aislado):
  uv venv /tmp/opencode/neuron-venv --python python3
  uv pip install --python /tmp/opencode/neuron-venv/bin/python neuron
  make
  /tmp/opencode/neuron-venv/bin/python benchmarks/bench_neuron.py
"""
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "build" / "soma_sim"

try:
    import neuron as nrn
    from neuron import h
except ImportError:
    print("NEURON no está instalado; crear el venv y ejecutar con su "
          "python (ver docstring). Se omite.")
    sys.exit(0)

if not BIN.exists():
    print("falta build/soma_sim (make primero). Se omite.")
    sys.exit(0)

# --- Soma: traza completa y primer spike -------------------------------------
with tempfile.TemporaryDirectory(prefix="soma_neuron_") as tmp:
    csv_path = Path(tmp) / "lif.csv"
    r = subprocess.run(
        [str(BIN), "lif", "--i-ext", "250", "--duration", "100",
         "--dt", "0.1", "--out", str(csv_path)],
        capture_output=True, text=True)
    if r.returncode != 0:
        print("soma_sim lif falló:", r.stderr)
        sys.exit(1)
    soma_rows = []
    with open(csv_path) as f:
        next(f)
        for line in f:
            t, v, spike = line.strip().split(",")
            soma_rows.append((float(t), float(v), int(spike)))
soma_v10 = next(v for t, v, _ in soma_rows if abs(t - 10.0) < 1e-9)
soma_cross = next(t for t, _, s in soma_rows if s == 1)

# --- NEURON: sección pasiva equivalente --------------------------------------
h.load_file("stdrun.hoc")
h.dt = 0.025
sec = h.Section(name="soma")
sec.diam = 100.0
sec.L = 63.66  # pi * 100 * 63.66 ~= 20000 um2 = 2e-4 cm2
sec.insert("pas")
sec.g_pas = 5e-5  # S/cm2: tau = cm/g = 1e-6 / 5e-5 = 20 ms
sec.e_pas = -70.0
ic = h.IClamp(sec(0.5))
ic.amp = 0.25  # nA = 250 pA
ic.dur = 1000.0
ic.delay = 0.0
times = h.Vector()
volts = h.Vector()
times.record(h._ref_t)
volts.record(sec(0.5)._ref_v)
h.v_init = -70.0  # finitialize() toma v_init (defecto -65)
h.finitialize()
h.tstop = 100.0
h.run()

neuron_v10 = None
neuron_cross = None
for i in range(len(times)):
    if abs(times[i] - 10.0) < 1e-6:
        neuron_v10 = volts[i]
    if neuron_cross is None and volts[i] >= -55.0:
        neuron_cross = times[i]

print(f"NEURON {getattr(nrn, '__version__', '9.x')} "
      f"(pasivo tau=20ms R=100MOhm, 250pA)")
print(f"v(10ms): NEURON={neuron_v10:.3f} mV Soma={soma_v10:.3f} mV "
      f"diff={abs(neuron_v10 - soma_v10):.3f} mV")
print(f"cruce -55mV: NEURON={neuron_cross:.3f} ms Soma={soma_cross:.3f} ms "
      f"diff={abs(neuron_cross - soma_cross):.3f} ms")
ok = (abs(neuron_v10 - soma_v10) <= 0.15
      and abs(neuron_cross - soma_cross) <= 0.25)
print("OK" if ok else "DIFERENCIA FUERA DE TOLERANCIA")
