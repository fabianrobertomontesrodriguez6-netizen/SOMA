"""Compara modelos de whisper con tu voz: exactitud y velocidad.

Graba primero las frases con tu voz (benchmarks/grabar_voz.sh) y despues:

    python3 benchmarks/bench_voz.py                 # todos los modelos de modelos/
    python3 benchmarks/bench_voz.py A.bin B.bin     # solo esos

Por cada modelo transcribe todas las grabaciones en un solo proceso
(build/bench_voz carga el modelo una vez) y las puntua contra las frases
de benchmarks/frases_voz.txt. DETALLE=1 lista cada frase. La puntuacion
ignora mayusculas y puntuacion; «parecido» es la similitud media (0 a 1)
con la mejor forma valida de la frase.
"""
import difflib
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "grabaciones"


def normaliza(s):
    return " ".join(re.sub(r"[^\w\s]", " ", s.lower()).split())


def frases():
    """{numero: [formas validas]} de frases_voz.txt."""
    out = {}
    frases_txt = (ROOT / "benchmarks" / "frases_voz.txt").read_text(encoding="utf-8")
    for i, linea in enumerate((x for x in frases_txt.splitlines()
                               if x.strip() and not x.startswith("#")), 1):
        out[i] = [normaliza(x) for x in linea.split(" | ")]
    return out


def main():
    modelos = sys.argv[1:] or sorted(
        (str(p) for p in (ROOT / "modelos").glob("*.bin") if p.stat().st_size),
        key=lambda p: os.path.getsize(p))
    if not modelos:
        print("no hay modelos en modelos/ (make modelos)")
        return 1
    wavs = sorted(DIR.glob("[0-9][0-9].wav"))
    if not wavs:
        print("no hay grabaciones: bash benchmarks/grabar_voz.sh")
        return 1
    esperado = frases()
    faltan = [w for w in wavs if int(w.stem) not in esperado]
    if faltan:
        print("sin frase esperada (se saltan):", ", ".join(w.name for w in faltan))
        wavs = [w for w in wavs if int(w.stem) in esperado]
    subprocess.run(["make", "-s", "-C", str(ROOT), "build/bench_voz"], check=True)

    detalle = os.environ.get("DETALLE")
    print(f"{len(wavs)} grabaciones")
    print(f"{'modelo':28} {'exactas':>8} {'parecido':>9} {'transcribe':>11} {'carga':>7}")
    for modelo in modelos:
        env = dict(os.environ, SOMA_WHISPER_MODEL=modelo)
        r = subprocess.run([str(ROOT / "build" / "bench_voz")]
                           + [str(w) for w in wavs],
                           capture_output=True, text=True, env=env)
        if r.returncode != 0:
            print(f"{Path(modelo).name:28} fallo: {r.stderr.strip()[-300:]}")
            continue
        carga, total, punt = 0.0, 0.0, []
        for wav, linea in zip(wavs, r.stdout.splitlines()):
            if linea.startswith("carga\t"):
                break
            _seg, ms, texto = linea.split("\t", 2)
            total += float(ms) / 1000
            opciones = esperado[int(wav.stem)]
            got = normaliza(texto)
            mejor = max(difflib.SequenceMatcher(None, got, e).ratio()
                        for e in opciones)
            punt.append((mejor, wav.stem, texto, opciones[0]))
        for linea in r.stdout.splitlines():
            if linea.startswith("carga\t"):
                carga = float(linea.split("\t")[1]) / 1000
        exactas = sum(p[0] == 1 for p in punt) / len(punt)
        print(f"{Path(modelo).name:28} {100 * exactas:7.0f} % "
              f"{sum(p[0] for p in punt) / len(punt):9.2f} {total:10.1f} s {carga:6.1f} s")
        if detalle:
            for mejor, nombre, texto, esperada in sorted(punt):
                if mejor < 1:
                    print(f"  {nombre}: dijo «{texto.strip()}» — esperaba «{esperada}» "
                          f"({mejor:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
