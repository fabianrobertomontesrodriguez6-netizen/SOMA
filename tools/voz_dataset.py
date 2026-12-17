#!/usr/bin/env python3
"""Prepara un conjunto de datos para entrenar una voz Piper con tu voz.

Corta una grabacion larga por sus pausas en frases de 2 a 12 s, las deja en
mono a 22 050 Hz y 16 bits y las transcribe con whisper (small, contexto
completo: lo mas preciso). Resultado en formato LJSpeech, el que usa el
entrenamiento de Piper:

    SALIDA/wavs/0001.wav ...
    SALIDA/metadata.csv      0001.wav|texto   (revisalo: el texto debe ser exacto)

Uso:
    python3 tools/voz_dataset.py GRABACION [SALIDA]   # SALIDA: grabaciones/dataset_voz

Necesita ffmpeg y build/bench_voz (`make build/bench_voz`).
"""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RATE = 22050
MIN_S, OBJ_S, MAX_S = 2.0, 4.0, 12.0  # duracion de cada frase
MARGEN_S = 0.15                       # silencio que se deja a cada lado
RUIDO_DB, PAUSA_S = -35, 0.3          # que cuenta como pausa


def silencios(src):
    """Pausas (inicio, fin) en segundos y duracion total."""
    r = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(src), "-af",
         f"silencedetect=noise={RUIDO_DB}dB:d={PAUSA_S}", "-f", "null", "-"],
        capture_output=True, text=True, check=True)
    ini = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", r.stderr)]
    fin = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", r.stderr)]
    dur = re.search(r"Duration: (\d+):(\d+):([\d.]+)", r.stderr)
    total = int(dur[1]) * 3600 + int(dur[2]) * 60 + float(dur[3])
    if len(fin) < len(ini):           # acaba en silencio
        fin.append(total)
    return list(zip(ini, fin)), total


def frases(pausas, total):
    """Tramos de voz entre pausas, unidos hasta OBJ_S y sin pasar de MAX_S."""
    voz = []
    prev = 0.0
    for a, b in pausas:
        if a > prev:
            voz.append((prev, a))
        prev = b
    if prev < total:
        voz.append((prev, total))
    out = []
    cur = None
    for a, b in voz:
        if cur is None:
            cur = [a, b]
        elif b - cur[0] <= MAX_S and cur[1] - cur[0] < OBJ_S:
            cur[1] = b
        else:
            out.append(cur)
            cur = [a, b]
    if cur is not None:
        out.append(cur)
    # sin frases sueltas demasiado cortas o largas (se descartan)
    return [(max(0.0, a - MARGEN_S), min(total, b + MARGEN_S))
            for a, b in out if MIN_S <= b - a <= MAX_S]


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "grabaciones" / "dataset_voz"
    bench = ROOT / "build" / "bench_voz"
    subprocess.run(["make", "-s", "-C", str(ROOT), "build/bench_voz"], check=True)
    wavs = dst / "wavs"
    if wavs.exists():
        shutil.rmtree(wavs)
    wavs.mkdir(parents=True)

    pausas, total = silencios(src)
    tramos = frases(pausas, total)
    print(f"{total:.0f} s de audio -> {len(tramos)} frases "
          f"({sum(b - a for a, b in tramos):.0f} s utiles)")
    nombres = []
    for i, (a, b) in enumerate(tramos, 1):
        nombre = f"{i:04d}"
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{a:.3f}",
             "-to", f"{b:.3f}", "-i", str(src), "-ac", "1", "-ar", str(RATE),
             "-c:a", "pcm_s16le", str(wavs / f"{nombre}.wav")], check=True)
        nombres.append(nombre)

    env = dict(os.environ, SOMA_VOZ_COMPLETO="1")
    r = subprocess.run([str(bench)] + [str(wavs / f"{n}.wav") for n in nombres],
                       capture_output=True, text=True, env=env)
    if r.returncode != 0:
        print("whisper fallo:", r.stderr[-1500:])
        return 1
    lineas = [x.split("\t") for x in r.stdout.splitlines()
              if not x.startswith("carga\t")]
    vacias = 0
    with open(dst / "metadata.csv", "w", encoding="utf-8") as meta:
        for nombre, (seg, _ms, texto) in zip(nombres, lineas):
            texto = " ".join(texto.replace("|", " ").split())
            if not texto:
                vacias += 1
                (wavs / f"{nombre}.wav").unlink()
                continue
            meta.write(f"{nombre}.wav|{texto}\n")
    print(f"{len(nombres) - vacias} frases en {dst}/metadata.csv "
          f"({vacias} sin texto descartadas). Revisa el texto antes de entrenar.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
