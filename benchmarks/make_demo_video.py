#!/usr/bin/env python3
"""Genera assets/demo.mp4: vídeo demo de Soma (~2 min).

Diapositivas renderizadas con PIL (logo, comandos reales y su salida,
gráficos de voltaje y raster generados ejecutando soma_sim), narración
en español con edge-tts si está disponible y montaje con ffmpeg.
Sin audio (si TTS falla) el vídeo sale mudo con los textos en pantalla.

Uso:  make            # compila build/soma_sim
      python3 benchmarks/make_demo_video.py
"""
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "build" / "soma_sim"
LOGO = ROOT / "assets" / "logo.png"
OUT = ROOT / "assets" / "demo.mp4"

W, H = 1280, 720
BG = (11, 16, 32)
FG = (235, 240, 255)
ACCENT = (255, 176, 66)
CYAN = (110, 220, 255)

FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
F_TITLE = ImageFont.truetype(str(FONT_DIR / "DejaVuSans-Bold.ttf"), 44)
F_HEAD = ImageFont.truetype(str(FONT_DIR / "DejaVuSans-Bold.ttf"), 34)
F_BODY = ImageFont.truetype(str(FONT_DIR / "DejaVuSans.ttf"), 26)
F_MONO = ImageFont.truetype(str(FONT_DIR / "DejaVuSansMono.ttf"), 24)


def run_capture(args):
    result = subprocess.run(args, capture_output=True, text=True)
    return result.stdout.strip()


def make_voltage_chart(path):
    """Traza LIF real (soma_sim lif, CSV completo) como PNG."""
    img = Image.new("RGB", (560, 420), (16, 22, 44))
    draw = ImageDraw.Draw(img)
    rows = []
    with open(path) as f:
        next(f)
        for line in f:
            t, v, _spike = line.strip().split(",")
            rows.append((float(t), float(v)))
    if not rows:
        return img
    x0, x1, y0, y1 = 50, 530, 30, 380
    draw.rectangle([x0, y1 - ( -55 - (-80)) / 40 * (y1 - y0), x1,
                    y1 - (-55 - (-80)) / 40 * (y1 - y0)], outline=ACCENT)
    pts = []
    for t, v in rows[::10]:
        x = x0 + (x1 - x0) * t / 100.0
        y = y1 - (v + 80.0) / 40.0 * (y1 - y0)
        pts.append((x, y))
    draw.line(pts, fill=CYAN, width=3)
    draw.text((x0, 5), "v (mV) vs t (ms) - LIF 250 pA", fill=FG, font=F_BODY)
    return img


def make_raster_chart(path):
    """Raster de spikes real (soma_sim network) como PNG."""
    img = Image.new("RGB", (560, 420), (16, 22, 44))
    draw = ImageDraw.Draw(img)
    rows = []
    with open(path) as f:
        next(f)
        for line in f:
            t, n = line.strip().split(",")
            rows.append((float(t), int(n)))
    if not rows:
        return img
    t_max = max(t for t, _ in rows) or 1.0
    n_max = max(n for _, n in rows) or 1
    for t, n in rows[::7]:
        x = 20 + 520 * t / t_max
        y = 400 - 370 * n / n_max
        draw.ellipse([x - 3, y - 3, x + 3, y + 3], fill=CYAN)
    draw.text((20, 5), "raster de spikes - red LIF", fill=FG, font=F_BODY)
    return img


def wrap(draw, text, font, max_width):
    lines = []
    for paragraph in text.split("\n"):
        words = paragraph.split()
        line = ""
        for word in words:
            trial = (line + " " + word).strip()
            if draw.textlength(trial, font=font) <= max_width:
                line = trial
            else:
                lines.append(line)
                line = word
        if line:
            lines.append(line)
    return lines


def render_slide(path, title, body_lines, chart=None, logo=False):
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)
    y = 40
    if logo:
        try:
            logo_img = Image.open(LOGO).convert("RGBA")
            logo_img = logo_img.resize((340, 340), Image.LANCZOS)
            img.paste(logo_img, (60, 60), logo_img)
        except Exception:
            pass
        x_text = 440
    else:
        x_text = 70
    draw.text((x_text, y), title, fill=ACCENT, font=F_HEAD)
    y += 70
    max_w = (W - x_text - 60) if chart is not None else (W - x_text - 70)
    for raw_line in body_lines:
        is_mono = raw_line.startswith("$")
        font = F_MONO if is_mono else F_BODY
        for line in wrap(draw, raw_line, font, max_w):
            draw.text((x_text, y), line, fill=FG, font=font)
            y += 38
    if chart is not None:
        img.paste(chart, (W - 590, 150))
    img.save(path)


def tts_narrate(text, mp3_path):
    tts = shutil.which("edge-tts") or str(Path.home() / ".local/bin/edge-tts")
    if not Path(tts).exists():
        return False
    try:
        subprocess.run(
            [tts, "--voice", "es-ES-AlvaroNeural", "--text", text,
             "--write-media", str(mp3_path)],
            capture_output=True, timeout=90, check=True,
        )
        return mp3_path.exists() and mp3_path.stat().st_size > 0
    except Exception:
        return False


def media_duration(path):
    out = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    )
    try:
        return float(out.stdout.strip())
    except ValueError:
        return 9.0


def main():
    tmp = Path(tempfile.mkdtemp(prefix="soma_demo_"))
    charts = {}
    if BIN.exists():
        v_csv = tmp / "lif.csv"
        subprocess.run([str(BIN), "lif", "--i-ext", "250", "--duration", "100",
                        "--out", str(v_csv)], capture_output=True)
        charts["voltage"] = make_voltage_chart(v_csv)
        r_csv = tmp / "net.csv"
        subprocess.run([str(BIN), "network", "--n", "300", "--p", "0.05",
                        "--duration", "200", "--seed", "3",
                        "--out", str(r_csv)], capture_output=True)
        charts["raster"] = make_raster_chart(r_csv)

    slides = [
        ("Soma", [
            "Simulación neuronal biofísica que compila a C",
            "",
            "Runtime C de alto rendimiento + frontend Python",
            "VM de pila con memoria SQL persistente",
        ], "Soma es un lenguaje para simulación neuronal. Compila a C para "
           "velocidad, y su VM guarda la memoria de los cuerpos entre sesiones.",
        True, None),
        ("Qué es Soma", [
            "• Runtime C: LIF, Izhikevich, AdEx, Hodgkin-Huxley, Multi",
            "• Sinapsis basic/chemical/NMDA/GABA/eléctricas, STDP y triplet",
            "• Redes con balance excitación-inhibición y heterogeneidad",
            "• Frontend .soma → C, y compilador .soma → VM con SQL",
        ], "El núcleo simula neuronas y plasticidad en C. El frontend "
           "permite escribir programas declarativos en archivos soma.",
        False, None),
        ("Una neurona LIF", [
            "$ soma_sim lif --i-ext 250 --duration 100",
            "LIF: 4 spikes en 100.000 ms (dt=0.1000 ms) -> run.csv",
            "",
            "Cada spike resetea el potencial a -75 mV.",
        ], "Una neurona LIF con doscientos cincuenta picoamperios dispara "
           "cuatro veces en cien milisegundos.",
        False, charts.get("voltage")),
        ("Par de neuronas con sinapsis", [
            "$ soma_sim two --kind basic --delay 5 --duration 100",
            "two: pre 4 spikes, post 4 spikes",
            "(primer spike pre=18.400 ms, post=23.400 ms; retardo=5.000 ms)",
            "",
            "El retardo sináptico se respeta al milisegundo.",
        ], "La sinapsis transmite el spike postsináptico con el retardo "
           "programado, cinco milisegundos después.",
        False, None),
        ("Una red de neuronas", [
            "$ soma_sim network --n 1000 --duration 1000",
            "network: 1000 neuronas, 10185 sinapsis",
            "",
            "1000 neuronas durante 1 segundo biológico:",
            "0.65 segundos de CPU en régimen esparso (make bench).",
        ], "La misma maquinaria escala a redes recurrentes de mil neuronas "
           "con plasticidad STDP en cada sinapsis.",
        False, charts.get("raster")),
        ("Escribir en .soma", [
            "neuron LIF { tau_m: 20ms, v_rest: -70mV,",
            "             v_thresh: -55mV, i_ext: 250pA }",
            "launch { duration 100 dt 0.1 }",
            "",
            "$ soma run programa.soma    # compila a C y ejecuta",
            "$ soma vmrun programa.soma  # compila a bytecode VM",
        ], "Los programas se escriben en soma y se ejecutan por la vía C "
           "o por la máquina virtual.",
        False, None),
        ("Memoria y scripts en la VM", [
            "La VM guarda engramas en SQLite y los recupera por similitud.",
            "Los scripts guardados se ejecutan en un proceso hijo",
            "sandboxeado: límites de CPU, timeout y base de datos",
            "en solo lectura.",
            "",
            "$ soma_sim script-run db demo   ->  20",
        ], "Los scripts recuperados de la memoria corren en un proceso "
           "aislado, sin permisos de escritura sobre la base de datos.",
        False, None),
        ("Rendimiento medido", [
            "• Kernel: 8–12 ns por neurona-paso (~120M pasos/s en LIF)",
            "• Red 1000 neuronas × 1 s biológico: 0.65 s de CPU",
            "• Tick con 10^4 neuronas sin sinapsis: 0.16 ms (< 1 ms, H3)",
            "• Comparativa: Soma ≥ NumPy a N=1000, PyTorch en todo lo medido",
        ], "El cuello de botella histórico era la salida de datos; con "
           "salida por eventos, el cómputo domina y rinde cerca del núcleo.",
        False, None),
        ("Gracias", [
            "Código, benchmarks e informes en los repositorios del proyecto.",
            "",
            "soma_sim alive  ->  Soma alive",
        ], "Gracias. El código, los benchmarks y la documentación están "
           "en los repositorios del proyecto.",
        True, None),
    ]

    segments = []
    for idx, (title, body, narration, logo, chart) in enumerate(slides):
        png = tmp / f"slide{idx}.png"
        render_slide(png, title, body, chart=chart, logo=logo)
        mp3 = tmp / f"slide{idx}.mp3"
        seg = tmp / f"seg{idx}.mp4"
        has_audio = tts_narrate(narration, mp3)
        if has_audio:
            dur = media_duration(mp3) + 5.0
            cmd = ["ffmpeg", "-y", "-loop", "1", "-framerate", "30",
                   "-i", str(png), "-i", str(mp3),
                   "-c:v", "libx264", "-preset", "veryfast",
                   "-vf", "scale=1280:720,format=yuv420p",
                   "-c:a", "aac", "-t", f"{dur:.2f}", str(seg)]
        else:
            cmd = ["ffmpeg", "-y", "-loop", "1", "-framerate", "30",
                   "-i", str(png),
                   "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
                   "-c:v", "libx264", "-preset", "veryfast",
                   "-vf", "scale=1280:720,format=yuv420p",
                   "-c:a", "aac", "-t", "9", "-shortest", str(seg)]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"slide {idx} falló:\n{result.stderr[-800:]}", file=sys.stderr)
            return 1
        segments.append(seg)
        print(f"slide {idx}: {title} ({'audio' if has_audio else 'sin audio'})")

    concat_list = tmp / "concat.txt"
    concat_list.write_text(
        "".join(f"file '{seg}'\n" for seg in segments), encoding="utf-8")
    result = subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list),
         "-c", "copy", str(OUT)],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        print(result.stderr[-1200:], file=sys.stderr)
        return 1
    total = media_duration(OUT)
    print(f"OK: {OUT} ({OUT.stat().st_size} bytes, {total:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
