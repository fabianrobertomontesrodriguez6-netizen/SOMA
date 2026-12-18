"""Mide como escala el dialogo que aprende: tiempo de cada leccion y aciertos
segun cuantas frases sabe ya.

Genera N preguntas de 2-3 palabras con respuestas de 1-3 palabras a partir de
un vocabulario fijo (las palabras se repiten entre frases, como en una
conversacion real), las enseña en 2 rondas corrigiendo solo los fallos y
examina todas al final. Imprime el tiempo medio por leccion en cada cuarto de
la primera ronda (como crece el coste al saber mas), el total y el examen.

Uso, desde la raiz: N=16,32 SEMILLAS=0-1 python3 benchmarks/bench_escala.py
DEMO cambia el programa (por defecto examples/vm_dialogo_aprende_demo.soma);
BIN, el binario de la VM. DORMIR=1 manda «duerme» tras el examen y examina
otra vez: tiempo de dormir y aciertos despues."""
import os, sys, time, random, subprocess, tempfile, statistics as st
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.getcwd())
from src.soma.vm_codegen import soma_vm_text

DEMO = os.environ.get("DEMO", "examples/vm_dialogo_aprende_demo.soma")
S = tempfile.mkdtemp(prefix="soma_escala_")
open(S + "/dlg.txt", "w").write(soma_vm_text(open(DEMO).read(), path=DEMO))
BIN = os.path.abspath(os.environ.get("BIN", "build/soma_sim"))

PREGUNTA = ["que", "como", "donde", "cuando", "quien", "dime", "sabes", "tienes",
            "quieres", "puedes", "hay", "es"]
TEMA = ["casa", "perro", "gato", "agua", "luz", "mesa", "libro", "cielo", "mar",
        "pan", "coche", "tren", "flor", "sol", "luna", "nube", "rio", "monte",
        "camino", "puerta", "silla", "reloj", "radio", "fuego"]
RESPUESTA = ["si", "no", "claro", "nunca", "mucho", "poco", "siempre", "luego",
             "rojo", "azul", "verde", "grande", "lejos", "cerca", "arriba",
             "abajo", "dentro", "fuera", "hoy", "manana", "ayer", "tal", "vez",
             "bien", "mal", "facil"]


def frases(seed, n):
    r = random.Random(seed)
    vistas, lista = set(), []
    while len(lista) < n:
        q = r.sample(PREGUNTA, 1) + r.sample(TEMA, r.choice([1, 2]))
        if " ".join(q) in vistas:
            continue
        vistas.add(" ".join(q))
        lista.append((" ".join(q), " ".join(r.sample(RESPUESTA, r.choice([1, 2, 3])))))
    return lista


def semillas(texto):
    if "-" in texto:
        a, b = map(int, texto.split("-"))
        return list(range(a, b + 1))
    return [int(x) for x in texto.split(",")]


def run(a):
    seed, n = a
    ps = frases(seed, n)
    r = random.Random(seed + 1000)
    p = subprocess.Popen([BIN, "vm", S + "/dlg.txt"], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True, bufsize=1, cwd=S)
    p.stdout.readline()

    def say(t):
        p.stdin.write(t + "\n")
        p.stdin.flush()
        return p.stdout.readline().strip()

    t0 = time.time()
    por_leccion = []
    for ronda in range(2):
        orden = ps[:]
        if ronda:
            r.shuffle(orden)
        for q, ans in orden:
            dicho = say(q)
            a0 = time.time()
            say("bien" if dicho == ans else "no: " + ans)
            if ronda == 0:
                por_leccion.append(time.time() - a0)
    examen = sum(say(q) == ans for q, ans in ps)
    total = time.time() - t0
    sueno = despues = None
    if os.environ.get("DORMIR"):
        a0 = time.time()
        say("duerme")
        sueno = time.time() - a0
        despues = sum(say(q) == ans for q, ans in ps) / n
    p.stdin.write("adios\n")
    p.stdin.close()
    p.wait()
    cuarto = max(1, n // 4)
    cuartos = [st.mean(por_leccion[i:i + cuarto]) for i in range(0, n, cuarto)][:4]
    return total, examen / n, cuartos, sueno, despues


for n in map(int, os.environ.get("N", "16").split(",")):
    lista = semillas(os.environ.get("SEMILLAS", "0-1"))
    with ThreadPoolExecutor(min(4, len(lista))) as e:
        R = list(e.map(run, [(s, n) for s in lista]))
    print(f"{n} frases, {len(lista)} semillas | total {st.mean(x[0] for x in R):.0f} s"
          f" | examen {100 * st.mean(x[1] for x in R):.0f} % (min {100 * min(x[1] for x in R):.0f})"
          f" | s por leccion por cuartos {[round(st.mean(x[2][i] for x in R), 2) for i in range(4)]}"
          + (f" | dormir {st.mean(x[3] for x in R):.0f} s -> examen {100 * st.mean(x[4] for x in R):.0f} %"
             f" (min {100 * min(x[4] for x in R):.0f})" if R[0][3] is not None else ""),
          flush=True)
