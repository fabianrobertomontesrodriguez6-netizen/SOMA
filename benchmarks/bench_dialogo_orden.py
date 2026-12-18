"""Mide si el dialogo distingue el orden de las palabras.

Le enseña parejas de frases con las mismas palabras en otro orden y otra
respuesta («ana ve a juan» = «juan», «juan ve a ana» = «ana»), 3 rondas como
un usuario que corrige solo al fallar, y examina todas. Sin tener en cuenta el
orden no pasaria del 50 %: las dos frases de una pareja serian la misma.

Uso, desde la raiz: K=3 SEMILLAS=0-3 python3 benchmarks/bench_dialogo_orden.py
(K parejas, 2K frases). DEMO cambia el programa."""
import tempfile, sys, os, subprocess, random, statistics as st
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.getcwd())
from src.soma.vm_codegen import soma_vm_text

S = tempfile.mkdtemp(prefix="soma_orden_")
DEMO = os.environ.get("DEMO", "examples/vm_dialogo_aprende_demo.soma")
open(S + "/dlg.txt", "w").write(soma_vm_text(open(DEMO).read(), path=DEMO))
NOMBRES = ["ana", "juan", "luis", "eva", "pablo", "marta", "sara", "pedro"]
VERBOS = ["ve", "llama", "sigue", "ayuda", "busca", "saluda"]


def semillas(texto):
    if "-" in texto:
        a, b = map(int, texto.split("-"))
        return list(range(a, b + 1))
    return [int(x) for x in texto.split(",")]


def run(a):
    seed, k = a
    r = random.Random(seed)
    frases = []
    for _ in range(k):
        x, y = r.sample(NOMBRES, 2)
        v = r.choice(VERBOS)
        frases += [(f"{x} {v} a {y}", y), (f"{y} {v} a {x}", x)]
    p = subprocess.Popen(["build/soma_sim", "vm", S + "/dlg.txt"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         text=True, bufsize=1)
    p.stdout.readline()

    def say(t):
        p.stdin.write(t + "\n")
        p.stdin.flush()
        return p.stdout.readline().strip()

    for _ in range(3):
        orden = frases[:]
        r.shuffle(orden)
        for q, ans in orden:
            say("bien" if say(q) == ans else "no: " + ans)
    if os.environ.get("DORMIR"):
        say("duerme")   # una noche entre aprender y examinarse
    bien = sum(say(q) == ans for q, ans in frases)
    p.stdin.write("adios\n")
    p.stdin.close()
    p.wait()
    return bien / len(frases)


k = int(os.environ.get("K", "3"))
lista = semillas(os.environ.get("SEMILLAS", "0-3"))
with ThreadPoolExecutor(4) as e:
    R = list(e.map(run, [(s, k) for s in lista]))
print(f"{k} parejas, {len(lista)} semillas | examen {round(100 * st.mean(R))} %"
      f" (min {round(100 * min(R))}; sin orden, 50 % como mucho)")
print("por semilla:", [round(100 * x) for x in R])
