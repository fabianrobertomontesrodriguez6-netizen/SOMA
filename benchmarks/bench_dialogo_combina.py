"""Mide si el dialogo deduce combinaciones que no le han enseñado.

Le enseña «perro rojo» = «red dog» y otras parejas animal-color (cada animal y
cada color, dos veces), 3 rondas como un usuario que corrige solo al fallar, y
le pregunta por las parejas que nunca vio. Por azar acertaria 1 de cada N*N.

Uso, desde la raiz: N=4 SEMILLAS=0-3 python3 benchmarks/bench_dialogo_combina.py
(SEMILLAS acepta 0-3 o 4,5,9). DEMO cambia el programa."""
import tempfile, sys, os, subprocess, random, statistics as st
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.getcwd())
from src.soma.vm_codegen import soma_vm_text

S = tempfile.mkdtemp(prefix="soma_comb_")
DEMO = os.environ.get("DEMO", "examples/vm_dialogo_aprende_demo.soma")
open(S + "/dlg.txt", "w").write(soma_vm_text(open(DEMO).read(), path=DEMO))
ANIMALES = [("perro", "dog"), ("gato", "cat"), ("pájaro", "bird"),
            ("caballo", "horse"), ("pez", "fish"), ("vaca", "cow")]
COLORES = [("rojo", "red"), ("azul", "blue"), ("verde", "green"),
           ("negro", "black"), ("blanco", "white"), ("gris", "grey")]


def semillas(texto):
    if "-" in texto:
        a, b = map(int, texto.split("-"))
        return list(range(a, b + 1))
    return [int(x) for x in texto.split(",")]


def run(a):
    seed, n = a
    r = random.Random(seed)
    an = r.sample(ANIMALES, n)
    co = r.sample(COLORES, n)
    vistos = [(i, i) for i in range(n)] + [(i, (i + 1) % n) for i in range(n)]
    nuevos = [(i, j) for i in range(n) for j in range(n) if (i, j) not in vistos]
    frase = lambda i, j: (an[i][0] + " " + co[j][0], co[j][1] + " " + an[i][1])
    p = subprocess.Popen(["build/soma_sim", "vm", S + "/dlg.txt"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         text=True, bufsize=1)
    p.stdout.readline()

    def say(t):
        p.stdin.write(t + "\n")
        p.stdin.flush()
        return p.stdout.readline().strip()

    for _ in range(3):
        orden = vistos[:]
        r.shuffle(orden)
        for i, j in orden:
            q, ans = frase(i, j)
            say("bien" if say(q) == ans else "no: " + ans)
    if os.environ.get("DORMIR"):
        say("duerme")   # una noche entre aprender y examinarse
    vis = sum(say(frase(i, j)[0]) == frase(i, j)[1] for i, j in vistos)
    nue = sum(say(frase(i, j)[0]) == frase(i, j)[1] for i, j in nuevos)
    p.stdin.write("adios\n")
    p.stdin.close()
    p.wait()
    return vis / len(vistos), nue / len(nuevos)


n = int(os.environ.get("N", "4"))
lista = semillas(os.environ.get("SEMILLAS", "0-3"))
with ThreadPoolExecutor(4) as e:
    R = list(e.map(run, [(s, n) for s in lista]))
print(f"{n}x{n}, {len(lista)} semillas | vistas {round(100 * st.mean(x[0] for x in R))} %"
      f" | nunca vistas {round(100 * st.mean(x[1] for x in R))} %"
      f" (min {round(100 * min(x[1] for x in R))}, azar {round(100 / n / n)} %)")
print("por semilla (nunca vistas):", [round(100 * x[1]) for x in R])
