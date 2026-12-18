"""Mide si el dialogo deduce planes de varios pasos que no le han enseñado.

Le enseña planes como «haz te» = «hierve agua ; echa te ; sirve la taza» y
«compra pan» = «ve a la tienda ; compra pan ; vuelve a casa» (cada verbo y
cada objeto, dos veces), 3 rondas como un usuario que corrige solo al fallar,
y le pide los planes que nunca vio («haz pan»). Cuenta un plan solo si sale
entero, palabra por palabra. Los pasos tienen largos distintos, asi que el
objeto cae en otra posicion absoluta segun el verbo: solo se deduce si la
posicion cuenta dentro de cada paso.

Uso, desde la raiz: N=4 SEMILLAS=0-3 python3 benchmarks/bench_planes.py
(SEMILLAS acepta 0-3 o 4,5,9). LIB=fichero usa otro lib/aprende.soma (p. ej.
el de antes de los planes, para comparar). VER=1 muestra por stderr los planes
nunca vistos que fallan."""
import tempfile, sys, os, subprocess, random, shutil, statistics as st
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.getcwd())
from src.soma.vm_codegen import soma_vm_text

S = tempfile.mkdtemp(prefix="soma_planes_")
demo = S + "/dialogo.soma"
shutil.copy(os.environ.get("DEMO", "examples/vm_dialogo_aprende_demo.soma"), demo)
# import busca primero junto al programa: asi se puede cambiar la biblioteca.
shutil.copy(os.environ.get("LIB", "lib/aprende.soma"), S + "/aprende.soma")
open(S + "/dlg.txt", "w").write(soma_vm_text(open(demo).read(), path=demo))
VERBOS = [("haz", "hierve agua ; echa {} ; sirve la taza"),
          ("compra", "ve a la tienda ; compra {} ; vuelve a casa"),
          ("guarda", "abre el armario ; mete {} ; cierra"),
          ("lava", "abre el grifo de la cocina ; lava {} ; seca {}"),
          ("trae", "levantate ; coge {} ; dame {}"),
          ("pesa", "saca la balanza ; pon {} encima ; lee el peso")]
OBJETOS = ["te", "cafe", "pan", "leche", "arroz", "fruta"]


def semillas(texto):
    if "-" in texto:
        a, b = map(int, texto.split("-"))
        return list(range(a, b + 1))
    return [int(x) for x in texto.split(",")]


def run(a):
    seed, n = a
    r = random.Random(seed)
    ve = r.sample(VERBOS, n)
    ob = r.sample(OBJETOS, n)
    vistos = [(i, i) for i in range(n)] + [(i, (i + 1) % n) for i in range(n)]
    nuevos = [(i, j) for i in range(n) for j in range(n) if (i, j) not in vistos]
    plan = lambda i, j: (ve[i][0] + " " + ob[j], ve[i][1].format(ob[j], ob[j]))
    p = subprocess.Popen([os.path.abspath("build/soma_sim"), "vm", S + "/dlg.txt"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         text=True, bufsize=1, cwd=S)
    p.stdout.readline()

    def say(t):
        p.stdin.write(t + "\n")
        p.stdin.flush()
        return p.stdout.readline().strip()

    for _ in range(3):
        orden = vistos[:]
        r.shuffle(orden)
        for i, j in orden:
            q, ans = plan(i, j)
            say("bien" if say(q) == ans else "no: " + ans)
    if os.environ.get("DORMIR"):
        say("duerme")   # una noche entre aprender y examinarse
    vis = sum(say(plan(i, j)[0]) == plan(i, j)[1] for i, j in vistos)
    nue = 0
    for i, j in nuevos:
        dicho = say(plan(i, j)[0])
        nue += dicho == plan(i, j)[1]
        if os.environ.get("VER") and dicho != plan(i, j)[1]:
            print(f"  {plan(i, j)[0]}: {dicho!r}", file=sys.stderr)
    p.stdin.write("adios\n")
    p.stdin.close()
    p.wait()
    return vis / len(vistos), nue / len(nuevos)


n = int(os.environ.get("N", "4"))
lista = semillas(os.environ.get("SEMILLAS", "0-3"))
with ThreadPoolExecutor(4) as e:
    R = list(e.map(run, [(s, n) for s in lista]))
print(f"{n}x{n}, {len(lista)} semillas | vistos {round(100 * st.mean(x[0] for x in R))} %"
      f" | nunca vistos {round(100 * st.mean(x[1] for x in R))} %"
      f" (min {round(100 * min(x[1] for x in R))}, azar {round(100 / n / n)} %)")
print("por semilla (nunca vistos):", [round(100 * x[1]) for x in R])
