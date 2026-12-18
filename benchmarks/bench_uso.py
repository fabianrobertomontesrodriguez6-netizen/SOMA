"""Mide si dormir refuerza lo que se usa: tras aprender 24 frases, preguntar
6 a menudo, dormir, aprender 24 mas (interferencia) y dormir otra vez, compara
los aciertos de las usadas con los de las no usadas.

Uso, desde la raiz: SEMILLAS=40-47 python3 benchmarks/bench_uso.py
MAS_POR_USO=N prueba otro margen extra por uso (lib/aprende.soma, 0 por
defecto). Resultado (2026-12-18, semillas 40-47): sin margen, usadas 92 % y no
usadas 94 %; con 4, 90/94; con 10, 94/97 (sin efecto propio de lo usado)."""
import os, sys, random, re, shutil, subprocess, tempfile, statistics as st
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.getcwd())
from src.soma.vm_codegen import soma_vm_text

S = tempfile.mkdtemp(prefix="soma_uso_")
shutil.copy("examples/vm_dialogo_aprende_demo.soma", S + "/demo.soma")
lib = open("lib/aprende.soma").read()
if os.environ.get("MAS_POR_USO"):
    lib = re.sub(r"^MAS_POR_USO = \d+", "MAS_POR_USO = " + os.environ["MAS_POR_USO"],
                 lib, flags=re.M)
open(S + "/aprende.soma", "w").write(lib)   # import busca junto al programa
open(S + "/dlg.txt", "w").write(soma_vm_text(open(S + "/demo.soma").read(),
                                             path=S + "/demo.soma"))
# Las mismas frases que bench_escala.py
_src = open("benchmarks/bench_escala.py").read()
exec(_src[_src.index("PREGUNTA = "):_src.index("def semillas")])


def run(seed):
    ps = frases(seed, 48)
    a, b = ps[:24], ps[24:]
    usadas = random.Random(seed).sample(a, 6)
    p = subprocess.Popen([os.path.abspath("build/soma_sim"), "vm", S + "/dlg.txt"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                         bufsize=1, cwd=S)
    p.stdout.readline()

    def say(t):
        p.stdin.write(t + "\n")
        p.stdin.flush()
        return p.stdout.readline().strip()

    def ensena(lista):
        for _ in range(2):
            for q, ans in lista:
                say("bien" if say(q) == ans else "no: " + ans)

    ensena(a)
    for _ in range(4):
        for q, _ans in usadas:
            say(q)
    say("duerme")
    ensena(b)
    say("duerme")
    u = sum(say(q) == ans for q, ans in usadas) / len(usadas)
    resto = [x for x in a if x not in usadas]
    n = sum(say(q) == ans for q, ans in resto) / len(resto)
    p.stdin.write("adios\n")
    p.stdin.close()
    p.wait()
    return u, n


texto = os.environ.get("SEMILLAS", "40-47")
a_, b_ = map(int, texto.split("-")) if "-" in texto else (int(texto), int(texto))
with ThreadPoolExecutor(4) as e:
    R = list(e.map(run, range(a_, b_ + 1)))
print(f"usadas {100 * st.mean(x[0] for x in R):.0f} % | no usadas "
      f"{100 * st.mean(x[1] for x in R):.0f} % | por semilla (usadas) "
      f"{[round(100 * x[0]) for x in R]}")
