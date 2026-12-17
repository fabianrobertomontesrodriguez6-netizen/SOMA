"""Prototipo: ¿deduce combinaciones que nunca ha visto? (ola en curso)

Uso, desde la raiz: C="[(6,.5)]" K=1 RD=12 python3 benchmarks/proto_combinaciones.py
C: (palabras por ranura, fraccion enseñada); K: recompensa; RD: rondas."""
import tempfile,sys,os,subprocess,random,statistics as st
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,os.getcwd()); S = tempfile.mkdtemp(prefix="soma_gen_")
from src.soma.vm_codegen import soma_vm_text
K=float(os.environ.get('K','1')); RD=int(os.environ.get('RD','12')); M=float(os.environ.get('M','6')); T=float(os.environ.get('T','1')); FRENO=int(os.environ.get('FRENO','0'))
def prog(seed,n,frac,slots):
    r=random.Random(seed); A=list(range(n)); B=list(range(n)); pa=A[:]; pb=B[:]; r.shuffle(pa); r.shuffle(pb)
    allc=[(a,b) for a in A for b in B]; r.shuffle(allc)
    # entrenamiento: cada palabra aparece al menos una vez
    train=[(i,(i+1)%n) for i in range(n)]; rest=[c for c in allc if c not in train]; k=max(0,int(frac*n*n)-n); train+=rest[:k]; test=rest[k:]
    f=lambda L:"["+", ".join(f"[{a}, {n+b}, {2*n+pa[a]}, {3*n+pb[b]}]" for a,b in L)+"]"
    return "neuron LIF { i_ext: 0pA }\n"*(4*n)+f"""launch {{ dt 0.1 }}
semilla({seed}) aprender_con_recompensa(200)
g1 = [] g2 = [] para i en rango({n}) {{ agregar(g1, {2*n} + i) agregar(g2, {3*n} + i) }}
para i en rango({2*n}) {{ para j en rango({2*n}, {4*n}) {{ fijar_peso(conectar(i, j, 20), 0.2) }} }}
para g en [g1, g2] {{ para i en g {{ para j en g {{ si i != j y {FRENO} {{ conectar(i, j, -60) }} }} }} }}
fn gana(g, antes) {{ mejor = -1 m = 0 para j en g {{ k = spikes(j) - antes[j] si k == m {{ mejor = -1 }} si k > m {{ m = k mejor = j }} }} retorna mejor }}
fn holgura(g, antes, buena) {{ rival = 0 para j en g {{ si j != buena {{ rival = max(rival, spikes(j) - antes[j]) }} }} retorna spikes(buena) - antes[buena] - rival }}
fn empuja(c, x) {{ para j en rango({2*n}, {4*n}) {{ si j == c[2] o j == c[3] {{ excitar j con 300 * x }} sino {{ excitar j con -1500 * x }} }} }}
fn ver(c, ayuda) {{ pensar 600 antes = {{}} para j en rango({2*n}, {4*n}) {{ antes[j] = spikes(j) }}
  excitar c[0] con 300 excitar c[1] con 300 pensar 10 si ayuda {{ empuja(c, 1) }} pensar 990
  excitar c[0] con -300 excitar c[1] con -300 si ayuda {{ empuja(c, -1) }}
  retorna [(gana(g1, antes) == c[2]) + (gana(g2, antes) == c[3]), min(holgura(g1, antes, c[2]), holgura(g2, antes, c[3]))] }}
vistos = {f(train)} nuevos = {f(test)}
fn nota(l) {{ bien = 0 para c en l {{ bien = bien + (ver(c, 0)[0] == 2) }} retorna bien / longitud(l) }}
imprimir(nota(nuevos))
para ronda en rango({RD}) {{ para c en vistos {{ h = ver(c, 0)[1] si h < {M} {{ recompensar(-{K}) ver(c, 1) recompensar({K} * {T}) }} }} }}
imprimir(nota(vistos), nota(nuevos))
"""
def run(a):
    f=f"{S}/g_{'_'.join(map(str,a))}.txt"; open(f,"w").write(soma_vm_text(prog(*a))); o=subprocess.run(["build/soma_sim","vm",f],capture_output=True,text=True); os.remove(f)
    assert o.returncode==0,o.stderr; return list(map(float,o.stdout.split()))
for n,fr in eval(os.environ.get('C', '[(6,.5)]')):
    with ThreadPoolExecutor(2) as e: R=list(e.map(run,[(s,n,fr,2) for s in range(int(os.environ.get('DESDE','1')),int(os.environ.get('DESDE','1'))+int(os.environ.get('CUANTAS','8')))]))
    print(f"{n}x{n}={n*n} combinaciones, enseñadas {max(n,int(fr*n*n))}: no vistas ANTES {100*st.mean(x[0] for x in R):.0f}% | vistas {100*st.mean(x[1] for x in R):.0f}% | NO VISTAS {100*st.mean(x[2] for x in R):.0f}% (min {100*min(x[2] for x in R):.0f})",flush=True)
