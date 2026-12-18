"""Mide el dialogo que aprende: enseña N frases, 3 rondas, y examina.

Uso, desde la raiz: N=6,10 DESDE=0 python3 benchmarks/bench_dialogo_aprende.py
(4 semillas desde DESDE). Con 16 frases tarda varios minutos."""
import tempfile,sys,os,subprocess,random,statistics as st
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,os.getcwd()); S = tempfile.mkdtemp(prefix="soma_dlg_")
from src.soma.vm_codegen import soma_vm_text
open(S+"/dlg.txt","w").write(soma_vm_text(open(os.environ.get("DEMO","examples/vm_dialogo_aprende_demo.soma")).read()))
P=[("hola","buenos días"),("qué tal","muy bien"),("adiós amigo","hasta pronto"),("cómo te llamas","me llamo Soma"),("qué comes","electricidad"),("dónde vives","en tu ordenador"),
("te gusta el café","prefiero los spikes"),("te gusta la música","mucho"),("cuéntame un chiste","no sé ninguno"),("hola amigo","hola compañero"),("qué es una neurona","una célula que dispara"),("qué es un spike","un pulso eléctrico"),
("cuántos años tienes","acabo de nacer"),("tienes amigos","tú"),("buenas noches","que descanses"),("te gusta el té","ni fu ni fa")]
def run(a):
    seed,n,rounds=a; r=random.Random(seed); ps=r.sample(P,n); L=[]
    for _ in range(rounds):
        o=ps[:]; r.shuffle(o)
        for q,ans in o: L+=[("?",q,ans)]
    # dialogo interactivo: corrige solo cuando falla
    p=subprocess.Popen(["build/soma_sim","vm",S+"/dlg.txt"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1); p.stdout.readline()
    def say(t,reply=True): p.stdin.write(t+"\n"); p.stdin.flush(); return p.stdout.readline().strip() if reply else None
    hits=[0]*rounds
    for i,(_,q,ans) in enumerate(L):
        got=say(q)
        if got==ans: hits[i//n]+=1; say("bien")
        else: say("no: "+ans)
    ex=sum(say(q)==ans for q,ans in ps); p.stdin.write("adios\n"); p.stdin.close(); p.wait()
    return [h/n for h in hits],ex/n
for n in map(int,(os.environ.get("N") or "6,10,16").split(",")):
    with ThreadPoolExecutor(4) as e: R=list(e.map(run,[(s,n,3) for s in range(int(os.environ.get("DESDE","0")),int(os.environ.get("DESDE","0"))+4)]))
    print(n,"frases | aciertos por ronda",[round(100*st.mean(x[0][i] for x in R)) for i in range(3)],"| examen final",round(100*st.mean(x[1] for x in R)),"min",round(100*min(x[1] for x in R)),flush=True)
