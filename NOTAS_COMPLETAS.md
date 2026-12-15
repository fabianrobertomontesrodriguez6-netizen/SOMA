# Soma — Notas Completas del Proyecto

> Resumen de toda la conversación. Guardado como referencia.

---

## 1. Punto de partida: cómo crear un lenguaje

Las fases clásicas de un lenguaje:

- Análisis léxico (lexer) → tokens
- Análisis sintáctico (parser) → AST
- Análisis semántico → tipos, ámbitos
- Evaluación (intérprete) o generación de código (compilador)

Herramientas útiles: ANTLR, Bison/Yacc, PLY, LALRPOP, Menhir, LLVM, MLIR, Tree-sitter.
Libro de referencia: Crafting Interpreters (Robert Nystrom), gratis online.

Regla clave: empezar con un lenguaje pequeño que funcione, no uno ambicioso a medio hacer.

---

---

## 2. Objetivo: lenguaje para IA "potente y poco consumidor"

| Hito actual | Estado |
|---|---|
| **M1** — un cuerpo guarda y recupera episodios entre dos sesiones distintas | ✅hecho |
| **M2** — red LIF con sinapsis (retardo + AMPA) validada contra el runtime C | ✅hecho: basic y chemical con retardo real, par estable en tests |
| **M3** — consolidación, olvido y script recuperado ejecutado desde la BD | ✅hecho (corte): `MEM_FORGET`/`MEM_CONSOLIDATE` con auditoría, snapshot de red en SQL, sesiones/transacciones SQLite (conflicto al abrir y optimista al commitear), scripts en sandbox con procedencia (padre/autor) y replay muestreado; primitivas de cuerpo en `.soma` compilables a VM; falta embeddings semánticos reales/indexados de §5.5 y el esquema completo del Apéndice B |
| **M4** — frontend Soma: lexer, parser, codegen C, `soma run` end-to-end | ✅hecho: 40 tests de frontend en `make test`; STDP pairwise cableado en el par chemical; VM espeja las 5 topologías y las dinámicas (triplet/BCM/homeostasis/poda) de la vía C; colecciones/comparaciones/globales de §4.7 y monitor `record` en ambas vías |
| **M5** — network + benchmark 1000 neuronas con STDP | ✅hecho: `sim_run_network` + CLI `network` + codegen de red; `make bench`: 1000 neuronas, 1 s biológico en 0.65 s de CPU (actividad esparsa); balance E/I con heterogeneidad e inhibición rápida (preset CV-ISI 0.90, sync 3.5) |

Tensión central: productividad (Python) vs. eficiencia (C++/Rust).

Tensión central: productividad (Python) vs. eficiencia (C++/Rust).

Lecciones de cada lenguaje:

| Lenguaje | Fortaleza | Debilidad |
|---|---|---|
| Python | Ecosistema, productividad | ~315× más lento que C |
| C++ / Rust | Rendimiento máximo | Complejidad, lentitud de desarrollo |
| Julia | Cerca de C con sintaxis Python | Runtime pesado (~224 MiB base) |
| Mojo | Sintaxis Python + MLIR/LLVM | Ecosistema inmaduro |
| DSLs (Anka, RocketLang) | Fiabilidad y eficiencia en nicho | Poco flexibles |

Principios de diseño:

1. Productividad sin coste (compilado, no interpretado)
2. Seguridad y determinismo (ownership sin GC)
3. Eficiencia como característica del lenguaje
4. Interoperabilidad total con Python

---

## 3. ¿Qué lenguaje es el más rápido?

- C, C++ y Rust en la cima. C y C++ empatados; Rust ~9% por detrás en media geométrica.
- Ensamblador es el límite teórico (12× más rápido que C en recursión pura).
- Python es el más lento (~315× más lento que C en cómputo puro).
- Paradoja de la IA: Python domina porque su ecosistema importa más que su velocidad. El trabajo pesado se delega a C/C++/Rust por debajo.

Conclusión para Soma: sustrato de rendimiento = C++/Rust; capa de productividad = Python.

---

## 4. ¿Backend en ensamblador?

Atractivo: rendimiento máximo, control total (ej. llm.asm, 54% más rápido que llama.cpp).
Problemas: portabilidad cero (x86-64 no corre en ARM ni RISC-V), complejidad extrema de compilador, mantenimiento inviable.

Solución pragmática: LLVM/MLIR por defecto + bloques asm puntuales para micro-kernels críticos. Esto es lo que hace HPC real.

---

## 5. Diseño inicial (v0.1) — Enfoque agentes

Características:

- Sintaxis Pythonic
- Rendimiento C++/CUDA (referencia: Mojo, 20–180× más rápido que Python)
- MLIR como backend (portabilidad CPU/GPU/neuromórfico)
- Ownership + lifetimes (sin GC)
- Tipos de tensor nativos
- Memoria semántica persistente (remember, recall, edit, remove)
- Contexto ilimitado (ventana de contexto como memoria virtual: eviction a almacén + page in)
- Interoperabilidad con Python

Sistema de tipos:

- Tipado gradual (dyn + tipos estáticos)
- Tensor[dtype, shape] con verificación estática de formas
- Precisión configurable (int8, fp16, bf16, ternario)

Gestión de contexto ilimitado:

- Ventana activa = RAM (8K tokens)
- Almacén semántico = disco (ilimitado)
- Runtime expulsa (eviction) a fidelidad completa y recupera (page in) bajo demanda
- Políticas: LRU, decaimiento temporal, relevancia

Recuperación híbrida: vectorial (embeddings) + léxica (BM25) + fusión RRF. Algorítmica, no generativa.

---

## 6. Corrección de rumbo (v0.2) — Enfoque neuronal

Error de la v0.1: tratar a la IA como un archivo (memoria, tokens, contexto).

La idea real: Soma debe construir neuronas, sinapsis y redes que simulen tejido nervioso orgánico.

Los cuatro constructos fundamentales:

| Constructo | Qué representa |
|---|---|
| neuron | Unidad de integración y disparo (soma + dendritas + axón) |
| synapse | Unidad de comunicación y plasticidad (hendidura + receptores) |
| network | Tejido conectado (corteza, hipocampo, ganglio) |
| launch | Motor de simulación (el experimento) |

Características de la v0.2:

- Tipos con unidades físicas nativas: mV, pA, ms, Hz, nS, mM, uF/cm2, MΩ·cm2. Análisis dimensional en compilación.

Modelos de neurona:

- LIF (1 variable) — redes grandes
- Izhikevich (2 variables) — dinámica rica
- AdEx (2 variables) — adaptación exponencial
- Hodgkin-Huxley (4 variables) — biofísica de canales
- MultiCompartment — dendritas
- ConductanceBased — sinapsis dependientes de voltaje

Tipos de sinapsis:

- Química (AMPA, NMDA, GABA-A, GABA-B) — liberación de neurotransmisor con cinética tau_rise/tau_decay
- Eléctrica (gap junction) — bidireccional, sin retardo
- Moduladora (dopamina) — modula fuerza de otras sinapsis

Modelos de tiempo:

- Continuo (time-stepped): preciso, costoso
- Dirigido por eventos: O(spikes) vs O(neuronas × pasos)
- Híbrido: sinapsis rápidas en evento, dinámica lenta en continuo

Plasticidad:

- STDP, Triplet STDP, Homeostatic, BCM, Structural Plasticity
- Neuromodulación global (dopamina, serotonina, acetilcolina)
- Plasticidad estructural (formación y poda de sinapsis)

Topología generativa: aleatoria, espacial, mundo pequeño, libre de escala, capas corticales.

Lanzador launch: duración, timestep, solver, modo, estímulos (inject), monitores (record), salida (HDF5/CSV).

Backends: CPU → GPU → Loihi → SpiNNaker.

---

## 7. ¿Esto te acerca a JARVIS?

Respuesta honesta: no directamente.

Por qué:

- JARVIS requiere: razonamiento simbólico, lenguaje natural, aprendizaje masivo, control de herramientas, percepción multimodal, memoria episódica.
- Soma v0.2 solo aporta: simulación biofísica, plasticidad local, eficiencia neuromórfica.

Mito a desmontar: "simular el cerebro con fidelidad hará emerger la inteligencia".

- Blue Brain Project: décadas, ninguna inteligencia emergente.
- Human Brain Project: €1B, ningún AGI.
- Los LLM no simulan neuronas biológicas (transformers, backprop, datos masivos).

Dónde sí brilla Soma:

- Control motor y robótica encarnada (SNN + neuromórfico = milivatios)
- Investigación neurocientífica
- Hardware neuromórfico (Loihi, SpiNNaker)
- Líneas alternativas (predictive coding, active inference, SNN)

Stack real de un JARVIS:

| Capa | Tecnología | ¿Soma? |
|---|---|---|
| Percepción | Multimodal | No |
| Lenguaje/razonamiento | LLM | No |
| Memoria largo plazo | RAG + vectorial | No |
| Planificación | Frameworks de agentes | No |
| Control de herramientas | Function calling | No |
| Control físico | RT SNN + neuromórfico | Sí |
| Simulación neurocientífica | NEURON, Brian2 | Sí |

Conclusión: Soma es una pieza del stack, no el stack. La v0.1 se acercaba más a JARVIS; la v0.2 es más original pero más lejana.

---

## 8. ¿Y si desarrollas todo el stack en Soma?

Técnicamente sí. Requiere rediseñar Soma como lenguaje estratificado con dos paradigmas computacionales:

| Paradigma | Para qué | Modelo |
|---|---|---|
| Biofísico | Control reactivo, neuromórfico, neurociencia | Ecuaciones diferenciales, spikes, eventos |
| Simbólico-estadístico | LLM, percepción, razonamiento | Tensores, backprop, tokens |

Nadie ha unificado estos dos paradigmas en un solo lenguaje. Es un proyecto de investigación publicable.

Stack completo = 7 capas:

- L0 Biofísica
- L1 Control neuromórfico
- L2 Cognición simbólica
- L3 Lenguaje y razonamiento
- L4 Percepción multimodal
- L5 Herramientas y APIs
- L6 Memoria semántica

Costo real: >115,000 años-persona de competencia acumulada. No se compite; se integra.

Estrategia realista:

1. Fase 0: L0+L1 (lo que nadie tiene)
2. Fase 1: integración con Python para el resto
3. Fase 2: unificación de paradigmas (contribución original)
4. Fase 3: expansión según demanda
5. Fase 4: ecosistema

Lección histórica: los lenguajes que intentan ser todo (Lisp machines, Smalltalk) pierden. Los que se integran y especializan (Python, Rust) ganan.

Conclusión: "Todo el stack" es el destino, no el primer paso.

---

## 9. Actitud: "me paso por los cojones lo imposible"

Respuesta desde el respeto y la honestidad:

Tony Stark construyó UNA cosa en la cueva (el reactor arc), no la compañía. Con chatarra y sin internet.

La versión mínima de Soma (el reactor arc):

Un lenguaje para simular SNN que compila a C y corre en CPU. Sin GPU, sin MLIR, sin neuromórfico. Una neurona que dispara, una sinapsis que la excita, un launch que registra spikes.

Incontestable porque:

- NEURON: sintaxis de los 80, compilación horrible
- Brian2: Python + NumPy, lento
- NEST: HPC, no corre en portátil
- Soma mínimo: sintaxis legible + compila a C + rendimiento competitivo + cero dependencias raras

Lo que SÍ puedes hacer en Cuba:

- Portátil con Linux
- gcc o clang
- python3
- Papel y bolígrafo (ecuaciones biofísicas)
- Crafting Interpreters (gratis)
- Brian2 (open source)

Lo que NO puedes hacer (y no importa):

- MLIR/LLVM, CUDA, Loihi, papers de pago, competir con PyTorch

Lo que abre puertas en Brasil:

- Algo funcionando (no un diseño)
- Demos (video, paper, repo)
- Usuarios (neurocientífico, estudiante, comunidad)
- Tesis: "DSL para simulación neuronal biofísica con compilación a C"

La honestidad que se debe:

- No vas a construir JARVIS. Nadie en 10 años.
- No vas a construir "el stack completo". Nadie lo ha hecho.
- No vas a competir con PyTorch. Úsalo.
- SÍ puedes construir una pieza incontestable que abra puertas.

La diferencia entre Tony Stark y un genio frustrado: el foco. Una cosa, perfecta, incontestable. Luego la siguiente.

---

## 10. Plan de construcción paso a paso

Duración: ~12 meses a 1–2 horas diarias.
Entregable final: Soma v0.1 pública (repo, docs, demo, paper corto).

Regla de oro

Cada fase termina con algo que FUNCIONA. No se pasa a la siguiente hasta que la anterior produce un resultado visible.

### FASE 0 — Preparación (Semana 1)

Objetivo: entorno listo y "hola mundo" que compile.
Entregable: repo soma/ con estructura + main.c que imprime "Soma alive".

Estructura:

```
soma/
├── src/
│   ├── soma/              # lenguaje (Python)
│   │   ├── lexer.py
│   │   ├── parser.py
│   │   ├── ast_nodes.py
│   │   └── codegen_c.py
│   ├── runtime/           # runtime en C
│   │   ├── neuron.h/c
│   │   ├── synapse.h/c
│   │   └── main.c
│   └── soma_cli.py
├── examples/
├── tests/
├── Makefile
└── README.md
```

Herramientas necesarias: gcc, python3, make, git.

---

### FASE 1 — Neurona LIF en C puro (Semanas 2–4)

Objetivo: neurona LIF que recibe corriente, integra, dispara.

Entregable: programa en C que simula LIF 100 ms con corriente inyectada y produce tiempos de spike.

Ecuación LIF discreta:

```
v[t+1] = v[t] + (dt / tau_m) * (R_m * I(t) - (v[t] - v_rest))
si v[t+1] >= v_thresh: emit spike, v[t+1] = v_reset
```

API en neuron.h:

```c
typedef struct {
    double tau_m, v_rest, v_thresh, v_reset, r_m;
    double v, i_ext, t_last_spike;
} LIF;

void lif_init(LIF *n, double tau_m, double v_rest, double v_thresh,
              double v_reset, double r_m);
void lif_integrate(LIF *n, double dt);
int  lif_check_spike(LIF *n, double t_now);
```

Validación: con i_ext=250pA debe disparar; con i_ext=0 no.

Semana 4: añadir Izhikevich.

```c
dv = 0.04*v² + 5*v + 140 - u + i_ext
du = a*(b*v - u)
si v >= 30: v = c, u += d
```

Criterio "done": LIF + Izhikevich funcionando, make test pasa, run.csv generado.

---

### FASE 2 — Sinapsis con retardo (Semanas 5–7)

Objetivo: sinapsis que recibe spike presináptico, espera retardo, entrega corriente.

Entregable: dos neuronas conectadas por sinapsis; la segunda dispara con retardo visible.

Sinapsis básica:

```c
typedef struct {
    double delay, conductance, reversal;
    int target_id;
    double pending, delivery_time;
    int scheduled;
} Synapse;
```

Sinapsis química (AMPA) con cinética:

```c
typedef struct {
    double delay, conductance;
    double tau_rise, tau_decay;
    double reversal;
    int target_id;
    double g, g_rise, t_pre_spike;
} ChemicalSynapse;
```

Doble exponencial:

```c
g_rise *= exp(-dt / tau_rise);
g *= exp(-dt / tau_decay);
I_syn = g * (v_post - reversal);
```

Criterio "done": sinapsis básica + química, make test pasa, retardo visible en CSV.

---

### FASE 3 — Parser mínimo (Semanas 8–11)

Objetivo: leer .soma con sintaxis legible y producir AST.

Entregable: soma run examples/two_neurons.soma parsea y muestra AST.

Lexer en Python:

```python
TOKEN_SPEC = [
    ("NUMBER", r"\d+\.?\d*"),
    ("UNIT",   r"(ms|mV|pA|nS|Hz|s|mM)"),
    ("IDENT",  r"[A-Za-z_][A-Za-z0-9_]*"),
    ("LBRACE", r"\{"), ("RBRACE", r"\}"),
    ("COLON",  r":"), ("COMMA", r","),
    ("ARROW",  r"->"), ("EQ", r"="),
]
```

AST (dataclasses):

```python
@dataclass
class Neuron:
    name: str
    params: dict

@dataclass
class Program:
    neurons: list
    synapses: list
    networks: list
```

Parser recursivo: parse_program(), parse_neuron(), parse_synapse(), parse_network().

Codegen C: CodegenC(program).generate() → generated.c → gcc → ejecutable.

Pipeline completo:

```
.soma → lex → parse → AST → codegen C → gcc → ejecutable → run.csv
```

Ejemplo two_neurons.soma:

```soma
neuron LIF {
    tau_m: 20ms
    v_rest: -70mV
    v_thresh: -55mV
    v_reset: -75mV
    r_m: 10MOhm
    i_ext: 250pA
}
```

Criterio "done": soma run compila y corre; errores con línea/columna; 3 ejemplos funcionales.

---

### FASE 4 — Redes y plasticidad (Semanas 12–20)

Objetivo: redes de 10,000 neuronas, STDP, launch completo.

Entregable: Soma v0.0.3 — red que aprende un patrón simple.

Tareas:

- Semanas 12–13: network + conectividad generativa (CSR sparse)
- Semanas 14–15: STDP (cada sinapsis guarda t_pre/t_post, actualiza peso según Δt)
- Semanas 16–17: launch completo (duration, timestep, record, inject, output)
- Semanas 18–19: Plasticidad estructural (poda de sinapsis con peso < umbral)
- Semana 20: Benchmarks (1,000 neuronas, 10,000 sinapsis, 1 s sim < 10 s CPU) + docs

Criterio "done": red 1,000 neuronas simula 1 s en < 10 s CPU; STDP funcional; learning_demo.soma demuestra aprendizaje medible.

---

### FASE 5 — Soma v0.1 pública (Semanas 21–24)

Objetivo: lenguaje enseñable en Brasil.

Entregables:

- Repo público (GitHub)
- README.md con qué es, cómo instalar, cómo correr, rendimiento
- 5 ejemplos funcionales
- Paper corto (4–6 páginas) formato NeurIPS/PLDI workshop
- Video de 2 minutos con neurona disparando

Paper estructura:

1. Introducción (NEURON críptico, Brian2 lento, NEST HPC)
2. Diseño de Soma (sintaxis, unidades, compilación a C)
3. Implementación (lexer, parser, codegen, runtime)
4. Resultados (benchmarks vs Brian2 vs NEURON)
5. Trabajo futuro (GPU, neuromórfico, capa cognitiva)

---

### Calendario resumido

| Mes | Fase | Entregable |
|---|---|---|
| 1 | Fase 0–1 | Neurona LIF en C disparando |
| 2 | Fase 1 | Izhikevich + tests + CSV |
| 3 | Fase 2 | Sinapsis con retardo + AMPA |
| 4 | Fase 3 | Lexer + parser + AST |
| 5 | Fase 3 | Codegen C + primer .soma end-to-end |
| 6 | Fase 4 | network + conectividad generativa |
| 7 | Fase 4 | STDP |
| 8 | Fase 4 | launch completo + benchmarks |
| 9 | Fase 5 | Documentación + ejemplos |
| 10 | Fase 5 | Paper + demo + publicación |
| 11–12 | buffer | Imprevistos, refinamiento, comunidad |

---

### Reglas de disciplina

1. Un commit por día (aunque sea un comentario).
2. Un test por cada función nueva. Sin test, no está hecho.
3. No avanzar de fase sin cumplir "done". Si atascado: reducir alcance, no saltar.
4. No añadir features fuera del plan. Anotar en IDEAS.md y seguir.
5. Cada domingo, releer el plan y ajustar. Es un mapa, no una cárcel.

---

### Lo que NO está en el plan (a propósito)

- GPU / CUDA → Fase 6+
- MLIR / LLVM → Fase 6+
- Backend neuromórfico (Loihi) → Fase 7+
- Capa cognitiva (agentes, LLM) → Fase 8+
- Memoria semántica → Fase 8+
- Contexto ilimitado → Fase 8+
- Todo el stack → Destino, no primer paso

---

### Día 1 (ahora mismo)

```bash
mkdir -p soma/src/runtime soma/examples soma/tests
cd soma
cat > src/runtime/main.c << 'EOF'
#include <stdio.h>
int main(void) {
    printf("Soma alive\n");
    return 0;
}
EOF
gcc src/runtime/main.c -o soma_test && ./soma_test
```

Si ves "Soma alive", el reactor arc está encendido.

Siguiente hito: neurona LIF disparando (Fase 1, día 5).

---

## 11. Frases clave para recordar

- "Soma no trata con archivos: trata con células excitables que se comunican mediante sinapsis que tienen dinámica química, retardo y plasticidad."
- "Cada fase termina con algo que FUNCIONA."
- "No intentes hacerlo todo a la vez. Una cosa, perfecta, incontestable."
- "El reactor arc pesa 3 kilos, no 300. La cueva es un portátil."
- "La diferencia entre Tony Stark y un genio frustrado no es el talento: es el foco."
- "No vas a construir JARVIS. Nadie en 10 años. Pero puedes construir UNA pieza incontestable que abra puertas."
- "Todo el stack es el destino, no el primer paso."
- "Primero el sustrato (neuronas), luego las capas, una por una, cuando cada una se gane su lugar."

---

## 12. Referencias y recursos

Libros:

- Crafting Interpreters — Robert Nystrom (gratis online)
- Writing a Compiler in Go / Writing an Interpreter in Go — Thorsten Ball
- Compilers: Principles, Techniques and Tools — el libro del dragón

Papers / proyectos:

- Mojo (Modular) — referencia de unificación Python + C++
- Brian2, NEURON, NEST — simuladores de referencia
- Blue Brain Project, Human Brain Project — la lección del mito
- llm.asm — ensamblador para IA (ejemplo de rendimiento extremo)

Comunidades:

- r/ProgrammingLanguages
- Discord de Crafting Interpreters
- Neurociencia computacional (comunidades de Brian2/NEST)

Herramientas:

- gcc / clang — compilador C
- python3 — lenguaje del transpilador
- make — build system
- MLIR (futuro) — backend optimizado

---

## 13. Próximos pasos inmediatos

1. Hoy: hacer el "Soma alive" del Día 1
2. Esta semana: neurona LIF en C puro (Fase 1, día 5)
3. Este mes: sinapsis con retardo funcional (Fase 2)
4. Mes 2: parser + codegen C (Fase 3) — primer .soma end-to-end
5. Mes 3–4: network + STDP (Fase 4)
6. Mes 5: documentación + paper + publicación (Fase 5)
7. Mes 6: preparar presentación para Brasil

---

Resumen guardado. Cuando retomes, empieza por la FASE 0 (Día 1) y no avances hasta cumplir el criterio "done" de cada fase.
