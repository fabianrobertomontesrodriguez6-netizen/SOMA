# CLAUDE.md — estado y pendientes de Soma

Documento de traspaso: qué hay, qué quedó a medias y qué falta. Actualizado
al cerrar la ola de tablas del prototipo literales + vec0 (suite y ASan en
verde; ver «Ola cerrada» abajo).

## Proyecto

Soma: lenguaje de simulación neuronal. Frontend Python (`src/soma/`: lexer,
parser, codegen C, compilador a VM) + runtime C11 (`src/runtime/`:
`neuron.c/h`, `synapse.c/h`, `sim.c/h`, `vm.c/h`, `main.c`).
Dos vías: `soma run` (compila a C y ejecuta) y `soma vmrun` (bytecode VM
con memoria SQLite). Tests: `make test` (C + CLI + frontend). Docs de
proyecto en `../Documentos` (repo **INFORMES-DOCUMENTACION**, rama
`documentacion-soma`); código en https://github.com/fabianrobertomontesrodriguez6-netizen/SOMA.

Comandos útiles:

```sh
make test            # suite completa (C, CLI, 43 frontend) — debe estar verde
make build/soma_sim  # solo el runtime
/tmp/opencode/neuron-venv/bin/python benchmarks/bench_neuron.py  # validación NEURON
python3 benchmarks/bench_recovery_inprocess.py  # p95 recuperación in-process
```

NEURON 9.0.2 está instalado en un venv aislado (`uv venv
/tmp/opencode/neuron-venv` + `uv pip install neuron`); el pip del sistema
está bloqueado por PEP 668, no tocarlo.

## Estado commiteado (HEAD en origin)

- Modelos: LIF, Izhikevich, AdEx, HH, Multi2 (CLI + vía C + VM).
- Sinapsis: basic, chemical (doble exp.), NMDA (bloqueo Mg²⁺), GABA-A/B,
  eléctricas; dopamina escala el STDP pairwise.
- Plasticidad: pairwise/triplet/BCM, homeostasis, poda (C y VM).
- Topologías: random/spatial/smallworld/scalefree/layered, con
  equivalencia exacta C↔VM fijada por tests.
- VM: §4.7 completo (colecciones, CALL/RETURN/LOOP, locales por frame,
  READ_LAYER/SET_PARAM, INPUT/ACT, NATIVE_CALL, TRACE/BREAK, VOLTAGE/
  RECORD_TICK), 5 modelos, dt variable, replay muestreado, sesiones con
  conflicto al abrir + optimista al commitear, scripts con procedencia.
- Memoria: snapshots con registro Apéndice B poblado; `brains`/`sessions`/
  `engrams` en forma física literal (migración transaccional desde el
  prototipo); recuperación en dos etapas (FTS5 → vec0/dims →
  reordenamiento); embedder externo opcional vía `SOMA_EMBED_CMD`;
  p95 in-process medido: 7.0 ms a 10⁴ engramas.
- Ruido correlado (`corr_noise_frac`), barrido cortical hecho
  (conclusión: no ensancha la ventana; banda útil 115–130 pA).
- Bench 100k medido: marginal 17.8 ms/paso con ~10⁶ sinapsis;
  generación O(E) por salto geométrico (100k en ~0.4 s, 200k en
  ~1.9 s — antes O(N²): 49 s y 193 s). Informe de máxima potencia:
  `../Documentos/BENCHMARK_maximo_SOMA.md`.
- Validación externa: Brian2 (18.2 vs 18.3 ms) y NEURON 9.0.2
  (Δv=0.023 mV, Δcruce=0.05 ms) — `benchmarks/bench_neuron.py`.
- Tablas del prototipo también literales: `scripts`/`script_versions`
  (script_id/fuente/padre_hash/procedencia), `recalls` (JSONs, ts TEXT),
  `consolidations` literal y ts TEXT en metrics/audit/engrams, todo con
  migración transaccional para DBs viejas. Índice vectorial real con
  sqlite-vec (`extensions/vec0.so`, tabla `engram_vec`, KNN en la
  híbrida tras FTS), cargado si existe (`SOMA_VEC0_PATH` o
  `../extensions/vec0.so` junto al ejecutable).

## Ola cerrada: prototipo literal + vec0

Quedó commiteada y verificada (`make test` + ASan en verde; KNN vec0
comprobado sobre la DB de la demo: 2 filas y vecino correcto).

- `vm_migrate_prototype_tables` (tras las ALTER y antes de los
  backfills): `scripts`/`script_versions`, `recalls` (una fila por
  operación; el replay muestrea con `json_each(elegidos_json)`),
  `consolidations` literal, ts REAL→TEXT en
  `metrics`/`audit_log`/`engrams` (+ triggers FTS recreados tras el
  rebuild de `engrams`). Código de scripts/recalls/audit/consolidate
  reescrito a las columnas nuevas.
- `extensions/vec0.so` (sqlite-vec 0.1.9 compilado desde la amalgama;
  binario linux x86_64, ~149 KB) va commiteado tal cual. Reconstruir:
  amalgama sqlite-vec + `sqlite3ext.h`/`sqlite3.h` de la amalgama de
  SQLite 3.45.1, `cc -O2 -shared -fPIC -DSQLITE_THREADSAFE=0`.
  Gotchas resueltos: el rowid de vec0 exige `sqlite3_bind_int64`
  (con double la escritura falla en silencio), y el índice
  `idx_recalls_session` debe crearse **después** de migrar recalls
  (si va en el CREATE del esquema, abrir una DB vieja falla con
  «no such column: session_id»).
- Desviaciones aceptadas (documentadas en el informe §18): `hash` de
  `script_versions` **sin UNIQUE** (re-guardar el mismo cuerpo crea
  versión nueva con el mismo hash; con UNIQUE el CLI de scripts
  falla), `recalls.session_id` NULL cuando no hay sesión (el diseño
  pide NOT NULL), `bytecode` siempre NULL (se guarda la fuente) y
  `aprobado` siempre 0.

En el árbol queda **sin commitear** el `Makefile` (targets
`install`/`uninstall`, trabajo en curso ajeno a estas olas): revisar su
diff antes de commitearlo; `make test` no lo necesita.

## Pendientes declarados (no empezados)

- **Event-driven (§5.4)**: kernel de eventos ya existe para química
  LIF pairwise (`--event`, `event_driven: 1` en `.soma`): evaluación
  perezosa + predicción analítica iterada con decaimiento, ISI mínimo
  dt y recálculo acotado. En esparso calza conteos con tick
  (4783 vs 4792 a 10k/10⁵ sinapsis) y va ×2.16 más rápido en CPU;
  en tormenta densa pierde contra tick (declarado). Cerrar H3
  completa (1 ms/paso con 10⁵ sinapsis en todos los regímenes)
  sigue pendiente.
- Desviaciones menores del Apéndice B: `engram_vectors` sigue siendo
  BLOB (+ `engram_vec` vec0 en paralelo);
  `bytecode`/`aprobado`/`recalls.session_id` según arriba.
- Modelo semántico propio empaquetado (hoy el embedder externo hay que
  aportarlo por `SOMA_EMBED_CMD`).
- **AGI nativo en Soma (futuro, no para ahora)**: una AGI construida
  *en el propio lenguaje* (programas `.soma` con cuerpos
  neuronales que aprenden en línea), no un driver de Python que maneje
  la VM desde fuera. Objetivo declarado por el usuario: aprender y
  mejorar **con las interacciones** (sin preentrenar con datasets
  gigantescos ni consumir recursos masivos; corre en CPU modesta),
  con **memoria persistente recuperable por relevancia** (SQL/vec0/
  FTS) en vez de depender de una ventana de contexto finita, y con
  **voz como interfaz** (escuchar por micrófono y hablar, vía STT/TTS
  externos como primitivas del lenguaje) en vez de que generar tokens
  sea el fin. Requiere antes que el lenguaje tenga casi todo el
  stack: bucles y variables en el frontend de cuerpo, E/S de voz/
  texto en el lenguaje, tareas de aprendizaje con recompensa
  expresables en `.soma`, y sinaptogénesis (altas estructurales).
  Un prototipo reservoir+Python se descartó por no cumplir esto.
  Nombre del objetivo: **AGI** (en el sentido funcional de arriba:
  conducta que aprende y recuerda, no experiencia subjetiva).
- **Crecimiento desarrollista (visión del lenguaje)**: que el cuerpo
  *crezca* mientras aprende, como un cerebro en desarrollo — crear
  neuronas y sinapsis nuevas bajo demanda (disparadas por actividad,
  error o recompensa), podar lo inútil (ya existe) y consolidar lo
  útil, con periodos críticos. Hoy la red nace con su tamaño fijo
  (la generación O(E) abarata remodelarla reconstruyendo la CSR,
  pero el runtime aún no admite altas en caliente ni arrays
  dinámicos de neuronas/sinapsis en la VM — topes actuales 1024/4096).
  La AGI nativa de arriba sería un programa que crece así.
- Solver: `midpoint`/`rk4` verdaderos en neurona única LIF vía C
  (`sim_run_lif_ex2`) y en par/red con la corriente sináptica
  congelada por paso (`sim_lif_step`); la VM sigue exigiendo Euler.
  RK4 por etapas con corrientes variables dentro del paso pendiente.
- Sin hardware/librerías en esta máquina: GPU/Loihi/SpiNNaker, HDF5.
- Envío del paper al workshop (PDF y vídeo ya existen) y rellenar
  autor/director/institución en la TESIS.

## Notas de trabajo

- Verificación independiente entre rondas: no afirmar «fijado» sin test
  que lo cubra (pasó con INPUT no numérico; ya fijado en CLI).
- El árbol debe quedar o verde entero o con la ola documentada como en
  curso (este fichero). El `Makefile` modificado (install) es trabajo
  en curso ajeno: no commitearlo junto a una ola sin revisarlo.
