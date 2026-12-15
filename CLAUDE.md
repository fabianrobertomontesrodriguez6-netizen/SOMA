# CLAUDE.md — estado y pendientes de Soma

Documento de traspaso: qué hay, qué quedó a medias y qué falta. Escrito al
parar a mitad de la ola de tablas del prototipo + vec0 (sin commitear).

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
  `engrams` ya en forma física literal (migración transaccional desde el
  prototipo, commit `310459e`); recuperación en dos etapas (FTS5 →
  índice de dimensiones → reordenamiento); embedder externo opcional vía
  `SOMA_EMBED_CMD`; p95 in-process medido: 7.0 ms a 10⁴ engramas.
- Ruido correlado (`corr_noise_frac`), barrido cortical hecho
  (conclusión: no ensancha la ventana; banda útil 115–130 pA).
- Bench 100k medido: marginal 17.5 ms/paso con ~10⁶ sinapsis;
  generación O(N²) ~49 s aparte.
- Validación externa: Brian2 (18.2 vs 18.3 ms) y NEURON 9.0.2
  (Δv=0.023 mV, Δcruce=0.05 ms) — `benchmarks/bench_neuron.py`.

## ⚠️ Ola en curso SIN commitear (parado aquí)

Cambios en el árbol: `src/runtime/vm.c`, `tests/test_vm.c`,
`extensions/vec0.so` (nuevo), y `Makefile` (**no es de esta ola**: trae
targets `install`/`uninstall`, trabajo en curso; no tocar sin revisar).

Lo que hace la ola (casi terminada; `make test` pasó en verde con ella
antes del último retoque, ver abajo):

1. **Tablas del prototipo a la forma literal** con migración
   (`vm_migrate_prototype_tables`, tras las ALTER y antes de los
   backfills): `scripts`/`script_versions`
   (script_id/fuente/padre_hash/procedencia/capacidades/aprobado/
   creado_en TEXT), `recalls` (session_id TEXT, consulta, limite,
   candidatos_json/elegidos_json, usado, ts TEXT; una fila por
   operación; el replay muestrea con `json_each(elegidos_json)`),
   `consolidations` literal, y ts REAL→TEXT en
   `metrics`/`audit_log`/`engrams` (+ trigger FTS recreados tras el
   rebuild de `engrams`). Código de scripts/recalls/audit/consolidate
   reescrito a las columnas nuevas.
2. **vec0 integrado**: `extensions/vec0.so` (sqlite-vec 0.1.9 compilado
   desde la amalgama; binario linux x86_64, ~149 KB) se carga si existe
   (`SOMA_VEC0_PATH`, o `../extensions/vec0.so` junto al ejecutable, o
   `./extensions/vec0.so`); crea `engram_vec USING vec0(embedding
   float[64])` con backfill, doble escritura en `vm_store_vector`,
   limpieza al olvidar/consolidar, y candidatos KNN en la híbrida
   (FTS → vec0 → dims → barrido). Gotchas ya resueltas: el rowid de
   vec0 exige `sqlite3_bind_int64` (con double la escritura falla en
   silencio), y el índice `idx_recalls_session` debe crearse **después**
   de migrar recalls (si va en el CREATE del esquema, abrir una DB
   vieja falla con «no such column: session_id»).

**Pendiente inmediato para cerrar la ola:**
- [ ] Recompilar tras el último cambio (construcción de ruta en
      `vm_try_load_vec0` con `memcpy` acotado por un warning de
      fortify en builds ASan `-O1`) y re-correr `make test` + ASan
      (las tres suites C con `-fsanitize=address,undefined`).
- [ ] Documentar: informe §18 en
      `../Documentos/SOMA_modelos_sinapsis_topologias.md` + TESIS §5.9,
      regenerar `TESIS.docx` (pandoc), commits en ambos repos.
- [ ] Decidir si `extensions/vec0.so` va commiteado tal cual o se
      sustituye por un script de descarga/compilación (hoy está el
      binario; reconstruir = amalgama sqlite-vec + `sqlite3ext.h` de la
      amalgama de SQLite 3.45.1, `cc -O2 -shared -fPIC
      -DSQLITE_THREADSAFE=0`).

Desviaciones aceptadas en esta ola (documentar): `hash` de
`script_versions` **sin UNIQUE** (re-guardar el mismo cuerpo crea
versión nueva con el mismo hash; con UNIQUE el CLI de scripts falla),
`recalls.session_id` NULL cuando no hay sesión (el diseño pide
NOT NULL), `bytecode` siempre NULL (se guarda la fuente) y
`aprobado` siempre 0.

## Pendientes declarados (no empezados)

- **Event-driven (§5.4)** para cerrar H3 con ~10⁵ sinapsis (hoy tick:
  0.16 ms sin sinapsis ✅, 1.5 ms con 10⁵ ❌, 17.5 ms/paso a 10⁶).
  Es una reescritura del kernel de red, no un parche.
- Desviaciones menores del Apéndice B: `engram_vectors` sigue siendo
  BLOB (+ `engram_vec` vec0 en paralelo); timestamps REAL en tablas
  `snapshot_*` (sin ts) y en `schema_migrations.aplicada_en`.
- Modelo semántico propio empaquetado (hoy el embedder externo hay que
  aportarlo por `SOMA_EMBED_CMD`).
- Solver: `midpoint` se acepta en codegen C pero la integración es
  Euler en la práctica; RK4 no implementado.
- Sin hardware/librerías en esta máquina: GPU/Loihi/SpiNNaker, HDF5.
- Envío del paper al workshop (PDF y vídeo ya existen) y rellenar
  autor/director/institución en la TESIS.

## Notas de trabajo

- Verificación independiente entre rondas: no afirmar «fijado» sin test
  que lo cubra (pasó con INPUT no numérico; ya fijado en CLI).
- Nada de esto está en el commit: el árbol debe quedar o verde entero
  o con la ola documentada como en curso (este fichero).
- El `Makefile` modificado (install) es trabajo en curso ajeno a las
  olas recientes: revisar su diff antes de commitearlo.
