# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Primera mitad: cómo trabajar en el repo (comandos y arquitectura). Segunda
mitad: traspaso (qué hay commiteado, qué falta y decisiones tomadas).

## Proyecto

Soma: lenguaje de simulación neuronal. Frontend Python sin dependencias
(`src/soma/`) + runtime C11 (`src/runtime/`). Docs de proyecto (tesis,
informes) en `../Documentos` (repo **INFORMES-DOCUMENTACION**, rama
`documentacion-soma`); código en
https://github.com/fabianrobertomontesrodriguez6-netizen/SOMA.
Código, comentarios, mensajes de error y docs van en español.

## Comandos

```sh
make                 # compila build/soma_sim
make test            # suite completa (C + CLI + frontend, <1 min) — debe estar verde
make bench           # benchmarks de red y comparativa

# Un solo test de frontend (unittest; Clase.metodo)
python3 tests/test_frontend.py TestVmCodegen.test_vmrun_variable_dt
# Una sola suite C (no hay filtro por test: main() los llama a todos)
make build/test_vm && ./build/test_vm      # idem test_neuron, test_synapse
bash tests/test_cli.sh                     # requiere build/soma_sim

# Frontend sin instalar (desde la raíz)
python3 -m src.soma check|run|vmrun examples/example1_neuron.soma [db]   # db solo en vmrun
# Runtime directo: ensamblador de la VM
./build/soma_sim vm examples/vm_demo.txt [db]

# ASan/UBSan (los targets no dependen de CFLAGS: limpiar antes y después)
make clean && make test CFLAGS="-std=c11 -g -O1 -Wall -Wextra -Werror -fsanitize=address,undefined"
```

- No hay linter: el C compila con `-Wall -Wextra -Werror`.
- GitHub ejecuta `make test` y la pasada ASan/UBSan en cada subida
  (`.github/workflows/tests.yml`). Ver el resultado: `gh run list`.
- `soma run` recompila `neuron.c`/`synapse.c`/`sim.c` con `gcc` en cada
  ejecución; `soma vmrun` usa `build/soma_sim`, así que tras tocar el
  runtime hay que hacer `make` o se prueba un binario viejo.
- `make install` copia `soma_sim` a `~/.local/bin`: esa copia también se
  queda vieja; el `soma` instalado sí apunta a este repo.
- Las salidas (`run.csv`…) se escriben en el directorio actual.
- Validación NEURON: `.venv/bin/python benchmarks/bench_neuron.py`. El
  venv `.venv/` (NEURON 9.0.2) no se versiona; la cabecera del script trae
  los comandos para recrearlo. El pip del sistema está bloqueado por
  PEP 668, no tocarlo.
- p95 de recuperación: `python3 benchmarks/bench_recovery_inprocess.py`.

## Arquitectura

Un `.soma` pasa por `lexer.py` → `parser.py` → AST (`ast_nodes.Program`:
neurons, synapses, networks, launch, body) y ahí se bifurca:

- **Vía C (`soma run`)**: `codegen_c.py` emite un `main()` que rellena una
  config (`PairConfig`, `NetworkConfig`…) y llama a `sim_run_*` de `sim.c`.
  No genera ecuaciones: la dinámica vive en el runtime. Solo acepta 1
  neurona, 2 neuronas + 1 sinapsis o una `network`. Rechaza el cuerpo.
- **Vía VM (`soma vmrun`)**: `vm_codegen.py` emite ensamblador de texto, que
  `vm_load_text` convierte en `VmInstr` y `vm_run` ejecuta. Única vía con
  cuerpo (memoria, sesiones, scripts) y SQLite. Redes `.soma` de ≤64
  neuronas, solo LIF y solo Euler; sin ruido, adaptación ni `event_driven`.

**Cuerpo del lenguaje.** La sintaxis sigue la gramática de la tesis
(`../Documentos/TESIS.md`, apéndice A): consultarla antes de añadir
construcciones. El parser produce `Expr` (las constantes quedan como
`float`) y `_emit_body` las compila a saltos con **destinos absolutos**:
`lines` debe tener una instrucción por elemento, sin insertar nada delante
después. Cada sentencia debe dejar la pila como estaba, o los bucles la
desbordan (`test_statements_keep_stack_balanced`).

**Funciones (`fn`).** El parser salta el cuerpo al encontrarlo y lo lee al
final, con todas las globales y funciones ya conocidas; asigna a cada local
su hueco (`slot`) y comprueba que tenga valor antes de usarse, porque la VM
no limpia los locales entre llamadas. `_finish` emite las `fn` tras el
`HALT` y resuelve las marcas `CALL @nombre`. Toda función deja un valor en
la pila.

Lo que una vía no soporta se rechaza con `ValueError` explícito, nunca se
ignora en silencio; hay tests de esos rechazos.

**Equivalencia C↔VM (invariante principal).** `vm_codegen.py` replica en
Python la generación de red de `sim_run_network`: el RNG xorshift64*, el
orden exacto en que se consume, las topologías, la heterogeneidad y el
reparto de inhibidoras. La VM tiene además su propio bucle de paso
(`vm_do_tick`). Cambiar la generación o la dinámica en `sim.c` obliga a
cambiar su espejo; lo fijan los tests `test_vmrun_network_*`.

**Runtime.** `neuron.c` (modelos) y `synapse.c` (sinapsis, plasticidad) son
las ecuaciones por paso, compartidas por ambas vías. `sim.c` son los bucles
(neurona, par, red en CSR) y el kernel de eventos. `main.c` es el CLI.
Unidades: ms, mV, pA, MΩ, nS (HH usa µA/cm²).

**`vm.c`** reúne intérprete, memoria y persistencia:

- Esquema y migraciones corren al abrir la DB (`vm_create_internal`). El
  orden importa: ALTER → migraciones literales → backfills.
- Declara a mano los prototipos de SQLite y enlaza con
  `-l:libsqlite3.so.0` porque falta el paquete `-dev`: no incluir
  `sqlite3.h`; una función nueva de SQLite se declara al principio.
- `RUN_SCRIPT` lanza el propio binario como hijo (`vm-sandbox-child`) con
  límites de CPU/memoria y la DB en solo lectura.
- Entorno: `SOMA_VEC0_PATH` (extensión vec0), `SOMA_EMBED_CMD` (embedder:
  texto por stdin, 64 floats por stdout; si falla, hashing interno),
  `SOMA_LEXICO_DIR` (carpeta del léxico, sin rutas de reserva),
  `SOMA_SIMILAR_MIN` (coseno mínimo de `recuperar_similar` con embedder),
  `SOMA_AUTHOR` (procedencia de scripts), `SOMA_SIM_BIN` (binario del
  sandbox cuando el proceso no es `soma_sim`).

**Añadir un opcode** toca: enum y comentario de semántica en `vm.h`, `case`
en `vm_run`, tabla de nombres del ensamblador al final de `vm.c` (y
`vm_load_text` si lleva operando), `_emit_body` en `vm_codegen.py` si se
expone en el lenguaje, y tests.

**Documentación**: `docs/LENGUAJE.md` es la guía viva; su §16 indica qué
tabla actualizar al añadir parámetros, sentencias, opcodes o subcomandos. El
README conserva texto de fases antiguas (p. ej. «Python será necesario a
partir de la Fase 3»): fiarse del código y de esa guía.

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

## Ola EN CURSO: palabras, combinaciones y secuencias (2026-12-16)

Rama local `dialogo-aprende` (sale de `aprendizaje-estable`), **sin
publicar**: el usuario pidió publicar solo lo que esté al 100 %. Objetivo
suyo: que el diálogo aprenda de las respuestas, que deduzca combinaciones no
vistas y que aprenda secuencias.

**Hecho**
- `examples/vm_dialogo_aprende_demo.soma`: cada palabra enciende su neurona;
  «bien», «mal» y «no: respuesta» enseñan; sigue otro día con la misma DB.
  Examen tras 3 rondas, 4 semillas (`benchmarks/bench_dialogo_aprende.py`):
  96 % con 6 frases (mínimo 83), 80 % con 10 (mínimo 70). Con 16 no acaba en
  140 s.
- Prototipo de combinaciones no vistas (`benchmarks/proto_combinaciones.py`,
  `K=2 RD=6`): enseñando la mitad, acierta el 98–100 % de las vistas y el
  50–53 % de las nunca vistas (azar, 3 % con 6×6 y 6 % con 4×4; 8 semillas,
  usadas también para ajustar). Regla contrastiva: `recompensar(-k)` tras
  responder sola y `recompensar(k)` tras enseñarle.
- `guardar` explica el error si un voltaje no es finito.

**Aprendido**
- Enseñar es empujar la salida correcta 1 ms **después** de las entradas y
  con la conexión en 0.2 o más. Con peso 0.05 y 3 ms, o con la salida antes,
  la traza es negativa y enseñar debilita.
- Si nace una respuesta nueva hay que repasarlo todo: una palabra que
  acertaba por ser la única respuesta nunca llegó a fijarse.
- Con k=5 y peso inicial 0.2 el prototipo se desestabiliza; con k=2, no.

**Falta, en este orden**
1. Frases parecidas («te gusta el té / el café / la música»): se confunden y
   el repaso insiste sin resolverlas; es también la causa de la lentitud.
   Mirar si `aprender_caso` les crea neurona y por qué no se impone (¿dos
   neuronas de caso activas a la vez, empates por disparar en sincronía?).
2. Llevar la regla contrastiva al diálogo: respuestas por partes, para que
   deduzca combinaciones nuevas. Medir con semillas nuevas.
3. Sinónimos: que una palabra desconocida use la neurona de una conocida
   (`lexicon.c` ya sabe que coche ~ automóvil; falta exponerlo en `.soma`).
4. Secuencias: sin empezar. `aprender_caso` ignora el orden.
5. Al terminar: guía del lenguaje, informe §27 y tesis (nada de esta ola está
   documentado ahí), ASan y publicar.

**También pendiente**: `aprendizaje-estable` está publicada y en verde, sin
pull request. El usuario condicionó la fusión a que no hubiera errores ni
limitaciones; errores no se conocen, limitaciones sí (se le explicaron).

## Ola: aprender sin olvidar (2026-12-16)

`aprender_caso`, `calibrar`, `plasticidad` y `fijar_plasticidad` (nativas
38–41). Tests en `TestStableLearning`; demo en
`examples/vm_aprendizaje_estable_demo.soma` (el test usa una reducida).

- La VM guarda la rigidez (`syn_rigid` = 1 − plasticidad) para que el valor
  por defecto, 0, sea «aprende del todo» en cualquier sinapsis nueva. Columna
  `rigidez` en `snapshot_synapses`.
- La neurona de un caso se reconoce por la red (entradas excitadoras fijas
  exactamente iguales), no por una tabla: vale tras cargar un snapshot.
- Resultado con 40 semillas nuevas: sueltas 97.4 % y parejas 93.4 %, frente a
  49.4 % y 65.5 % solo con `recompensar`.
- Proteger por casos y no congelar al crecer: congelar acierta algo más, pero si cambian dos reglas se queda en 70 %
  frente a 89 %.
- Crecer por una sorpresa puntual no sirve: un tropiezo en algo ya sabido
  crea neuronas de más. Por eso compara medias con las de las partes.
- `vm_calibrate` busca de abajo arriba: HH se bloquea con mucha corriente y
  una bisección directa lo tomaba por «no hay solución».

## Ola: crecimiento de la red (2026-12-16)

`crear_neurona`, `brotar`, `podar`, `desconectar`, `neuronas` y
`conexiones` (nativas 32–37). Tests en `TestGrowth`; demo en
`examples/vm_crecimiento_demo.soma`.

- Los arrays por neurona y por sinapsis son dinámicos. Uno nuevo se declara
  en `struct Vm` **y** en `VM_NEURON_ARRAYS`/`VM_SYNAPSE_ARRAYS`, que son los
  que reservan y liberan. Reservar puede moverlos: no conservar punteros a
  sus elementos.
- `conectar` reutiliza huecos de podadas (`n_dead`), antes el de la misma
  pareja: `snapshot_synapses` solo admite una fila por pareja.
- La demo necesitó tres cosas, comprobadas por separado: premiar la sorpresa
  (recompensa menos la esperada), más ruido cuanto más falla, y crecer en
  cuanto sabe las partes pero falla el conjunto. Creciendo tras varios fallos
  se atascaba en «siempre la misma respuesta».
- Es sensible a los parámetros: medir con semillas nuevas tras cualquier
  cambio de dinámica (26.0 de 30 frente a 14.0 sin crecer, 40 semillas).
- Falta: eliminar neuronas.

## Ola: aprendizaje por recompensa (2026-12-16)

`aprender_con_recompensa(ms)` y `recompensar(r)` (R-STDP con traza de
elegibilidad), más `conectar`, `conexion`, `peso`, `fijar_peso`, `azar` y
`semilla`. Son nativas 24–31. Tests en `TestReward`; demo en
`examples/vm_recompensa_demo.soma`.

- Es el modo de plasticidad 3 de la VM; la vía C no lo tiene (no hay cuerpo
  que recompense). Los modos 0–2 y la equivalencia C↔VM no cambian.
- La traza usa el STDP completo, con la parte anticausal. Se probó solo con la
  causal y aprende peor (15–16 de 20 frente a 20 de 20, 20 semillas): premia
  también a la respuesta que no ganó.
- Varias neuronas sin sinapsis ya se aceptan si hay cuerpo.
- Comprobar cambios de aprendizaje con varias semillas y un control sin
  recompensa, nunca con una sola ejecución.

## Ola: listas y diccionarios (2026-12-16)

`[…]`, `{k: v}`, `x[i]`, `x[i] = v`, `para x en colección` y funciones
(`agregar`, `quitar`, `ordenar`, `trozo`, `dividir`…). Solo vía VM. Tests en
`TestCollections` y `test_vm_collections_values`; demo en
`examples/vm_listas_demo.soma`.

- Semántica de referencias, como Python: una `fn` puede modificar la lista que
  recibe o los elementos de una global, pero no reasignar la global.
- Una colección es un NaN con etiqueta `VM_COLL_TAG` y su índice en
  `vm->colls`; antes era un número suelto, con un máximo de 64 que nunca se
  liberaban. `BUILD_*` empuja esa referencia: un número ya no vale como id.
- El recolector (`vm_collect`) es común a textos y colecciones y admite
  ciclos. Un opcode puede tener valores fuera de la pila mientras se ejecuta,
  porque solo se recolecta entre instrucciones.
- Los literales largos no pasan enteros por la pila (`_LITERAL_ON_STACK`).
- Comprobado además con programas aleatorios contra Python (14 853
  resultados iguales) con el recolector forzado en cada instrucción.
- Arreglado: un error de sintaxis al final del fichero decía `l0:c0`, y una
  expresión con cientos de niveles o sumandos sacaba un volcado de Python.
- Falta: acceso con punto, colecciones en la memoria y `quitar` de un
  diccionario grande es O(n).

## Ola: textos como valores (2026-12-16)

Textos en variables, parámetros, `+`, comparaciones, `imprimir` y memoria;
`leer_texto()`, `hay_entrada()`, `recuperar_texto()`, `recuperar_similar()` y
funciones de texto. Solo vía VM. Tests en `TestTexts` y `test_vm_texts`;
demo en `examples/vm_dialogo_demo.soma`.

- Un valor sigue siendo un `double`: el texto es un NaN con etiqueta
  (`VM_TEXT_TAG`) y su índice en `vm->texts`. `vm_pop` rechaza textos y
  `vm_push` normaliza los NaN ajenos; un opcode que admita ambos tipos usa
  `vm_pop_value`/`vm_push_value`.
- Cambios de conducta: `\` inicia un escape en los textos de `.soma`; `%` y
  `_` ya no son comodines al recuperar.
- Arreglado: un script lanzado con `ejecutar` heredaba la entrada estándar y
  podía llevarse las líneas del programa (`script-run` sí la conserva).
- Recuperar: la búsqueda literal (`vm_find_literal`) ignora mayúsculas también
  con tilde. `vm_normalize_words` es la única normalización de palabras y la
  comparten hashing, FTS y `vm_mem_recall_similar`.
- `recuperar_similar` devuelve `""` si nada se relaciona: exige una palabra con
  contenido en común (misma palabra en otra forma, o sinónimo) o, solo con embedder externo, coseno ≥ 0.5
  (`SOMA_SIMILAR_MIN`). El coseno del hashing es ruido: no usarlo de umbral.
- Cambiar el hashing exige subir `VM_EMB_ALGO_VERSION` (ahora 3): al abrir la
  DB se recalculan los vectores y se rehace `engram_vec`, porque vec0 no
  admite `INSERT OR REPLACE` (falla en silencio). Si los vectores eran de un
  embedder externo, esa primera apertura debe tener `SOMA_EMBED_CMD` puesto.
- `lexicon.c`: lemas y sinónimos, sin dependencias de la VM. Los candidatos
  salen de recorrer el vocabulario de FTS5 (`fts5vocab`) con
  `lex_query_match`, que es la única definición de «palabras relacionadas».
  Si dos palabras pueden ser nombres, sus lecturas verbales no cuentan
  (libro/libre coinciden en «librar»).
- Datos en `extensions/` (licencias propias, ver `LEXICO.md`), generados por
  `tools/build_lexico.py`; `sinonimos_extra_es.txt` se edita a mano. Cambiar
  el formato del binario exige cambiar generador y cargador a la vez.
- Sabido y sin tocar: un embedder externo que escriba >64 KB antes de leer se
  bloquea.

## Ola: funciones en el cuerpo (2026-12-16)

`fn`/`retorna` con parámetros (por defecto y anotados), locales por llamada
y recursión; solo vía VM y sin opcodes nuevos. Tests en `TestFunctions`;
demo en `examples/vm_funciones_demo.soma`.

- Decisión propia (la tesis no define el ámbito): asignar dentro de `fn` es
  siempre local y las globales son de solo lectura, para que un ayudante
  que use `i` no altere a quien lo llama.
- `retorna` dentro de `en_transaccion` se rechaza: saltaría el `TX_COMMIT`.
- Arreglado: la VM escribía fuera de `vm->locals` a profundidad 64 (faltaba
  el marco principal en `VM_MAX_LOCALS`), y el CLI sacaba un volcado de
  Python en los errores de sintaxis (capturaba el `SyntaxError` de Python).
- Los errores de ejecución dicen línea y columna: `_Code` guarda la
  posición de cada instrucción y la emite como marca `#@línea:columna`;
  la VM la expone con `vm_error_position`.
- Arreglado también: un `#` dentro de un texto cortaba la instrucción.
- Falta: argumentos por nombre y `nulo`.

## Ola: control de flujo en el cuerpo (2026-12-16)

`.soma` tiene variables (`[var] x = …`), expresiones, `si`/`sino`,
`mientras`, `para … en rango(…)`, `imprimir(…)`, `leer_entrada()` y
comentarios `#`, solo por la vía VM y sin opcodes nuevos. Tests en
`TestBodyControl`; demo en `examples/vm_aprende_demo.soma`.

- Cambio de conducta: una palabra desconocida en el nivel superior es un
  error (antes se saltaba, y `mientra c { … }` ejecutaba el bloque).
  Dentro de los bloques declarativos aún se ignora.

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
- Modelo semántico propio empaquetado (hoy hay léxico de sinónimos, pero el
  embedder externo hay que aportarlo por `SOMA_EMBED_CMD`).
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
  stack (bucles, variables, funciones, textos, colecciones, E/S de
  texto, aprendizaje con recompensa y crecimiento ya están): E/S de
  voz.
  Un prototipo reservoir+Python se descartó por no cumplir esto.
  Nombre del objetivo: **AGI** (en el sentido funcional de arriba:
  conducta que aprende y recuerda, no experiencia subjetiva).
- **Crecimiento desarrollista (visión del lenguaje)**: que el cuerpo
  *crezca* mientras aprende, como un cerebro en desarrollo — crear
  neuronas y sinapsis nuevas bajo demanda (disparadas por actividad,
  error o recompensa), podar lo inútil y consolidar lo útil, con
  periodos críticos. Las altas en caliente ya existen en la VM (ola de
  arriba) y `aprender_caso` decide cuándo crecer y protege lo
  aprendido. Faltan periodos críticos por edad y generalizar a
  combinaciones no vistas. La vía C sigue naciendo con su tamaño fijo.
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
