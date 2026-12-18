# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Primera mitad: cómo trabajar en el repo (comandos y arquitectura). Segunda
mitad: traspaso (qué hay commiteado, qué falta y decisiones tomadas).

## Proyecto

Soma: lenguaje de simulación neuronal **para construir IAs** (algo como DeepSeek)
que mejoren con las interacciones, no con entrenamiento previo. El lenguaje no es
un agente: `examples/asistente.soma` y `lib/` son programas hechos con él. Frontend Python sin dependencias
(`src/soma/`) + runtime C11 (`src/runtime/`). Docs de proyecto (tesis,
informes) en `../../Documentos/SOMA` (repo **INFORMES-DOCUMENTACION**, rama
`documentacion-soma`); código en
https://github.com/fabianrobertomontesrodriguez6-netizen/SOMA.
Código, comentarios, mensajes de error y docs van en español.

## Comandos

```sh
make                 # compila build/soma_sim
make test            # suite completa (C + CLI + frontend, <1 min) — debe estar verde
make bench           # benchmarks de red y comparativa
make deb             # dist/soma_VERSION_ARCH.deb, probado al final (tools/empaquetar_deb.sh)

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

- Voz: `git submodule update --init` (whisper.cpp) y `make modelos`
  (`modelos/ggml-small-q5_1.bin`, ~190 MB, ignorado por git). whisper.cpp
  se compila una vez en `build-deps/` (`make clean` no lo borra;
  `make distclean` sí). Tras cambiar el submódulo, `make distclean`: make
  no detecta el cambio. Sin modelo, `make test` salta la ida y vuelta.
- No hay linter: el C compila con `-Wall -Wextra -Werror`.
- Versión: fichero `VERSION` (única fuente; el Makefile la pasa a `main.c`
  como `SOMA_VERSION`). Paquete: instala en `/usr/lib/soma` una copia con
  la forma del repo (`build/soma_sim`, `src/`, `extensions/`, `modelos/`)
  porque el frontend y el runtime localizan todo por su propia ruta; así no
  hay rutas de sistema en el código. `make deb` compila aparte en
  `build/deb` con `MODELOS_DIR=/usr/lib/soma/modelos`.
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
(`../../Documentos/SOMA/TESIS.md`, apéndice A): consultarla antes de añadir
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
- Entorno: `SOMA_WHISPER_MODEL`, `SOMA_VOZ_*` (ver `voz.h`),
  `SOMA_VEC0_PATH` (extensión vec0), `SOMA_EMBED_CMD` (embedder:
  texto por stdin, 64 floats por stdout; si falla, hashing interno),
  `SOMA_LEXICO_DIR` (carpeta del léxico, sin rutas de reserva),
  `SOMA_SIMILAR_MIN` (coseno mínimo de `recuperar_similar` con embedder),
  `SOMA_AUTHOR` (procedencia de scripts), `SOMA_SIM_BIN` (binario del
  sandbox cuando el proceso no es `soma_sim`).

**`voz.c`** (nativas 43 `escuchar`, 44 `decir`): whisper.cpp enlazado
estático (C++: `-lstdc++`, `-fopenmp`), micrófono/altavoz por
`libpulse-simple` y síntesis con libespeak-ng **sin cabeceras**: sus
prototipos están declarados a mano en `voz.c` (como SQLite) y se enlaza
`-l:libespeak-ng.so.1`. Estado global (modelo y espeak cargados una vez por
proceso).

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
  `../../Documentos/SOMA/BENCHMARK_maximo_SOMA.md`.
- Validación externa: Brian2 (18.2 vs 18.3 ms) y NEURON 9.0.2
  (Δv=0.023 mV, Δcruce=0.05 ms) — `benchmarks/bench_neuron.py`.
- Tablas del prototipo también literales: `scripts`/`script_versions`
  (script_id/fuente/padre_hash/procedencia), `recalls` (JSONs, ts TEXT),
  `consolidations` literal y ts TEXT en metrics/audit/engrams, todo con
  migración transaccional para DBs viejas. Índice vectorial real con
  sqlite-vec (`extensions/vec0.so`, tabla `engram_vec`, KNN en la
  híbrida tras FTS), cargado si existe (`SOMA_VEC0_PATH` o
  `../extensions/vec0.so` junto al ejecutable).

## Hoja de ruta (acordada con Fabian el 2026-12-18)

Hecho y publicado: escala + dormir (v0.7.0), huecos del lenguaje (v0.8.0).
Ola EN CURSO: **chat básico** (rama `chat-basico`, ver «Chat básico»).
Después, en este orden, sin saltárselas:

3. ~~Consolidación «como al dormir»~~: hecha (`dormir()`), con orden por uso
   (`usos`, ver «Chat básico»). Queda: periodos de sueño automáticos (siesta
   tras N lecciones) y un experimento de muchas noches para el margen por uso.
4. ~~Huecos del lenguaje~~: hechos (v0.8.0); `apuntar` ya es JSON.
5. **Más adelante**: inventar pasos de plan con formas nunca vistas (hoy solo
   combina moldes enseñados); periodos críticos y eliminar neuronas al crecer;
   un modelo semántico propio aprendido por la red, en Soma (hoy léxico de
   sinónimos; nada externo); cerrar el kernel de eventos (H3) para redes grandes.

Pendiente de Fabian: probar el asistente y la voz con el micrófono externo
(v0.6.0 instalada desde la release).

## Chat básico (rama `chat-basico`, 2026-12-18)

- `TestChatBasico`: 5 frases de charla enseñadas con «no:», contesta bien
  despierta y tras «duerme», deduce «hola soma», y otra sesión con la misma DB
  lo recuerda. Límite visto (documentado, sin test): palabras de más que salen
  en otras lecciones lo confunden («dime que haces» → «me llamo soma»): cuenta
  palabras y posiciones, no cuál importa. Es el siguiente problema de
  representación.
- `usos` (clave de lección → veces preguntada, en `responder`); `dormir` repasa
  pendientes y luego de más a menos usado (`orden_de_repaso`) y divide los usos
  entre 2. `MAS_POR_USO` (margen extra por uso) viene a 0: medido con
  `benchmarks/bench_uso.py` (24 frases, 6 usadas, 24 de interferencia, 2
  noches, semillas 40–47): sin margen usadas 92 %/no usadas 94 %; tope 4:
  90/94; tope 10: 94/97 — sin efecto propio de lo usado y el sueño 4 → 7 s.
- `apuntar()` = «nombres\t» + JSON {version 2, palabras, ranuras, con_orden,
  lecciones [[sec, respuesta]], usos}; `leer_apunte` reconoce el formato viejo
  (`leer_apunte_viejo`). Test `test_old_notes_still_load_and_new_ones_are_json`.

## Huecos del lenguaje (rama `huecos-lenguaje`, 2026-12-18)

- `nulo`: etiqueta NaN `VM_NULL_TAG` (0x7FFE), opcode `PUSH_NULL`. Falso;
  `vm_key_equal`/`vm_compare` solo lo igualan a sí mismo; `vm_pop`/`vm_pop_text`
  lo rechazan con «se recibio nulo»; no vale de clave. Admitido como defecto de
  parámetro. `TestNulo`.
- `a_json`/`de_json` (nativas 52/53, `vm_native_json`): números exactos (el
  texto más corto que vuelve al mismo double), claves numéricas → texto (como
  Python), `\uXXXX` con pares sustitutos. Crear textos mueve `vm->texts`: el
  lector guarda valores, no punteros a VmText. `TestJson`.
- Punto: `x.campo` ≡ `x["campo"]` en `_parse_primary` (el `.` llega como
  UNKNOWN; el campo puede ser IDENT/KEYWORD/UNIT); `x.campo = v` por
  `_parse_index_assignment`; `_local_names` ignora lo que va tras un punto.
  `TestDotAccess`.
- `import m como a`: `_own_names` (fn, asignaciones y `para` del nivel
  superior) se guardan como «a.nombre» (`Parser._g`); fuera, `a.f()`/`a.x` por
  `_parse_alias_member`. Clave de «ya importado» = «m como a»: dos alias, dos
  copias. Sin prefijos anidados. `TestImport`.
- `quitar` de diccionario: `vm_dict_unindex` (borrado con desplazamiento del
  sondeo lineal + bajar posiciones) en vez de rehacer el índice: 20 000 claves
  7.3 s → 1.9 s. Test aleatorio contra dict de Python.

## Aprender a escala y dormir (rama `escalar-aprendizaje`, 2026-12-18)

Medido con `benchmarks/bench_escala.py` (nuevo; N frases de un vocabulario
compartido, 2 rondas, `DORMIR=1` examina antes y después de «duerme»). Antes:
16 frases, 116 s y la última lección 10 s; 32+ impracticable. Ahora (`ESFUERZO`
40): 16 → 12 s (+4 s dormir, 97 %), 32 → 48 s (+23 s, 95 %), 64 → 166 s (+95 s,
89 %). Deducción igual (combina 100, orden 100, planes 98/100), con y sin dormir.

- Perfil (gprof; `perf` está bloqueado, `perf_event_paranoid=4`): el 95 % era
  `vm_do_tick`, no el intérprete. Perfilar: `make BUILD_DIR=build/prof
  CFLAGS="… -pg" build/prof/soma_sim` y `BIN=build/prof/soma_sim` en el bench.
- **VM, modo 3 (recompensa), vía rápida** `vm_tick_reward`: lista de sinapsis
  vivas (`live`), trazas perezosas (`syn_elig` vale en `syn_elig_tick`;
  `vm_elig_now`), plasticidad por vecinos (CSR `adj_*`, rehecho si cambia
  `topo_gen`, que suben conectar/desconectar/cargar), corte `VM_LIVE_MIN`
  (1e-12) y LIF en reposo sin integrar (`VM_REST_EPS`). Solo sin homeostasis y
  sin sinapsis basic/eléctricas; los modos 0–2 no la usan (equivalencia con
  sim.c). `SOMA_VM_SIN_ATAJO=1` fuerza la general; test
  `TestReward.test_fast_path_matches_general_path`. La general mantiene
  `syn_elig_tick` al día. También: la vía general no lee el voltaje de una
  sinapsis quieta (exacto, −20 %).
- **lib/aprende**: `ensenar` repasa como antes pero con presupuesto
  (`ESFUERZO` prácticas) y apunta `pendientes`; `dormir([rondas])` repasa todo
  intercalado (pendientes primero) hasta 0 correcciones y `podar(PODA)`;
  `enlazar` recrea una conexión podada si una lección la necesita. La demo y
  el asistente duermen con «duerme» y antes de guardar.
- DESCARTADO, medido: conexiones dispersas (cada palabra solo con las
  respuestas con que apareció): 116 → 4 s, pero combina 39 % y planes 40 %:
  deducir necesita la evidencia negativa de las conexiones densas. Repaso
  «en cadena» (lo que comparte con lo corregido): se extiende a todo, 4× más
  lento. Solo dormir sin repaso despierta: 64 frases en 28 s pero despierta
  acierta 70 % (y las transcripciones de los tests fallan).
- Límite ahora: con 64 frases acierta 89 % tras dormir; es la capacidad de la
  representación (HOLGURA, posiciones), no la velocidad.

## Lo del asistente, en Soma (rama `voz`, 2026-12-18)

DECISIÓN del usuario: el lenguaje es para neurociencia e ingeniería de IA;
**todo lo propio de un asistente se escribe en Soma** (bibliotecas de `lib/`),
y en el runtime solo quedan primitivas generales. No volver a meter conducta
de agente en el parser o la VM.

- Primitivas (nativas, sin huecos): 45 `configurar_voz(voz [, vel [, tono]])`
  (`vm_native_configure_voice`), 46 `fuente([n])`, 47 `recuerdos_de(fuente,
  desde, hasta)`, 48 `fuente_de(t)`, 49 `fecha_de(t)`, 50 `fecha_local([dias])`
  (`vm_native_memory_source`; `vm->fuente` va a `engrams.quien`), 51
  `proceso(cmd, args, permiso, tiempo [, descripcion])` (`vm_native_tool`:
  sin shell, confirmación por `/dev/tty`, tiempo, 64 KB, `audit_log` con
  acción `proceso`, prohibida en el sandbox).
- Bibliotecas: `lib/persona.soma` (`ser`, `persona`), `lib/herramientas.soma`
  (`herramienta`, `usar`; lista blanca, código -3 si no está declarada),
  `lib/episodica.soma` (`con_quien`, `interlocutor`, `recuerdos`, `quien_dijo`,
  `cuando`; los periodos se calculan en Soma con `fecha_local`, «semana» =
  desde hace 7 días naturales).
- Ya no existen `persona { }`, `herramienta x { }` ni las nativas viejas; el
  parser da un error que dice qué `import` usar. `Program.persona` y
  `.herramientas` y el resumen «; persona X» de `soma check` se quitaron.
- Las secciones de abajo (Persona, Memoria episódica, Herramientas) son la
  historia de la primera versión; manda esta.

## Persona (rama `voz`, 2026-12-17; paso 2 de la ola SIGUIENTE)

`persona { nombre: "Ada", voz: "es+f3", velocidad: 165, tono: 55, estilo:
"…" }` + `persona(clave)`. Tests en `TestPersona`; demo en
`examples/vm_voz_demo.soma`.

- El parser (`_parse_persona`) lo convierte en la **primera sentencia del
  cuerpo**: llamada a la nativa interna `_persona` (45) con un diccionario
  literal. No hay opcode ni sección nueva en el emisor; `_persona` no está
  en `FUNCTIONS`, así que el usuario no puede llamarla.
- La VM guarda el diccionario en `vm->persona`, que es raíz del recolector
  (`vm_collect`). `persona(clave)` es la nativa 46.
- `voz_configurar` (voz.c) fija voz/velocidad/tono por encima de
  `SOMA_VOZ*` y comprueba ya la voz (error en la línea de `persona`); se
  aplica en la siguiente síntesis. Cambiar de voz en espeak-ng devuelve la
  velocidad a la de la voz: por eso se reaplican las tres juntas.
- No se persiste en la DB (decisión: es parte del programa).

## Memoria episódica (rama `voz`, 2026-12-17; paso 3)

`interlocutor([nombre])`, `recuerdos(quien [, cuando])`, `quien_dijo(t)`,
`cuando(t)`: nativas 47–50 (`vm_native_episodic`). Tests en
`TestEpisodic`; demo `examples/vm_episodica_demo.soma`.

- Columna nueva `engrams.quien` (extensión del Apéndice B; `procedencia`
  sigue siendo la sesión). Se añade con un ALTER **después** de las
  migraciones literales, que rehacen `engrams` sin ella.
- `vm->interlocutor` es estado de la VM (no se persiste); `vm_mem_store`
  lo guarda en cada recuerdo.
- Fechas: todo en SQL con `'localtime'` (sin `timegm`, el fichero es POSIX
  estricto). Filas con tiempo simulado se excluyen con `VM_ISO_LIKE`.
- Plan original: `recordar(texto, quien)` y `recuperar_de("ayer")`; se
  cambió a interlocutor fijo porque un asistente sabe con quién habla.

## Herramientas (rama `voz`, 2026-12-17; paso 4)

`herramienta nombre { cmd, permiso, tiempo, descripcion }` + `usar(nombre
[, args])`: nativas 51 (interna, registra) y 52 (`vm_native_tool`). Tests en
`TestTools` y `test_cli.sh` (sandbox); demo `vm_herramientas_demo.soma`.

- Sin shell: `execvp` con `cmd` partido por espacios + args sueltos.
- `confirmar` (por defecto) pregunta por `/dev/tty`; sin terminal, deniega.
  Los tests corren con `start_new_session=True` para no quedarse esperando
  si alguien pasa la suite desde una terminal; la confirmación se prueba con
  `script(1)`.
- `vm_child_collect` (lectura con tiempo límite y recorte a 64 KB) es común
  al sandbox y a las herramientas.
- `vm->readonly` marca el hijo del sandbox: ahí `usar` falla.

## import y asistente (rama `voz`, 2026-12-17; paso 7)

`import nombre` (`_parse_import`): busca `nombre.soma` junto al programa y
luego en `lib/` (ROOT/lib; en el paquete `/usr/lib/soma/lib`). El módulo se
analiza con su propio `Parser` que **comparte** `_variables` y `_functions`
(un espacio de nombres); su cuerpo se añade en el punto del import. Una vez
por módulo; ciclos y declaraciones (neuron, persona…) son error. Posiciones
del módulo: `_tag_positions` las pasa a (línea, col, fichero) y el
ensamblador las anota `#@L:C@fichero`; `VmInstr.file` las lleva y
`main.c` imprime `error VM fichero lL:cC`. `parse_soma`/`soma_vm_text`
reciben `path` para resolver imports (sin él, el directorio actual).

- `lib/aprende.soma` es el núcleo de `vm_dialogo_aprende_demo` (sacado tal
  cual; los benchmarks del diálogo siguen pasando por la demo).
- `examples/asistente.soma`: aprende respuestas con acciones `!x` que
  `accion()` sustituye (herramientas, persona, interlocutor, `recuerdos`).
  Tests: `TestImport`, `TestAssistant`.
- Detalle: el apunte de la red se guarda con `interlocutor("")`, o saldría
  en `recuerdos` de la persona.

## Planes (rama `voz`, 2026-12-17; paso 6)

`no: A ; B ; C` enseña un plan (respuesta con la palabra `PASO` = `;`).
`cumplir`/`hacer` en `examples/asistente.soma`: cada paso que `conoce` (todas
sus palabras con neurona, sin crear ninguna) y sin acción `!x` se pasa por la
red como una frase; el resto se dice. Sin bucles: `vistos` (camino) y máx. 5
niveles; un paso igual a su objetivo se dice. Test `TestAssistant.test_plans`;
benchmark `benchmarks/bench_planes.py` (`LIB=` cambia la biblioteca, `VER=1`).

- `lib/aprende`: `ranuras` es ahora un diccionario por `ranura(paso, k)`:
  `"k"` en el primer paso (las respuestas sin `;` y los apuntes viejos `rK`
  quedan igual, suite entera verde sin tocar nada) y `"paso.k"` después.
- Resultado (4×4, semillas 110–121): nunca vistos 76 % (mín. 50) frente a 9 %
  con posición absoluta; azar 6 %. Falla el último paso cuando ese sitio es el
  objeto para unos verbos y una palabra fija para otros (interacción).
- `s` no vale como variable (unidad): por eso `np`.

**Buscar y comprobar (2026-12-18)**: `responder(sec)` en `lib/aprende` →
`[respuesta, comprobada]`; lo usan la demo del diálogo y el asistente en vez de
`leer_respuesta(activar(...))`. La red propone (lo más votado) y lo aprendido
comprueba cada paso: *impulsores* (entradas de más peso hacia la neurona, con
empate a `DUDA` = 0.02), *moldes* (cada paso enseñado: por palabra, sitios de su
frase que la impulsaban, o el suyo si es copia) y *papeles* (`memo["papeles"]`:
«posición|palabra» → «sitios|largo»). Si algún paso no vale, rellena cada molde
con lo más votado que vale y elige por votos medios (incluido `;`/FIN del final).
Sin nada, devuelve lo de siempre con `falso`. Tests:
`TestLearningDialogue.test_searches_and_checks_plan_for_new_goal`.
- Medido (semillas nuevas 300–311/300–303): nunca vistos 99 % (4×4, mín. 88) y
  100 % (6×6) frente a 66 % y 68 %; combina y orden siguen al 100 %. Las
  semillas 110–113 y 200–211 se usaron para ajustar.
- Lo que hizo falta, probado por partes: el copia-desde-sitio solo (69→78 %);
  sin papeles, `hierve agua` validaba `seca leche` (6×6 igual que antes); con
  sitios de impulso en vez del propio en las copias salía `seca lava`.
- Fallo que queda: mezcla moldes del mismo largo con papeles iguales
  (`lee te peso` de `pon te encima` + `lee el peso`).
- El asistente comprueba además que cada paso **salió bien**: `accion` devuelve
  `[texto, bien]`, `cumplir`/`hacer` devuelven si todo fue bien y el plan para
  con «No he podido con «paso»: paro aqui.» (`TestAssistant.test_plan_stops_when_a_step_fails`).

## Ola EN CURSO: voz (rama `voz`, 2026-12-17)

Paso 1 de la ola SIGUIENTE. Decisión: voz **dentro del proceso** (whisper.cpp
como submódulo y libespeak-ng), no programas externos por variable de
entorno como `SOMA_EMBED_CMD`. Hecho y en verde (`make test` + ASan):
`escuchar([wav])`, `decir(x [, wav])`, `soma_sim escuchar|decir|grabar`,
`TestVoice`, demo `examples/vm_voz_demo.soma`, CI con submódulo y paquetes,
docs en `LENGUAJE.md` («Voz»), banco de voz (`benchmarks/frases_voz.txt`,
`grabar_voz.sh`, `bench_voz.c`/`bench_voz.py` compara modelos) y
`tools/voz_dataset.py` (corta una grabación por pausas y la transcribe en
LJSpeech a 22 050 Hz para entrenar una voz Piper).

- Velocidad: el codificador de whisper trabaja sobre 30 s; recortar
  `audio_ctx` a la duración + 64 da ~3 s por frase frente a ~21 s (small,
  4 núcleos), a cambio de algo de precisión en frases muy cortas
  (`SOMA_VOZ_COMPLETO=1` lo desactiva). `SOMA_VOZ_DEBUG=1` muestra por
  stderr nivel, umbral, pico y el texto crudo de whisper. Modelos base: más rápidos pero
  entienden bastante peor; se descartaron.
- Alucinaciones: whisper devuelve «[Música]»/«[Silencio]» con silencio o
  ruido. Se filtra por energía (pico < 0.003 → "" sin cargar el modelo),
  `no_speech_prob` > 0.6 y quitando `[…]`, `(…)`, `*…*`.
- espeak-ng es robótico: con su voz, palabras sueltas («adiós») se oyen mal;
  los tests usan frases largas. Piper sonaría mejor (no instalado).
- Falta: probarlo con voz real por micrófono (solo se comprobó que el
  micrófono abre y devuelve "" en silencio), entrenar/probar la voz Piper y
  publicar. El informe está escrito: §29 de
  `SOMA_modelos_sinapsis_topologias.md` en el repo de docs.

## Ola: palabras, combinaciones y secuencias (2026-12-17)

Objetivo del usuario: que el diálogo aprenda de las respuestas, deduzca
combinaciones no vistas y aprenda el orden. Demo
`examples/vm_dialogo_aprende_demo.soma`; nativa 42 `parecido(a, b)`; tests en
`TestLearningDialogue` y `test_parecido_relates_two_words`; benchmarks
`bench_dialogo_aprende.py` (N frases), `bench_dialogo_combina.py` (N×N
animal-color) y `bench_dialogo_orden.py` (K parejas con el orden invertido).
Resultados con semillas nuevas (100–111) en `docs/LENGUAJE.md` («Un diálogo
que aprende») y en el informe §27.

- **Desnormales**: el 90 % del tiempo del diálogo eran conductancias y trazas
  decayendo en números desnormales. `syn_flush` (synapse.h) corta a 0 por
  debajo de 1e-200 en C, VM y eventos: bit a bit idéntico en 25
  configuraciones, 7× más rápido. Si aparece otro decaimiento sin fin,
  pasarlo también por `syn_flush`.
- **Sinapsis quieta** = sin g, sin pendiente y, en triplet/BCM, con trazas a
  0 (`chemical_traces_zero`). Antes las trazas se congelaban en 1 tras un
  spike post; arreglado en `sim.c` y `vm_do_tick` a la vez (equivalencia),
  fijado por `test_vm_triplet_quiet_traces_decay`. Cambia <1 % los spikes
  de las redes triplet.
- **Respuesta por partes + regla contrastiva** (ya en el prototipo): es lo
  que generaliza (100 % en combinaciones 4×4 y 6×6 nunca vistas).
- **Sinónimos**: una palabra nueva con `parecido` en [0.6, 1) comparte la
  neurona de la conocida. Parecido 1 sin ser idéntica = otra tilde («té» y
  «te»): no se une. Las palabras con tilde diacrítica (lista en
  `vm_is_diacritic_word`) solo se parecen a sí mismas: el léxico unía «cómo»
  con «comes» y confundía frases.
- **Orden bajo demanda**: solo cuando dos lecciones tienen el mismo conjunto
  de palabras en otro orden y otra respuesta (`vigilar_orden`; la misma
  frase con otra respuesta es una corrección, no un conflicto), ese
  conjunto se representa **solo** por parejas «a>b». Parejas siempre: 88 %
  en vez de 100 % con 6 frases. Palabras + parejas: empatan (8 %).
- `s`, `ms`… (unidades) como variable daban «Sentencia no valida»; ahora
  «nombre de variable no valido (reservado)» (`_reject_reserved_assignment`).
- Coste: cada `ensenar` repasa; con 16 frases una conversación del
  benchmark (3 rondas + examen) tarda ~15 min de CPU.

**Fallos previos arreglados después (2026-12-17, misma rama)**:

- HH: `crossed` marca el cruce de 0 mV en cualquier subpaso (antes solo el
  último: 19 spikes/s con dt 0.1 frente a 69). `example_hh.soma` da 14 en
  200 ms por las dos vías; la HH calibrada ya responde (29 spikes, antes 1).
- Sesiones: `vm_destroy` aborta la sesión abierta (`vm_abort_open_session`)
  y `abrir_sesion` aborta las abiertas de un pid muerto del mismo host
  (`vm_abort_dead_sessions`, `kill(pid, 0)`/ESRCH). La de un proceso vivo
  o de otro host sigue dando conflicto.
- Fechas: `vm_now_text` escribe UTC ISO 8601 con ms en todas las columnas
  de fecha. Las filas viejas conservan el tiempo simulado (no se puede
  recuperar la fecha real): al consultar por día, filtrar `LIKE '____-%'`.
- Memoria por cuerpo: `vm_brain` (sesión o "default"). Filtran por cuerpo
  la búsqueda literal, FTS (JOIN con engrams), el respaldo completo y la
  etapa 2 de híbrida y similar (vec0 y engram_dims no pueden: se descartan
  ahí). `MEM_FORGET` por saliencia y `consolidar` (GROUP BY brain_id,
  contenido) no cruzan cuerpos. `vm_cand_sql` enlaza ?2 al cuerpo si la
  consulta lo usa.

- Sandbox: con salida > 64 KB el padre dejaba de leer, el hijo se bloqueaba
  escribiendo y se informaba timeout. Ahora sigue leyendo, descarta lo que no
  cabe y termina con `[salida recortada]` (caso en `test_cli.sh`).

- Snapshot: `snapshot_synapses` tiene clave `(brain, syn_idx)` (antes
  `(brain, pre, post)`), así que `cargar` conserva los números y una pareja
  puede tener básica + química. Las DBs viejas se migran al abrir
  (`vm_migrate_snapshot_syn_idx`) con la numeración que les daba la carga
  antigua. El registro `synapses` del Apéndice B sigue con `UNIQUE (pre,
  post)`: se inserta con `OR IGNORE` y guarda la primera de la pareja.

## Ola SIGUIENTE (planificada 2026-12-17, empezar al cerrar la de arriba)

**Dónde seguir (2026-12-18, tarde):** v0.6.0 publicada en main; ola de escala y dormir (v0.7.0) subida en `escalar-aprendizaje`. Antes:
PR #6 a `main` abierta (incluye la #5). La regla «Proteger main» pide 1 revisión
aprobada: falta que Fabian decida cómo fusionarla. Docs subidas a
`documentacion-soma` (§30–§31). `dist/soma_0.6.0_amd64.deb` hecho; la release de
GitHub se publica cuando la PR esté en `main`. Sigue
pendiente que Fabian pruebe el asistente (`soma vmrun
…/examples/asistente.soma asistente.db`) y la voz con el micro externo.

Asistente en el propio lenguaje (objetivo: algo como JARVIS). El usuario la
quiere **después** de terminar lo pendiente de la ola `dialogo-aprende` (ya
cerrada). Los fallos previos que la afectaban (sesiones bloqueadas, fechas
simuladas, memoria compartida entre cuerpos) ya están arreglados. Patrón: primitivas que
llaman a programas externos por variable de entorno, como `SOMA_EMBED_CMD`,
con programas falsos en los tests para que `make test` no necesite modelos.

1. **Voz**: en curso, ver la ola de arriba (dentro del proceso, no por
   comandos externos). Equipo: 7 GB RAM, 4 núcleos.
2. **Persona**: hecho (ver «Persona» arriba).
3. **Memoria episódica**: hecho (ver «Memoria episódica» arriba).
4. **Herramientas**: hecho (ver «Herramientas» arriba).
5. **Comprensión y razonamiento**: DECIDIDO (2026-12-17) por el usuario:
   «todo se tiene que hacer con soma, nada externo o híbrido». Nada de LLM
   (`pensar()` vía `SOMA_LLM_CMD`) ni híbrido: se construye con la red y el
   lenguaje de Soma, sin preentrenar. No volver a proponerlo.
6. **Planificación**: hecho (ver «Planes»): enseñado, deducido, buscado para una
   meta nueva y comprobado paso a paso (con lo aprendido y con el resultado).
7. **Aprendizaje de correcciones**: hecho, conectado en
   `examples/asistente.soma` (ver «import y asistente»).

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
  con tilde. `lex_normalize` (lexicon.c) es la única normalización de palabras y la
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
  curso (este fichero).
- Respaldo: los hooks `post-commit`/`pre-push` copian el repo a la bóveda
  cifrada del disco NAILY (`~/1GITPERSONAL/Soma.git`, script
  `~/.local/bin/respaldo-git`) si está abierta. El usuario lo quiere sí o
  sí: commitear en local a menudo, aunque sea «En curso».
- Publicar solo lo que esté al 100 % (tests, ASan, medido con semillas
  nuevas y documentado), con la identidad git `Fabian` ya configurada en
  local: código en este repo y docs en la rama `documentacion-soma` de
  INFORMES-DOCUMENTACION.
