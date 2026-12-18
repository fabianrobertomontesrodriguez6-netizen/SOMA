# Ejemplos

Ejecutar desde la raíz del repo, tras `make`.

## Programas `.soma`

| Archivo | Qué muestra |
|---|---|
| `example1_neuron.soma`, `neuron_example.soma` | Una neurona LIF |
| `example2_neuron_izhikevich.soma` | Una neurona Izhikevich |
| `example_adex.soma`, `example_hh.soma`, `example_multi.soma` | AdEx, Hodgkin-Huxley y bicompartimental |
| `example3_two_basic.soma`, `example4_two_chemical.soma` | Par de neuronas con sinapsis básica o química |
| `example5_network.soma` | Red de tres neuronas |
| `vm_body_demo.soma` | Cuerpo con memoria, sesión y snapshot (solo `vmrun`) |
| `vm_aprende_demo.soma` | Bucle que ajusta la corriente hasta lograr un objetivo de disparo (solo `vmrun`) |
| `vm_funciones_demo.soma` | Funciones y recursión: busca la corriente que da 60 Hz (solo `vmrun`) |
| `vm_dialogo_demo.soma` | Textos y memoria: guarda lo que le cuentas y responde preguntas (solo `vmrun`) |
| `vm_listas_demo.soma` | Listas y diccionarios: respuesta de una neurona a varias corrientes (solo `vmrun`) |
| `vm_recompensa_demo.soma` | Aprendizaje por recompensa: asocia señales y respuestas, y las cambia (solo `vmrun`) |
| `vm_crecimiento_demo.soma` | Una red que crea una neurona cuando no puede resolver una tarea (solo `vmrun`) |
| `vm_aprendizaje_estable_demo.soma` | Aprende 18 casos por etapas sin olvidar los primeros (solo `vmrun`, unos 20 s) |
| `vm_dialogo_aprende_demo.soma` | Diálogo que aprende de tus respuestas («bien», «no: …»), deduce combinaciones que no le enseñaste, entiende sinónimos y distingue el orden cuando importa; la red está en `lib/aprende.soma` (solo `vmrun`) |
| `vm_voz_demo.soma` | Conversación por voz con persona (Ada, `lib/persona.soma`): recuerda lo que le cuentas (necesita micrófono) |
| `vm_episodica_demo.soma` | Memoria episódica: quién te dijo cada cosa y cuándo («soy Ana», «que te dije hoy») |
| `vm_herramientas_demo.soma` | Herramientas del sistema con lista blanca (`lib/herramientas.soma`) y confirmación (hora, fecha, espacio) |
| `asistente.soma` | El asistente: aprende respuestas con acciones (`!hora`, `!nombre`, `!hoy`…), sabe con quién habla y recuerda entre sesiones; voz opcional |

```sh
python3 -m src.soma run   examples/example1_neuron.soma     # vía C, escribe run.csv
python3 -m src.soma vmrun examples/vm_aprende_demo.soma     # vía VM -> 260 (pA) y 11 (intentos)
python3 -m src.soma vmrun examples/vm_dialogo_demo.soma memoria.db   # diálogo; recuerda entre ejecuciones
```

## Ensamblador de la VM

Los `vm_*.txt` son programas de bajo nivel:

```sh
./build/soma_sim vm examples/vm_demo.txt
```
