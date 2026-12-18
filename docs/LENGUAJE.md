# Lenguaje Soma — guía de uso

**Estado:** diciembre 2026 · refleja el repo en la ola de voz (`escuchar`/`decir`/`grabar`).
Este documento es **vivo**: se actualiza con cada ola que toque el lenguaje, la VM o el CLI.
La referencia de diseño completa está en la tesis (`Documentos/TESIS.md`) y el plan en
[`NOTAS_COMPLETAS.md`](../NOTAS_COMPLETAS.md).

Soma es un lenguaje para construir **cuerpos neuronales**: programas que declaran neuronas,
sinapsis y redes, las simulan y guardan memoria y estado en una base de datos SQLite que
persiste entre sesiones. Hay dos vías de ejecución del mismo programa:

- **vía C** (`soma run`): el frontend Python traduce `.soma` a C y lo compila con gcc.
  Es la vía rápida y la que soporta todas las variantes del runtime.
- **vía VM** (`soma vmrun`): el frontend traduce `.soma` a bytecode de pila y lo ejecuta la
  VM escrita en C (`soma_sim vm`). Es la arquitectura de la tesis (§4.7) y la que da
  acceso a las primitivas del cuerpo (memoria, sesiones, transacciones, scripts).

---

## Índice

1. [Instalación y primeros pasos](#1-instalación-y-primeros-pasos)
2. [Estructura de un programa](#2-estructura-de-un-programa)
3. [Léxico y sintaxis](#3-léxico-y-sintaxis)
4. [Unidades y análisis dimensional](#4-unidades-y-análisis-dimensional)
5. [Neuronas](#5-neuronas)
6. [Sinapsis](#6-sinapsis)
7. [Redes](#7-redes)
8. [Bloque launch](#8-bloque-launch)
9. [Sentencias del cuerpo](#9-sentencias-del-cuerpo)
10. [Las dos vías: C y VM](#10-las-dos-vías-c-y-vm)
11. [CLI de referencia](#11-cli-de-referencia)
12. [Ensamblador de la VM](#12-ensamblador-de-la-vm)
13. [Ejemplos completos](#13-ejemplos-completos)
14. [Errores comunes](#14-errores-comunes)
15. [Limitaciones actuales](#15-limitaciones-actuales)
16. [Cómo mantener esta guía](#16-cómo-mantener-esta-guía)

---

## 1. Instalación y primeros pasos

### Con el paquete (Ubuntu/Debian)

La forma normal de instalar Soma es su paquete `.deb`. Se construye desde el repo y se
instala con apt, que trae también las bibliotecas que necesita (SQLite, espeak-ng,
PulseAudio):

```sh
make deb                                      # -> dist/soma_*_amd64.deb
sudo apt install ./dist/soma_*_amd64.deb
soma --version                                # -> soma 0.9.0 (la de VERSION)
soma vmrun /usr/lib/soma/examples/vm_dialogo_demo.soma memoria.db
```

Instala los comandos `soma` y `soma_sim`, los ejemplos en `/usr/lib/soma/examples` y esta
guía en `/usr/share/doc/soma/LENGUAJE.md`. Desinstalar: `sudo apt remove soma`. El
paquete lleva el modelo de voz si el repo lo tiene (`make modelos`; así pesa ~175 MB);
`make deb SIN_MODELO=1` lo deja fuera (~3 MB) y entonces `escuchar` necesita
`SOMA_WHISPER_MODEL`. `make deb` prueba el paquete al terminar: lo descomprime en otra
carpeta y ejecuta `soma` y `soma_sim` desde allí. `soma run` necesita `gcc` (el paquete lo
recomienda).

La versión está en el fichero `VERSION` de la raíz: es la que dan `soma --version`,
`soma_sim --version` y el nombre del paquete. Súbela antes de construir uno nuevo.

### Desde el repo

Requisitos: `gcc` (o `clang`), `make`, `bash`/`awk` para los tests y `python3`. Para la
voz (`escuchar`, `decir`) también `g++` y `cmake` (compilan whisper.cpp, una vez, en
`build-deps/`), `libpulse-dev` y `libespeak-ng1`:

```sh
git submodule update --init   # third_party/whisper.cpp
make modelos                  # modelo de whisper para escuchar (~190 MB, una vez)
```

```sh
make                        # compila build/soma_sim (runtime C + VM)
make test                   # tests C + CLI + frontend (necesita verde antes de publicar)
./build/soma_sim alive      # -> Soma alive

# El frontend se usa como módulo (no hay instalación del paquete):
PYTHONPATH=src python3 -m soma check examples/example1_neuron.soma
PYTHONPATH=src python3 -m soma run   examples/example1_neuron.soma   # vía C
PYTHONPATH=src python3 -m soma vmrun examples/example1_neuron.soma   # vía VM
```

`soma run` escribe su CSV (`run.csv` por defecto) en el directorio actual. `soma vmrun`
acepta una base de datos opcional: `soma vmrun programa.soma cuerpo.db`.

---

## 2. Estructura de un programa

Un programa `.soma` es una secuencia libre (el orden no importa, salvo que el último
`launch` gana) de:

```soma
# declaraciones
neuron LIF { ... }
synapse chemical { ... }
network default { ... }

# bibliotecas escritas en Soma (opcional; ver «Módulos» en la sección 9)
import aprende

# motor de simulación (opcional; por defecto duration 100 ms, dt 0.1 ms)
launch {
    duration 100
    dt 0.1
}

# cuerpo del programa (opcional; solo vía VM)
pensar 1000
spikes 0
recordar "gato negro" saliencia = 0.9
recuperar "gato"
guardar "demo"
```

Si hay sentencias de cuerpo, **sustituyen al tick implícito** en la vía VM: el programa
hace exactamente lo que pide el cuerpo. La vía C rechaza programas con cuerpo con un
mensaje que remite a `soma vmrun`.

La forma del programa decide qué se ejecuta:

| Forma | Vía C | Vía VM |
|---|---|---|
| 1 neurona, sin sinapsis | neurona única | neurona única |
| 2 neuronas + 1 sinapsis | par pre→post | par pre→post |
| varias neuronas sin sinapsis | no | sueltas; las conecta el cuerpo con `conectar` |
| bloque `network` | red completa | red completa (≤64 neuronas) |

---

## 3. Léxico y sintaxis

- **Identificadores**: `[A-Za-z_][A-Za-z0-9_]*`.
- **Números**: enteros o decimales, con signo opcional (`-70`, `0.02`).
- **Unidades**: se pegan al número (`20ms`, `-70mV`, `250pA`, `1.5nS`, `10Hz`, `100MOhm`).
  Unidades reconocidas: `ms`, `mV`, `pA`, `nS`, `Hz`, `s`, `mM`, `MOhm`.
- **Textos**: entre comillas dobles y en una sola línea (`"gato negro"`). Escapes: `\n`,
  `\t`, `\"` y `\\`; cualquier otro es un error, así que una ruta de Windows se escribe
  `"c:\\datos"`.
- **Llaves y separadores**: `{ } ( ) [ ] : , = ->`.
- **Mayúsculas y minúsculas importan**: `LIF` es tipo de neurona; `lif` no.
- Los parámetros de un bloque se separan por comas o saltos de línea indistintamente.
- Los errores de sintaxis llevan **línea:columna**: p. ej.
  `Sintaxis error l3:c19: tipo de engrama no valido: inventada`.
- Los errores del cuerpo al ejecutarse también: `error VM l4:c16: division por cero`. En
  una recursión excesiva señalan la llamada que superó el límite.

- **Comentarios**: de `#` al final de la línea.
- Una palabra desconocida en el nivel superior o dentro de un bloque del cuerpo es un
  error. Dentro de `neuron`, `synapse`, `network` y `launch` aún se ignora en silencio.

---

## 4. Unidades y análisis dimensional

Las unidades son opcionales, pero si están presentes deben ser las correctas para el
parámetro: el parser las valida y reporta el error con línea:columna.

| Parámetro | Unidad esperada |
|---|---|
| `tau_m`, `delay`, `tau_rise`, `tau_decay`, `delta_t`, `tau_w`, `tau_d`, `duration`, `dt` | `ms` |
| `v_rest`, `v_thresh`, `v_reset`, `reversal`, `inhibitory_reversal` | `mV` |
| `r_m`, `r_d` | `MOhm` |
| `i_ext`, `b`, `i_dend`, `inject` | `pA` |
| `conductance`, `a`, `g_c`, `inhibitory_conductance` | `nS` |

Ejemplo de error:

```soma
neuron LIF { tau_m: 20mV }   # ERROR: unidad invalida para tau_m: se esperaba ms, recibido mV
```

Convención del runtime: tiempo en ms, voltaje en mV, corriente en pA, resistencia en MOhm
(`1 MOhm * 1 pA = 1 µV = 1e-3 mV`).

---

## 5. Neuronas

Sintaxis: `neuron <Tipo> { parámetro: valor unidad, ... }`. Usa siempre la palabra
`neuron`: sin ella el parser adivina el tipo por los parámetros y solo acierta con LIF e
Izhikevich (`AdEx { tau_m: ... }` se interpretaría como LIF).

```soma
neuron LIF {
    tau_m: 20ms
    v_rest: -70mV
    v_thresh: -55mV
    v_reset: -75mV
    r_m: 100MOhm
    i_ext: 250pA
}
```

### Tipos y parámetros

| Tipo | Parámetros (defecto en `.soma`) |
|---|---|
| `LIF` | `tau_m` 20 ms · `v_rest` -70 mV · `v_thresh` -55 mV · `v_reset` -75 mV · `r_m` 100 MOhm · `i_ext` 0 pA |
| `Izhikevich` | `a` 0.02 · `b` 0.2 · `c` -65 mV · `d` 8 · `v0` -70 mV · `i_ext` 0 |
| `AdEx` | `tau_m` 20 ms · `v_rest` -70 mV · `v_thresh` -50 mV · `v_reset` -60 mV · `r_m` 100 MOhm · `delta_t` 2 ms · `tau_w` 30 ms · `a` 2 nS · `b` 60 pA · `i_ext` 0 pA |
| `HH` | `i_ext` 0 (en **µA/cm²**, no pA: no le pongas unidad) |
| `Multi` | `tau_m` 20 ms · `v_rest` -70 mV · `v_thresh` -55 mV · `v_reset` -75 mV · `r_m` 100 MOhm · `tau_d` 20 ms · `v_rest_d` = `v_rest` · `r_d` 100 MOhm · `g_c` 10 nS · `i_ext` 0 pA · `i_dend` 0 pA |

Notas de modelo:

- **LIF**: `v[t+1] = v[t] + (dt/tau_m)·(R_m·I − (v[t] − v_rest))`; al cruzar el umbral, reset.
- **Izhikevich**: `dv = 0.04v² + 5v + 140 − u + I`, `du = a(bv − u)`; al cruzar `v ≥ 30`:
  `v = c`, `u += d`.
- **AdEx**: adaptación exponencial; `b` es el salto de adaptación por spike (con `b=0` no hay
  adaptación, con `b` alto la tasa cae).
- **HH**: Hodgkin-Huxley clásico (canales `m`, `h`, `n`); `i_ext` en µA/cm².
- **Multi**: bicompartimental soma–dendrita; la corriente sináptica entra por la dendrita y
  `EXCITE` suma al soma.

Los cinco modelos corren en ambas vías (C y VM).

---

## 6. Sinapsis

Sintaxis: `synapse <tipo> { ... }`. Tipos:

| Tipo | Qué es | Parámetros propios |
|---|---|---|
| `basic` | pulso de conductancia al vencer el retardo | `delay`, `conductance`, `reversal` |
| `chemical` | AMPA con doble exponencial | + `tau_rise`, `tau_decay` |
| `nmda` | química con bloqueo Mg²⁺ dependiente de voltaje | + taus lentos |
| `gabaa` | inhibidora rápida (preset reversal -80 mV) | — |
| `gabab` | inhibidora lenta (preset reversal -90, taus 50/100) | — |
| `electrical` | unión de hendidura (gap junction), bidireccional, sin STDP | `conductance` |

```soma
synapse chemical {
    delay: 5ms
    conductance: 50nS
    reversal: 0mV
    tau_rise: 0.5ms
    tau_decay: 10ms
}
```

En una red, la sinapsis declarada es la **plantilla**: sus parámetros se aplican a las
conexiones generadas. Admite además los parámetros de red de la sección 7.

---

## 7. Redes

```soma
network default {
    neurons [neuron1, neuron2, neuron3]
    synapses [synapse1]
}
```

Hoy el codegen usa **las neuronas declaradas en orden** y **como máximo una sinapsis
plantilla**; las listas del bloque `network` son declarativas. Los parámetros de la red se
escriben en el bloque de la sinapsis plantilla:

```soma
neuron LIF { i_ext: 115pA }
neuron LIF { i_ext: 115pA }
neuron LIF { i_ext: 115pA }
synapse chemical {
    conductance: 1.5nS
    inhibitory_fraction: 0.2
    inhibitory_conductance: 4.5nS
    connect_prob: 0.5
    plasticity: triplet
}
network default { neurons [neuron1, neuron2, neuron3] synapses [synapse1] }
launch { duration 100 dt 0.1 }
```

Con esto, `soma run` resume `network: 3 neuronas, 3 sinapsis, 5 spikes` y `soma vmrun`
imprime el conteo por neurona (0 / 2 / 3), que suma lo mismo.

> `noise_sigma`, `corr_noise_frac` y `adapt_*` solo existen en la vía C: la VM no tiene
> ruido gaussiano y los rechaza con un error explícito (no los ignora).

### Parámetros de red

| Parámetro | Defecto | Significado |
|---|---|---|
| `connect_prob` | 1.0 si ≤10 neuronas, 0.01 si no | probabilidad de conexión |
| `inhibitory_fraction` | 0.2 | fracción de neuronas inhibidoras |
| `inhibitory_reversal` | -80 mV | reversal de la inhibición |
| `inhibitory_conductance` | 50 nS | conductancia inhibidora |
| `inhibitory_delay` | 2 ms | retardo inhibidor |
| `inhibitory_tau_rise` / `inhibitory_tau_decay` | 0.3 / 3.0 ms | cinética inhibidora |
| `topology` | `random` | `random` · `spatial` · `smallworld` · `scalefree` · `layered` |
| `topo_param` | 0 | σ (spatial) · β (smallworld) · m (scalefree) · capas (layered) |
| `plasticity` | `pairwise` | `pairwise` · `triplet` · `bcm` |
| `dopamine` | 1.0 | factor modulador del STDP |
| `homeo_target_hz` | 0 (off) | tasa objetivo de la homeostasis de umbral |
| `homeo_eta` / `homeo_tau` | 0.1 / 1000 ms | ganancia y constante del estimador |
| `prune_period` | 0 (off) | poda estructural cada N pasos |
| `prune_w_threshold` | 0.05 | poda sinapsis con peso menor |
| `noise_sigma` | 0 pA | σ del ruido gaussiano por paso |
| `corr_noise_frac` | 0 | fracción [0,1] de la varianza del ruido compartida por paso |
| `adapt_step` / `adapt_tau` | 0 pA / 100 ms | adaptación por spike |
| `delay`, `conductance`, `reversal`, `tau_rise`, `tau_decay` | según tipo | parámetros de la sinapsis plantilla |

Salida de red: CSV de eventos `time_ms,neuron` (o `time_ms,v_mv` con monitor `record`).

---

## 8. Bloque launch

```soma
launch {
    duration 100      # ms
    dt 0.1            # ms
    solver euler      # euler | midpoint (vía C; la VM usa su propio tick)
    mode spikes       # full | spikes
    inject 120pA      # sobrescribe i_ext
    record 0          # monitoriza la neurona 0 (traza de voltaje)
}
```

| Campo | Defecto | Comportamiento |
|---|---|---|
| `duration` | 100 ms | duración de la simulación |
| `dt` | 0.1 ms | paso de integración (la VM lo honra con `SET_DT`) |
| `solver` | `euler` | `euler` o `midpoint` en la vía C; la VM no lo usa |
| `mode` | `full` | `spikes` escribe solo filas de spike |
| `inject` | — | fija `i_ext` (pA) de la neurona/par |
| `record` | — | `record k`: traza de voltaje de la neurona k |

`record` manda sobre `mode spikes`. En la vía C: en neurona única escribe la traza
completa `time_ms,v_mv,spike`; en red, `time_ms,v_mv` de la neurona indicada. El par
siempre escribe su propia traza completa (`time_ms,v_pre_mv,v_post_mv,g_syn_ns,pre_spike,post_spike`),
con o sin `record`. En la VM imprime `time_ms,v_mv` una fila por paso (sin la fila inicial
`t=0` en neurona única, diferencia declarada) y no se permite con cuerpo de sentencias.
`record` fuera de rango se rechaza.

---

## 9. Sentencias del cuerpo

Las sentencias van después de las declaraciones (o en cualquier punto de nivel superior) y
solo se ejecutan por la vía VM. `en_transaccion { ... }` agrupa sentencias.

| Sentencia | Efecto | Opcode VM |
|---|---|---|
| `pensar N` | avanza N pasos (dt de la VM) | `TICK` |
| `excitar idx con pA` (o `excitar idx pA`) | suma corriente a la neurona idx | `EXCITE` |
| `spikes idx` | imprime el conteo de spikes de idx | `SPIKES`, `PRINT` |
| `recordar txt [como TIPO] [saliencia = S]` | guarda un engrama (TIPO por defecto `episodica`, S por defecto 0.5) | `MEM_STORE` |
| `recuperar txt [limite = K]` | imprime el score (o K scores) que contienen txt | `MEM_RECALL` / `MEM_LIST`, `PRINT` |
| `recuperar_hibrido txt [limite = K]` | imprime los K mejores por score híbrido (0.7·((cos+1)/2) + 0.3·hit textual) | `MEM_RECALL_HYBRID`, `PRINT` |
| `replay [limite = K]` | refuerza una muestra de engramas recuperados (+0.05 por recuperación, tope 1.0) | `MEM_REPLAY`, `POP` |
| `olvidar ID` | borra el engrama ID | `MEM_FORGET_ID`, `POP` |
| `consolidar` | fusiona duplicados exactos (conserva el más reciente) | `MEM_CONSOLIDATE`, `POP` |
| `guardar "cuerpo"` | guarda el snapshot de la red (neuronas, sinapsis, pesos, plasticidad); los recuerdos ya están en la base de datos | `SNAPSHOT_SAVE` |
| `cargar "cuerpo"` | carga el snapshot | `SNAPSHOT_LOAD` |
| `abrir_sesion "cuerpo"` | abre sesión (conflicto si otro programa vivo la tiene abierta; la versión del cuerpo sube al confirmar una transacción) | `SESSION_OPEN` |
| `cerrar_sesion` | cierra (rollback si hay transacción abierta) | `SESSION_CLOSE` |
| `ejecutar "script"` | ejecuta un script guardado en sandbox (BD readonly) e imprime su salida | `RUN_SCRIPT`, `POP` |
| `fn nombre(params) { ... }` | define una función (solo en el nivel superior) | código tras `HALT` |
| `retorna [expr]` | termina la función con ese valor (0 si se omite) | `RETURN` |
| `nombre(args)` | llama a una función y descarta su valor | `CALL`, `POP` |
| `en_transaccion { ... }` | transacción SQLite con commit al final | `TX_BEGIN` … `TX_COMMIT` |
| `[var] x = expr` | asigna una variable (número, texto, lista o diccionario) | `STORE_GLOBAL` |
| `imprimir(expr, ...)` | imprime cada valor en su línea | `PRINT` |
| `si cond { ... } [sino { ... }]` | condicional; admite `sino si` | `JUMP_IF_FALSE`, `JUMP` |
| `mientras cond { ... }` | repite mientras la condición no sea 0 | `JUMP_IF_FALSE`, `JUMP` |
| `para i en rango(...) { ... }` | repite con `i` de inicio a fin (sin incluir el fin) | `LOAD`/`STORE`, `JUMP` |
| `para x en colección { ... }` | recorre una lista, las claves de un diccionario o las letras de un texto | `COLLECTION_LEN`, `INDEX` |
| `x[i] = expr` | cambia un elemento de una lista o de un diccionario | `SET_INDEX`, `POP` |

Tipos de engrama: `episodica` (0), `semantica` (1), `procedimental` (2), `asociativa` (3),
`identidad` (4), `emocional` (5).

#### Memoria por cuerpo y fechas

- **Cada cuerpo tiene su memoria.** Sin sesión, `recordar` guarda en el cuerpo `default` y
  las búsquedas (`recuperar`, `recuperar_texto`, `recuperar_similar`, `recuperar_hibrido`)
  solo miran ahí; con `abrir_sesion "x"`, en `x`. `consolidar` no funde recuerdos de cuerpos
  distintos. Para que dos programas compartan memoria, que abran el mismo cuerpo.
- **Fechas reales.** La base de datos guarda la fecha y hora reales en UTC con formato ISO
  8601 (`2026-12-17T15:04:05.123Z`) en `creado_en`, `ultimo_acceso`, sesiones, auditoría...
  Se ordenan como texto y SQLite las entiende: `date(creado_en, 'localtime')` da el día local.
- **Sesiones que nadie cierra.** Si un programa termina, o falla, sin `cerrar_sesion`, su
  sesión queda `abortada` y el cuerpo se puede volver a abrir. Si el proceso murió de golpe
  (`kill -9`, un apagón), la sesión se aborta la próxima vez que alguien abre ese cuerpo
  desde la misma máquina. Solo da «conflicto al abrir» la sesión de un programa que sigue
  vivo, o la de otra máquina.

#### Fuente y fecha de los recuerdos

Cada recuerdo guarda **de dónde** vino (su fuente: un sensor, un experimento, una persona)
y **cuándo**, con la fecha real. Son primitivas generales de la memoria:

```soma
fuente("sensor 1")                 # desde aquí, lo que se recuerde viene de «sensor 1»
recordar "temperatura alta"
fuente("")                         # sin fuente

imprimir(fuente_de("temperatura alta"))                   # sensor 1
imprimir(fecha_de("temperatura alta"))                    # 2026-12-18 10:31 (hora local)
imprimir(recuerdos_de("sensor 1", fecha_local(-7), ""))   # lo de la última semana
```

- `fuente(nombre)` fija la fuente de lo que se recuerde después (`""` la quita) y
  `fuente()` devuelve la actual.
- `recuerdos_de(fuente, desde, hasta)` devuelve una lista de textos del cuerpo, del más
  reciente al más antiguo (hasta 100). `fuente` es `""` para cualquiera y se compara
  exacta; `desde` y `hasta` son fechas locales `AAAA-MM-DD`, incluidas, o `""` sin
  límite.
- `fuente_de(texto)` y `fecha_de(texto)` buscan el recuerdo más reciente con ese contenido
  exacto (por ejemplo, el que devuelve `recuperar_similar`) y dan su fuente o su fecha
  local `AAAA-MM-DD HH:MM`; `""` si no hay.
- `fecha_local([dias])` es la fecha local de hoy más `dias` (`-1` = ayer), `AAAA-MM-DD`.
- Los recuerdos de antes de diciembre de 2026 guardaban tiempo simulado: no tienen fecha y
  solo salen con `desde` y `hasta` vacíos. Respetan el cuerpo de la sesión, como las demás
  búsquedas. `consolidar` puede fundir el mismo texto de dos fuentes en un recuerdo.

**Memoria episódica de una conversación** (`import episodica`, `lib/episodica.soma`,
escrita en Soma sobre esas primitivas): quién dijo cada cosa y cuándo.

```soma
import episodica
con_quien("Fabian")                # lo que se recuerde, lo dijo Fabian
recordar "mañana llevo el coche al taller"
imprimir(recuerdos("Fabian"))      # ["mañana llevo el coche al taller"]
imprimir(recuerdos("", "hoy"))     # todo lo de hoy, de cualquiera
imprimir(quien_dijo("mañana llevo el coche al taller"), interlocutor())   # Fabian Fabian
```

`recuerdos(quien [, periodo])` acepta `""` (siempre), `"hoy"`, `"ayer"`, `"semana"`
(desde hace 7 días) y `"mes"` (desde hace 30); `cuando(texto)` es `fecha_de`. Demo:
`examples/vm_episodica_demo.soma` (por texto: «soy Ana», «que te dije hoy», «quien te
dijo algo del coche?»).

### Variables, expresiones y control de flujo

`pensar`, `excitar`, `spikes`, `olvidar`, `saliencia` y el texto de `recordar`,
`recuperar` y `recuperar_hibrido` aceptan cualquier expresión. `limite` y los nombres de
`guardar`, `cargar`, `abrir_sesion` y `ejecutar` siguen siendo literales. Un valor es un
número, un texto, una lista o un diccionario: 0 y lo que está vacío son falsos y lo demás,
verdadero.

| Precedencia (menor a mayor) | Operadores |
|---|---|
| 1 | `o` |
| 2 | `y` |
| 3 | `==` `!=` |
| 4 | `<` `<=` `>` `>=` |
| 5 | `+` `-` |
| 6 | `*` `/` `%` |
| 7 | `-x`, `no x` |
| 8 | `**` (asocia a la derecha) |

`y` y `o` no evalúan el lado derecho si el izquierdo ya decide. `no` liga más que las
comparaciones: para negar una, escribe `no (a < b)`.

| Función | Valor |
|---|---|
| `spikes(i)` | spikes acumulados de la neurona i |
| `voltaje(i)` | voltaje actual de la neurona i |
| `recuperar(t)` | score del engrama más reciente que contiene t, o -1 |
| `recuperar_texto(t)` | contenido de ese mismo engrama, o `""` |
| `recuperar_similar(t)` | contenido del engrama más relacionado con t, o `""` si ninguno lo está |
| `leer_entrada()` | número leído de una línea de la entrada estándar |
| `leer_texto()` | la siguiente línea de la entrada estándar, como texto |
| `hay_entrada()` | 1 si queda entrada, 0 si se acabó; espera hasta saberlo |
| `texto(x)` `numero(t)` `es_numero(x)` | conversiones (ver «Textos») |
| `longitud(t)` `contiene(donde, que)` `minusculas(t)` | funciones de texto |
| `parecido(a, b)` | cuánto se relacionan dos palabras según el léxico, de 0 a 1 (ver «Textos») |
| `escuchar()` `escuchar(wav)` | lo que se dice al micrófono (o en un WAV), como texto (ver «Voz») |
| `decir(x)` `decir(x, wav)` | dice x por el altavoz (o lo escribe en un WAV); devuelve 1 |
| `configurar_voz(voz [, velocidad [, tono]])` | voz de `decir` (ver «Voz») |
| `fuente(nombre)` `fuente()` | fija o lee la fuente de lo que se recuerde (ver «Fuente y fecha») |
| `recuerdos_de(fuente, desde, hasta)` | lista de recuerdos de esa fuente entre dos fechas |
| `fuente_de(texto)` `fecha_de(texto)` | fuente y fecha local de ese recuerdo, o `""` |
| `fecha_local([dias])` | fecha local de hoy más `dias`, `AAAA-MM-DD` |
| `proceso(cmd, args, permiso, tiempo [, descripcion])` | ejecuta un programa del sistema (ver «Procesos y herramientas») |
| `trozo(x, inicio, fin)` `dividir(t, sep)` `unir(lista, sep)` | partes de un texto o una lista (ver «Listas y diccionarios») |
| `agregar` `quitar` `ordenar` `copiar` `claves` `obtener` | funciones de listas y diccionarios |
| `azar()` `semilla(n)` | número al azar en [0, 1); la misma semilla repite la serie |
| `conectar` `conexion` `peso` `fijar_peso` | conexiones entre neuronas (ver «Conexiones y recompensa») |
| `aprender_con_recompensa(ms)` `recompensar(r)` | aprendizaje por recompensa |
| `crear_neurona` `brotar` `podar` `desconectar` `neuronas` `conexiones` | crecimiento de la red (ver «Crecimiento») |
| `aprender_caso` `calibrar` `plasticidad` `fijar_plasticidad` | aprender casos nuevos sin olvidar (ver «Aprender sin olvidar») |
| `sin` `cos` `sqrt` `exp` `log` `abs` `min` `max` | funciones matemáticas |

- `rango(fin)`, `rango(inicio, fin)` o `rango(inicio, fin, paso)`. El paso es una constante
  distinta de 0. Inicio y fin se evalúan una vez, y reasignar `i` dentro del bloque no
  cambia las vueltas.
- Usar una variable antes de asignarla es un error. Si solo se asignó en una rama que no se
  ejecutó, falla al ejecutar con `variable no definida`.
- No pueden ser variables las sentencias y operadores del cuerpo, las palabras
  clave de las declaraciones (`dt`, `delay`...) ni las unidades (`s`, `ms`...).
- Límites de la VM: 128 variables y 16 `para` anidados.

`examples/vm_aprende_demo.soma` busca así la corriente que logra 10 spikes cada 200 ms:

```soma
mientras error != 0 y intentos < 50 {
    antes = spikes(0)
    pensar 2000
    error = objetivo - (spikes(0) - antes)
    intentos = intentos + 1
    si error != 0 { excitar 0 con 4 * error }
}
```

### Textos

```soma
nombre = leer_texto()
imprimir("Hola, " + nombre + ". Tu nombre tiene " + texto(longitud(nombre)) + " letras.")
recordar "nombre=" + nombre como identidad saliencia = 0.9
imprimir(recuperar_texto("nombre="))
```

- **Unir**: `+` une dos textos. Un texto y un número no se suman: usa `texto(n)` o
  `numero(t)`. Los demás operadores aritméticos rechazan los textos.
- **Comparar**: `==` y `!=` distinguen mayúsculas, y un texto nunca es igual a un número
  (`"5" == 5` es falso). `<`, `<=`, `>` y `>=` ordenan textos byte a byte: las mayúsculas
  van antes que las minúsculas y las letras con tilde, al final. Ordenar un texto con un
  número es un error.
- **Convertir**: `texto(n)` escribe el número como `imprimir` (6 cifras significativas),
  salvo los enteros, que salen completos hasta 10¹⁵. `numero(t)` admite espacios alrededor
  y falla si el resto no es un número decimal; compruébalo antes con `es_numero(t)`.
- **Caracteres**: `longitud` cuenta caracteres, no bytes. `minusculas` cubre el español y
  el resto de letras latinas hasta `Þ`, no otros alfabetos.
- **Leer**: `leer_texto()` falla si no queda entrada; pregunta antes con `hay_entrada()`.
- **Buscar**: `recuperar` y `recuperar_texto` buscan el texto literal (`%` y `_` no son
  comodines) sin distinguir mayúsculas, pero sí tildes: `"ano"` no encuentra «año».
- **Buscar por relación**: `recuperar_similar` compara palabras sin mayúsculas ni tildes y
  exige que coincida alguna con contenido; las muy comunes («el», «mi», «es», «qué»...) solo
  cuentan si no hay otras. Reconoce las formas de una misma palabra (`llamo`/`llamas`,
  `gato`/`gatita`) sin confundirla con otra parecida (`libro`/`libre`), y los sinónimos
  (`coche`/`automóvil`), que pesan menos que la palabra exacta. Gana el recuerdo que cubre
  mejor las palabras de la pregunta.
  - Los sinónimos salen de un tesauro y de `extensions/sinonimos_extra_es.txt`, donde puedes
    añadir los tuyos sin recompilar.
  - Compara palabras sueltas, no el sentido de la frase: una palabra ambigua vale en
    cualquiera de sus usos (`vino` también es de `venir`).
  - Con un embedder externo (`SOMA_EMBED_CMD`) basta además un coseno de 0.5, ajustable con
    `SOMA_SIMILAR_MIN` según el modelo.
  - El léxico se busca en `SOMA_LEXICO_DIR`, en `../extensions` junto al ejecutable y en
    `./extensions`. Si falta, solo se reconocen plurales y terminaciones parecidas.
- **Parecido**: `parecido(a, b)` mide con el mismo léxico cuánto se relacionan dos palabras:
  1 si son la misma (sin mayúsculas ni tildes), 0.9 si es otra forma de la misma
  (`coche`/`coches`, `llamo`/`llamas`), 0.7 si parecen compartir raíz pero el léxico no las
  conoce, 0.6 si son sinónimos (`coche`/`automóvil`) y 0 si nada. Con varias palabras da el
  mejor par. Una palabra con tilde diacrítica (`qué`, `cómo`, `té`, `tú`, `más`...) solo se
  parece a sí misma: sin la tilde es otra palabra, y «cómo» pasaría por «como», de comer.
  ```soma
  si parecido("automóvil", "coche") >= 0.6 { imprimir("significan lo mismo") }
  ```
- **Nombres**: las funciones internas pueden ser también variables (`texto = "a"`), porque
  una llamada se distingue por el paréntesis. Una `fn` no puede llamarse como ellas.
- **Límites de la VM**: 1 MiB por texto y 64 MiB en total; los que ya no se usan se liberan
  solos.

`examples/vm_dialogo_demo.soma` conversa con esto: guarda lo que le cuentas, con una
saliencia que depende de los spikes que provoca la frase, y contesta a las preguntas con el
recuerdo más relacionado. Con una base de datos recuerda entre ejecuciones:

```sh
python3 -m src.soma vmrun examples/vm_dialogo_demo.soma memoria.db
```

### `nulo`

`nulo` es «ningún valor»: sirve para decir que algo no está, distinto de `0` o `""`.

```soma
fn busca(d, clave, si_no = nulo) {
    si contiene(d, clave) { retorna d[clave] }
    retorna si_no
}
x = busca({"a": 1}, "b")
si x == nulo { imprimir("no está") }
imprimir(x, [1, nulo])          # nulo y [1, nulo]
```

- En una condición es falso; solo es igual a sí mismo (`nulo == 0` es falso).
- Puede ir en listas, en diccionarios (como valor) y como valor por defecto de un
  parámetro. `texto(nulo)` es `"nulo"` y `es_numero(nulo)`, 0.
- Operar con él es un error que lo dice: sumarlo, ordenarlo con `<`, usarlo de clave,
  pasarlo donde se espera un número o un texto (`se esperaba un numero y se recibio nulo`).
- En el ensamblador, `PUSH_NULL`.

### Listas y diccionarios

```soma
notas = [7, 9, 5]
agregar(notas, 10)
imprimir(notas[0], notas[-1], ordenar(notas))      # 7, 10 y [5, 7, 9, 10]

veces = {}
para palabra en dividir("el gato y el perro") {
    veces[palabra] = obtener(veces, palabra, 0) + 1
}
imprimir(veces)                # {"el": 2, "gato": 1, "y": 1, "perro": 1}
```

| Operación | Resultado |
|---|---|
| `[a, b, ...]`, `{clave: valor, ...}` | crean una lista o un diccionario; pueden ocupar varias líneas |
| `x[i]` | elemento, valor de una clave o letra de un texto |
| `x[i] = v` | cambia el elemento, o añade la clave; en una lista, `i` igual a la longitud añade al final |
| `lista + lista` | lista nueva con las dos |
| `longitud(x)`, `contiene(x, v)` | número de elementos; si `v` está en la lista o es una clave |
| `agregar(lista, v)` | añade al final y devuelve la misma lista |
| `quitar(x, i)` | saca el elemento o la clave y devuelve su valor |
| `trozo(x, inicio)`, `trozo(x, inicio, fin)` | parte de una lista o un texto, sin incluir `fin` |
| `ordenar(lista)` | lista nueva ordenada; todo números o todo textos |
| `claves(dic)` | lista de claves, en orden de inserción |
| `obtener(dic, clave, si_falta)` | valor de la clave, o `si_falta` si no está |
| `copiar(x)` | copia independiente (los elementos que sean colecciones se comparten) |
| `dividir(t)`, `dividir(t, sep)` | lista de partes de un texto: por espacios o por `sep` |
| `unir(lista, sep)` | texto con los elementos, que deben ser textos |

- **Índices**: empiezan en 0 y los negativos cuentan desde el final (`x[-1]` es el último).
  Uno fuera de rango es un error, igual que leer una clave que no está. El corchete va en la
  misma línea que lo que indexa.
- **Se comparten, no se copian**: tras `b = a`, cambiar `b` cambia `a`. Por eso una función
  puede modificar la lista que recibe, y también los elementos de una lista global, aunque
  no pueda reasignar la variable. Usa `copiar` para evitarlo.
- **Claves**: números o textos; `1` y `"1"` son distintas.
- **Recorrer**: `para` pasa también por los elementos añadidos a la lista durante el
  recorrido. En un diccionario recorre las claves que había al empezar.
- **Comparar**: `==` mira el contenido, y en un diccionario da igual el orden. `<` y `>` no
  se aplican a colecciones.
- **Escribir**: `imprimir` y `texto` las muestran como se escriben en el programa.
- **Reemplazar en un texto**: `unir(dividir(t, "gato"), "perro")`.
- **Memoria**: `recordar` solo guarda textos; convierte antes con `texto` o `unir`.
- **Límites de la VM**: 64 MiB entre textos y colecciones. Lo que deja de usarse se libera
  solo, aunque se contenga a sí mismo.

`examples/vm_listas_demo.soma` mide así la respuesta de una neurona a varias corrientes.


#### Acceso con punto

`x.campo` es lo mismo que `x["campo"]`, para diccionarios con claves de texto, y se puede
encadenar y asignar:

```soma
p = {"nombre": "Ana", "pos": {"x": 1}}
imprimir(p.nombre, p.pos.x)     # Ana y 1
p.pos.x = p.pos.x + 10
p.edad = 30                     # añade la clave, como p["edad"] = 30
```

Tras el punto va un nombre (también uno como `dt` o `s`); para claves con espacios o
números, los corchetes.

#### Listas y diccionarios en la memoria: JSON

La memoria guarda textos. `a_json(valor)` escribe cualquier valor como texto JSON y
`de_json(texto)` lo vuelve a leer, así que una lista o un diccionario se recuerda y se
recupera:

```soma
ficha = {"nombre": "Ana", "gustos": ["té", "música"], "edad": nulo}
recordar "ficha Ana " + a_json(ficha)
...
f = de_json(trozo(recuperar_texto("ficha Ana "), 10))
imprimir(f["gustos"][0])        # té
```

- Números (sin perder precisión), textos, listas, diccionarios y `nulo` (`null`) van y
  vuelven iguales. Al leer, `true`/`false` son 1/0.
- JSON solo tiene claves de texto: una clave numérica se escribe como texto y al leer es
  un texto (`{7: "a"}` vuelve como `{"7": "a"}`), igual que en Python.
- Es un error escribir un número infinito o una lista que se contiene a sí misma, y leer
  un JSON mal formado (el error dice en qué posición).

### Conexiones y recompensa

```soma
conectar(0, 2, 40)                # excitadora, 40 nS
conectar(2, 3, -60)               # inhibidora
aprender_con_recompensa(200)      # recuerda 200 ms qué conexiones participaron

si responder(0) == 2 { recompensar(1) } sino { recompensar(-1) }
```

| Función | Efecto |
|---|---|
| `conectar(pre, post, nS)`, `conectar(pre, post, nS, retardo_ms)` | crea una conexión química y devuelve su número; con `nS` negativo, inhibidora. Retardo por defecto, 1 ms |
| `conexion(pre, post)` | número de la conexión, o -1 si no están conectadas |
| `peso(c)`, `fijar_peso(c, w)` | peso entre 0 y 1; empieza en 0.5, que equivale a los `nS` indicados, y 1 los dobla |
| `aprender_con_recompensa(ms)` | los pesos dejan de cambiar solos y esperan a la recompensa |
| `recompensar(r)` | cambia cada peso según cuánto participó y devuelve el cambio total; con `r` negativo, castiga |

- **Cómo aprende**: cada coincidencia de spikes deja una traza en la conexión, con la regla
  STDP de siempre, que se borra con la constante de tiempo indicada. `recompensar` suma
  `r ×` traza al peso y borra las trazas. Las conexiones inhibidoras no cambian.
- **Duración de la traza**: debe cubrir el tiempo entre la respuesta y el premio. Con un
  premio un segundo tarde, la demo aprende con 1000 ms y no con 200.
- **Hay que explorar**: solo se puede premiar lo que se ha probado. Si la neurona nunca da
  otra respuesta, no puede cambiar; añade corriente con `azar()` para que varíe.
- **Sin recompensa**: si no llamas a `aprender_con_recompensa`, las conexiones químicas
  siguen cambiando solas con cada spike.
- **Guardar lo aprendido**: `guardar` conserva conexiones y pesos, pero no las trazas
  pendientes ni el modo de aprendizaje, que hay que volver a activar.

`examples/vm_recompensa_demo.soma` aprende qué respuesta dar a cada señal y después la
regla contraria. Media de 20 semillas, en aciertos de cada 20:

| Bloque de 20 ensayos | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Regla 1 | 17.4 | 20 | 20 | 20 | 20 |
| Regla contraria | 0.3 | 6.3 | 16.4 | 19.6 | 20 |
| Sin recompensa (control) | 9.1 | 8.9 | 9.2 | 9.8 | 9.3 |

### Crecimiento

La red puede cambiar de tamaño mientras funciona.

| Función | Efecto |
|---|---|
| `crear_neurona()`, `crear_neurona(modelo)` | neurona nueva en reposo y sin corriente; copia el tipo y los parámetros de la neurona `modelo`. Devuelve su número |
| `brotar(desde, hacia, n, nS)` | crea hasta `n` conexiones entre neuronas de las dos listas que se han activado juntas. Devuelve la lista de conexiones creadas |
| `podar(minimo)` | elimina las conexiones químicas con peso menor que `minimo`; devuelve cuántas |
| `desconectar(c)` | elimina una conexión |
| `neuronas()` | cuántas hay |
| `conexiones()` | lista de `[pre, post, peso]` de las conexiones químicas |

- **Cuándo brotan**: empieza por las parejas con más actividad en los últimos 100 ms,
  aproximadamente, y no une neuronas que llevan medio segundo calladas. Hay que llamarla
  justo después de estimular.
- **Cuándo crecer** lo decide el programa: por un fallo, por algo nuevo, por falta de
  recompensa.
- **Números de conexión**: el de una conexión eliminada deja de valer y puede pasar a otra
  nueva. Los de las neuronas no cambian; las neuronas no se eliminan.
- **Guardar**: `guardar` y `cargar` conservan la red crecida, y cada conexión conserva su
  número.
- **Límites de la VM**: 100 000 neuronas y un millón de conexiones; cada paso las recorre
  todas, así que el tiempo crece con ellas.

`examples/vm_crecimiento_demo.soma` aprende que la señal 0 pide la respuesta 2, la 1 también,
y las dos juntas, la 3. Con conexiones directas no es posible. Cuando la red sabe las partes
pero falla el conjunto, crea una neurona para esa combinación. Aciertos en el último bloque
de 30 ensayos, media de 40 semillas no usadas para ajustarla:

| | Aciertos | Neuronas |
|---|---|---|
| Crece | 26.0 (entre 15 y 30) | 5 |
| No crece (control) | 14.0 (entre 6 y 21) | 4 |

Esta demo fija a mano la fuerza de las conexiones hacia la neurona nueva, y con un 17 % más ya
no aprende. Las funciones de la sección siguiente la ajustan solas.

### Aprender sin olvidar

```soma
aprender_con_recompensa(200)
esperado = {}
# tras presentar las señales 0 y 1 y ver la respuesta:
nueva = aprender_caso(esperado, [0, 1], salidas, 1)      # 1 si acertó, -1 si no
```

| Función | Efecto |
|---|---|
| `aprender_caso(casos, entradas, salidas, r)`, `aprender_caso(casos, entradas, salidas, r, nS)` | aprende de un ensayo y, si hace falta, crea una neurona para ese caso. Devuelve su número, o -1 |
| `calibrar(neurona)` | ajusta las conexiones excitadoras que le llegan para que responda a todas juntas, pero no si falta alguna. Devuelve los nS, o 0 si no es posible |
| `plasticidad(c)`, `fijar_plasticidad(c, f)` | cuánto puede cambiar una conexión: 1, del todo (al crearla); 0, nada |

`aprender_caso` sustituye a `recompensar` y hace tres cosas:

1. **Premia la sorpresa**: recompensa `r` menos lo que esperaba de ese caso. Lo esperado se
   apunta en el diccionario `casos`, que empieza vacío. Usa valores de `r` entre -1 y 1.
2. **Crece** si ha fallado y el conjunto va claramente peor de lo que prometen sus partes por
   separado. Crea una neurona calibrada y la une a las salidas. Si no indicas
   `nS`, usa 4 veces la conexión directa más fuerte, para que pueda imponerse a ella.
3. **Protege**: cuando un caso tiene neurona propia, practicarlo no cambia las conexiones
   directas de sus señales. Así no estropea lo que ya sabía de ellas, que sí pueden
   reaprender por separado.

- **Calibrar** necesita que las entradas hayan disparado hace poco, para saber a qué ritmo lo
  hacen; supone que empiezan a la vez. Prueba en una copia, sin alterar la red, y deja esas
  conexiones fijas. Funciona con los cinco modelos.
- **Guardar**: `guardar` conserva la plasticidad y las neuronas de cada caso, y no las
  duplica al continuar. El diccionario `casos` no se guarda.

`examples/vm_aprendizaje_estable_demo.soma` aprende 8 señales sueltas y después 10 parejas que
piden otra respuesta. Tarda unos 20 segundos. Aciertos, media de 40 casos al azar no usados
para ajustarla:

| | Sueltas, antes de las parejas | Sueltas, al final | Parejas |
|---|---|---|---|
| Con `aprender_caso` | 99.6 % | 97.4 % (mínimo 88) | 93.4 % (mínimo 80) |
| Solo `recompensar` (control) | 99.6 % | 49.4 % (mínimo 18) | 65.5 % (mínimo 38) |

- **Límites**: conviene que las conexiones directas no pasen de unos 30 nS; con 40 o más, la
  respuesta de las partes se impone y las parejas bajan al 80 % o menos. Aprende cada caso por
  separado: no deduce la respuesta de una combinación que no ha visto. El diálogo de abajo
  sí lo hace, porque reparte la respuesta en palabras y aprende de forma contrastiva.

### Un diálogo que aprende

`examples/vm_dialogo_aprende_demo.soma` es un programa completo que aprende a contestar
conversando (la red está en el módulo `lib/aprende.soma`, ver «Módulos»). Escribes una frase; si la respuesta no es la buena, se la enseñas con
`no: respuesta`, y con `bien` la confirmas. `adios` guarda lo aprendido y, con una base de
datos, sigue otro día donde lo dejó:

```sh
python3 -m src.soma vmrun examples/vm_dialogo_aprende_demo.soma memoria.db
```

```
perro rojo
No se que decir. Enseñame con no: ...
no: red dog
gato azul
red dog
no: blue cat
perro azul
No se que decir. Enseñame con no: ...
no: blue dog
gato rojo
red cat                      <- nunca se lo han enseñado
coche rojo
red dog
no: red car
coche azul
blue car                     <- tampoco
automóvil rojo
red car                      <- «automóvil» es sinónimo de «coche»
```

(Las líneas «Gracias, lo recordare.» tras cada `no:` se han quitado para abreviar.)

Está escrito en Soma con lo que da esta guía, sin funciones especiales. Sus ideas sirven
para otros programas que aprendan:

- **Una neurona por palabra de la entrada y por palabra de la respuesta en cada
  posición.** La respuesta se lee posición a posición: gana la neurona con más spikes, y
  un empate o el marcador de fin la terminan. Como cada palabra se aprende por separado,
  puede combinar las que sabe en respuestas que nunca vio.
- **Regla contrastiva.** Practicar es: dejar que la red conteste sola y `recompensar(-1)`
  (debilita lo que dijo), y después empujar la respuesta buena 1 ms tras las palabras y
  `recompensar(1)`. Lo que ya decía bien se compensa y no cambia; lo que falla, sí. Repite
  hasta que la buena gana con holgura (6 spikes), no solo hasta acertar, y crece con
  `aprender_caso` si no lo consigue.
- **Repaso.** Tras enseñar algo, repasa las lecciones que comparten palabras con ello, o
  todas si apareció una palabra de respuesta nueva.
- **Sinónimos.** Una palabra nueva que `parecido` relaciona con una conocida (0.6 o más y
  menos de 1) usa la neurona de esa conocida, y así sabe lo mismo que ella.
- **Orden.** Normalmente cuenta qué palabras hay, no su orden. Si le enseñas las mismas
  palabras en otro orden con otra respuesta («perro muerde hombre» / «hombre muerde
  perro»), esas frases pasan a representarse por sus parejas de palabras seguidas, cada una
  con su neurona. Solo entonces: con parejas siempre, las frases tienen el doble de
  entradas y distingue peor (88 % frente a 100 % con 6 frases).

Aciertos medidos con semillas que no se usaron para ajustarlo (`benchmarks/`), tras 3
rondas en las que el usuario corrige solo cuando falla:

| Tarea | Semillas | Aciertos | Mínimo | Referencia |
|---|---|---|---|---|
| 6 frases | 12 | 94.7 % | 83 % | antes de esta ola, 96 % (4 semillas de ajuste) |
| 10 frases | 12 | 93.3 % | 80 % | antes, 80 % |
| 16 frases | 4 | 83 % | 75 % | antes no terminaba |
| Combinaciones nunca vistas, 4×4 animal-color | 12 | 100 % | 100 % | azar, 6 % |
| Combinaciones nunca vistas, 6×6 | 12 | 100 % | 100 % | azar, 3 % |
| Mismas palabras en otro orden, 3 parejas | 12 | 100 % | 100 % | sin orden, 50 % como mucho |
| Mismas palabras en otro orden, 5 parejas | 12 | 100 % | 100 % | sin orden, 50 % como mucho |

- **Límites**: generaliza por palabras y posiciones, no por significado: deduce «red cat» porque «gato»
  y «rojo» aparecen en otras respuestas, pero no sabe que un gato es un animal. Los
  sinónimos dependen del léxico.

#### Aprender despierta y consolidar al dormir

Aprender algo nuevo puede desordenar lo anterior, así que la red tiene que repasar. Si
repasa todo en cada corrección, cada lección tarda más que la anterior: con 16 frases, la
última tardaba 10 s y la conversación entera 116 s; con 32 ya no era usable. Como el
cerebro, `lib/aprende.soma` reparte el trabajo:

- **Despierta** (`ensenar`): practica la lección nueva y repasa lo que pudo estropear (lo
  que comparte palabras con ella o, si hay palabras de respuesta nuevas, todo), pero como
  mucho `ESFUERZO` prácticas (40). Con poco aprendido alcanza para todo; con mucho, la
  respuesta no se hace esperar.
- **Dormida** (`dormir()`): sin nadie esperando, repite todo lo aprendido mezclado, primero
  lo del día (repetir intercalado es lo que evita que lo nuevo borre lo viejo), hasta que
  ninguna lección necesite corrección (como mucho 6 vueltas), y poda las conexiones que
  el aprendizaje dejó inertes (peso < `PODA`, 0.02; si vuelve a hacer falta una, se
  recrea). Devuelve `[vueltas, conexiones podadas]`.

- **Lo que se usa va primero.** Cada vez que se le pregunta una frase enseñada, cuenta un
  uso. Al dormir repasa primero lo pendiente y luego de lo más usado a lo menos; después
  los usos se quedan en la mitad (cuenta lo usado últimamente). Con `MAS_POR_USO` > 0,
  una lección usada se practica además hasta saberla con más margen (`HOLGURA` + un
  spike por uso, como mucho `MAS_POR_USO` más). Viene a 0 porque, medido (24 frases, 6
  preguntadas a menudo, 24 más de interferencia y dos noches; 8 semillas), no se vio
  beneficio propio de lo usado (con tope 4: usadas 90 % frente a 92 % sin margen extra;
  con tope 10: 94 % y las no usadas 97 %, frente a 94 %) y el sueño se alargaba (16
  frases: 4 → 7 s). Para comprobarlo de verdad haría falta un experimento de muchas
  noches.

La demo y el asistente duermen al decirles «duerme» y siempre antes de guardar («adios»).
Lo aprendido se guarda en el snapshot de la red (`guardar`) y en un apunte de texto
(`apuntar()`: «nombres» + tabulador + un JSON con palabras, posiciones, lecciones y
usos); los apuntes del formato anterior se siguen leyendo.

**Test de chat básico** (`TestChatBasico` en `tests/test_frontend.py`): se le enseñan
cinco frases de charla («hola» → «hola, ¿qué tal?», «como te llamas» → «me llamo
soma»…), contesta bien despierta y tras dormir, deduce «hola soma» → «hola, ¿qué tal?»,
y en otra sesión con la misma base de datos lo recuerda todo. Límite visto: con palabras
de más que también salen en otras lecciones se equivoca («dime que haces» → «me llamo
soma»), porque cuenta palabras y posiciones, no qué palabra es la importante.

```
perro rojo  ->  no: red dog
gato azul   ->  no: blue cat
perro azul  ->  no: blue dog
duerme
Zzz: 6 repasos, 0 conexiones podadas.
gato rojo
red cat
```

Medido con `benchmarks/bench_escala.py` (`DORMIR=1`; frases de 2-3 palabras con un
vocabulario compartido, 2 rondas corrigiendo solo los fallos, examen antes y después de
dormir; semillas nuevas 20–23):

| Frases | Conversación | Examen despierta | Dormir | Examen tras dormir |
|---|---|---|---|---|
| 16 | 12 s | 95 % | 4 s | 97 % |
| 32 | 48 s | 95 % | 23 s | 95 % |
| 64 | 166 s (1,4 s la última lección) | 87 % | 95 s | 89 % |

Antes, con 16 frases la conversación tardaba 116 s y con 64 no era práctica. Sin repaso
despierta (solo dormir) es aún más rápida (64 frases: 28 s), pero despierta olvida (70 %)
hasta que duerme. La deducción no cambia (semillas 300–311): combinaciones nunca vistas
4×4, 100 %; orden, 100 %; planes nunca vistos 4×4, 98 % (mínimo 75), y 6×6, 100 %, con y
sin dormir antes del examen.

Lo que lo hace posible además, en la VM: en el modo de recompensa (`aprender_con_recompensa`)
solo se calculan las sinapsis que están conduciendo y las neuronas que no están en
reposo, y las trazas de elegibilidad se decaen al usarse; la red puede tener muchas
conexiones porque en cada momento disparan pocas neuronas. Se probó también conectar cada
palabra solo con las respuestas con las que apareció (conexiones dispersas): es mucho más
rápido, pero deja de deducir (combinaciones nunca vistas, 39 %; planes, 40 %), porque
deducir necesita la evidencia negativa de las conexiones que el aprendizaje debilita
(«rojo» no lleva a «dog»). Se descartó.

### Voz

`escuchar()` y `decir(x)` dan voz al cuerpo sin programas externos: el reconocimiento
(whisper.cpp) y la síntesis (espeak-ng) van dentro del runtime.

```soma
decir("Hola. ¿Qué quieres que recuerde?")
oido = escuchar()            # espera hasta 10 s a que hables; "" si nadie habla
si oido != "" {
    recordar oido
    decir("Lo recordaré.")
}
```

- `escuchar()` graba del micrófono (PulseAudio/PipeWire) desde que empiezas a hablar hasta
  0,8 s de silencio (como mucho 30 s) y devuelve el texto. `escuchar("frase.wav")`
  transcribe un WAV (PCM de 16 bits o float de 32, cualquier frecuencia y canales).
  Silencio, ruido o música dan `""`: whisper no llega a inventarse «[Música]».
- `decir(x)` habla por el altavoz y espera a terminar; un número se dice tal cual.
  `decir(x, "salida.wav")` lo escribe en un WAV (mono, 22 050 Hz) sin sonar.
- Tarda unos 3 s en entender una frase de 4 s (modelo small, 4 núcleos, carga del modelo
  incluida). La voz de espeak-ng es robótica pero inmediata.
- Variables de entorno: `SOMA_WHISPER_MODEL` (otro modelo; por defecto
  `modelos/ggml-small-q5_1.bin` junto al ejecutable, en el repo o en el directorio
  actual), `SOMA_VOZ_IDIOMA` (`es`), `SOMA_VOZ_HILOS`, `SOMA_VOZ_COMPLETO=1` (más preciso
  en frases muy cortas y unas 7 veces más lento), `SOMA_VOZ` (voz de espeak-ng, `es`) y
  `SOMA_VOZ_VELOCIDAD` (palabras por minuto).
- Si `escuchar()` devuelve siempre `""`, `SOMA_VOZ_DEBUG=1 soma_sim escuchar` cuenta por
  la salida de errores el nivel de cada trozo de 100 ms, el umbral, el pico y lo que
  entendió whisper antes de filtrarlo. Un nivel cercano a 1 en silencio es un micrófono
  saturado: bajar su ganancia (`pactl set-source-volume @DEFAULT_SOURCE@ 30%`); muchos
  micrófonos saturan al 100 %.
- Demo: `examples/vm_voz_demo.soma`, una conversación que recuerda lo que le cuentas y lo
  responde de viva voz.
- `soma_sim grabar "salida.wav"` graba igual que `escuchar()` (desde que hablas hasta
  0,8 s de silencio) pero guarda el audio en vez de transcribirlo. Con eso,
  `bash benchmarks/grabar_voz.sh` graba las frases de `benchmarks/frases_voz.txt` y
  `python3 benchmarks/bench_voz.py [modelo.bin…]` compara modelos de whisper sobre esa
  misma voz: exactitud, parecido y tiempo por modelo (`DETALLE=1` lista cada frase).
- Para clonar una voz: `python3 tools/voz_dataset.py GRABACION [SALIDA]` corta una
  grabación larga por sus pausas, la deja en mono a 22 050 Hz y la transcribe en formato
  LJSpeech (`wavs/0001.wav`, `metadata.csv` con `0001.wav|texto`), que es lo que entrena
  una voz Piper. Necesita ffmpeg y `make build/bench_voz`. Revisar el texto del
  `metadata.csv` antes de entrenar. `decir` sigue usando espeak-ng: Piper se entrena
  aparte y no está integrado.

### Configurar la voz y la persona

`configurar_voz(voz [, velocidad [, tono]])` cambia la voz de `decir`: una voz de
espeak-ng (`es+f1`…`es+f5` femeninas, `es+m1`…`es+m7` masculinas), las palabras por
minuto (80–450) y el tono (0–99). `""`, `0` y `-1` dejan lo que había. Manda sobre
`SOMA_VOZ` y `SOMA_VOZ_VELOCIDAD`, y una voz que espeak-ng no tiene es un error en esa
llamada. `espeak-ng --voices=es` lista las voces y `espeak-ng --voices=variant` las
variantes (`+f3`…).

**Persona** (`import persona`, `lib/persona.soma`, escrita en Soma): quién es la IA que
habla. No es parte del lenguaje: es un diccionario y una llamada a `configurar_voz`.

```soma
import persona
ser({"nombre": "Ada", "voz": "es+f3", "velocidad": 165, "tono": 55,
     "estilo": "cercano"})
decir("Hola, soy " + persona("nombre"))
```

`ser(datos)` fija (o cambia) la persona y su voz; `persona(clave)` devuelve ese campo o
`""`. Los campos aparte de la voz son libres. No se guarda en la memoria: es parte del
programa. Demo: `examples/vm_voz_demo.soma` (Ada se presenta y responde a «¿cómo te
llamas?»).

### Procesos y herramientas

Un programa puede ejecutar programas del sistema con la primitiva **`proceso`**, con las
protecciones en el runtime:

```soma
r = proceso("date +%H:%M", [], "libre", 10)       # {"ok": 1, "salida": "14:38", "codigo": 0}
r = proceso("rm --", ["notas.txt"], "confirmar", 5, "borra un archivo")   # pregunta antes
si r["codigo"] == -1 { imprimir("No me dejaron.") }
```

- **Sin shell.** `cmd` es el programa y sus argumentos fijos, separados por espacios (se
  busca en el `PATH`). La lista se añade como argumentos sueltos: un `;`, un `$(…)` o un
  `*` llegan tal cual al programa y no se ejecutan. Un argumento con espacios va en la
  lista.
- **Permiso.** `"confirmar"` pregunta en la terminal antes, mostrando la descripción y la
  orden completa; se acepta con `s` o `si`. La pregunta va a la terminal (`/dev/tty`), no
  a la entrada estándar, para que un texto del programa no pueda contestar por el
  usuario. Sin terminal (un servicio, una tubería desde otra sesión), se deniega.
  `"libre"` no pregunta: resérvalo para lo que solo mira.
- **Límites.** `tiempo` (segundos, > 0) corta la ejecución y limita su CPU; la entrada del
  programa es `/dev/null` y su salida se guarda hasta 64 KB (con `[salida recortada]` si
  pasa). La salida de errores va a la tuya.
- **Resultado.** `"ok"` (1 si terminó con código 0), `"salida"` (sin el salto de línea
  final) y `"codigo"`: el del programa, 127 si no existe, -1 si no se permitió y -2 si se
  acabó el tiempo.
- **Rastro.** Cada llamada queda en `audit_log` (acción `proceso`, objeto el comando, con
  si se permitió y el código), si el programa tiene base de datos.
- Un script lanzado con `ejecutar` (sandbox) no puede ejecutar procesos.

**Herramientas** (`import herramientas`, `lib/herramientas.soma`, escrita en Soma): una
lista blanca. El programa declara qué puede usar y solo eso usa.

```soma
import herramientas
herramienta("hora", "date +%H:%M", permiso = "libre")
herramienta("borrar", "rm --", tiempo = 5, descripcion = "borra un archivo")  # confirmar
imprimir("Son las " + usar("hora")["salida"])
r = usar("borrar", ["notas.txt"])
```

`herramienta(nombre, cmd, permiso = "confirmar", tiempo = 10, descripcion = "")` declara;
`usar(nombre [, args])` devuelve lo mismo que `proceso`, con código -3 si la herramienta no
está declarada. Demo: `examples/vm_herramientas_demo.soma` (hora, fecha, espacio libre y
una con confirmación).

### Módulos: `import`

`import nombre` lee `nombre.soma` y lo pone en ese punto del programa: así una red o unas
funciones se escriben una vez y se usan desde varios programas.

```soma
neuron LIF { i_ext: 0pA }
import aprende                  # lib/aprende.soma: la red que aprende a responder
aprender_con_recompensa(200)
sec = secuencia_de("hola")
ensenar(sec, ["buenos", "dias", FIN])
imprimir(unir(leer_respuesta(activar(entradas_de(sec), [])), " "))   # buenos dias
```

- **Dónde se busca**: junto al programa que lo importa y, si no está, en la carpeta `lib/`
  de Soma (en el paquete, `/usr/lib/soma/lib`).
- **Un solo espacio de nombres** (sin `como`): las funciones y las variables globales del módulo son las
  del programa, como si su código estuviera escrito en el lugar del `import`. Dos
  funciones con el mismo nombre son un error. Las sentencias sueltas del módulo (por
  ejemplo, crear sus diccionarios) se ejecutan en ese punto.
- **Una vez**: importar dos veces el mismo módulo no lo repite. Un ciclo (`a` importa `b`
  y `b` importa `a`) es un error que muestra la cadena.
- **Qué no puede tener un módulo**: `neuron`, `synapse`, `network` ni `launch`; eso es del
  programa principal. Un módulo que necesite neuronas las crea
  con `crear_neurona` (por eso `aprende` pide una neurona declarada antes del `import`).
- **Errores**: dicen el fichero, `Sintaxis error aprende.soma l12:c5: ...` o
  `error VM calc.soma l2:c29: division por cero`.
- **`import nombre como alias`**: el módulo tiene su propio espacio de nombres. Sus
  funciones y variables globales se usan como `alias.nombre`, así que no chocan con las
  del programa ni con las de otro módulo:

  ```soma
  import aprende como ap
  import persona como yo
  yo.ser({"nombre": "Ada"})
  sec = ap.secuencia_de("hola")
  ap.ensenar(sec, ["buenos", "dias", ap.FIN])
  ```

  Dentro del módulo, sus nombres se escriben sin prefijo. Importar el mismo módulo con dos
  alias da dos copias con su propio estado (`import contador como a` y `como b`). Desde
  fuera no se puede asignar a `alias.x`; el alias no puede ser el nombre de otra cosa del
  programa. Un módulo importado con `como` dentro de otro también usa su alias tal cual
  (`b.f`), sin anidar prefijos.

Módulos que trae Soma en `lib/`:

| Módulo | Qué da |
|---|---|
| `persona` | quién es la IA y cómo suena: `ser`, `persona` (ver «Configurar la voz y la persona») |
| `herramientas` | lista blanca de programas: `herramienta`, `usar` (ver «Procesos y herramientas») |
| `episodica` | quién dijo qué y cuándo: `con_quien`, `interlocutor`, `recuerdos`, `quien_dijo`, `cuando` (ver «Fuente y fecha») |
| `aprende` | la red que aprende a responder de las correcciones: `secuencia_de`, `entradas_de`, `activar`, `leer_respuesta`, `ensenar`, `dormir` (consolidar), `apuntar`/`leer_apunte`, `limpiar`, `FIN`, `responder` (la respuesta comprobada), y para planes `PASO`, `pasos` y `conoce` (ver «Un diálogo que aprende» y «El asistente») |

### El asistente

`examples/asistente.soma` junta todo lo anterior en un programa, **escrito entero en
Soma**: importa `aprende`, `persona`, `herramientas` y `episodica` de `lib/`, y usa voz
opcional. No trae respuestas:
las aprende de ti, y una palabra de la respuesta que empieza por `!` es una **acción** que
se cambia por su resultado al decirla.

```
soy Fabian
Hola, Fabian.
que hora es
No se que decir. Enseñame con no: y la respuesta.
no: son las !hora
Entendido.
como te llamas
son las 15:02                ← con una sola lección, contesta lo único que sabe
no: me llamo !nombre
Entendido.
como te llamas
me llamo Ada
dime la hora
son las 15:02                ← nunca se lo enseñaron así: lo deduce la red
```

Como la demo del diálogo, aprende cada corrección al momento y consolida al decirle
«duerme» o «adios» (ver «Aprender despierta y consolidar al dormir»).

Acciones: `!hora`, `!fecha`, `!espacio` (herramientas), `!nombre` (de la persona), `!tu`
(con quién habla) y `!hoy` (lo que esa persona le ha contado hoy). Para añadir una,
declárala con `herramienta(...)` y añade su caso en la función `accion`. Lo que entiende lo decide
la red, no reglas escritas: entender es aprender qué acción va con cada frase. Con
`VOZ = verdadero` escucha por el micrófono y habla.

**Planes.** Una respuesta con `;` es un plan de varios pasos. Al cumplirlo, cada paso
cuyas palabras ya conoce la red se hace como si se lo dijeras (y puede ser otro plan); el
que no entiende, o lleva una acción `!x`, se dice tal cual. Un paso que repite el propio
objetivo («compra te» → `ve a la tienda ; compra te`) se dice, y un plan nunca se expande
dentro de sí mismo (máximo 5 niveles).

```
empieza el dia
no: hola !tu ; que hora es
Entendido.
buenos dias
no: empieza el dia ; y sonrie
Entendido.
buenos dias
hola Fabian                  ← «empieza el dia» es otro plan
son las 15:02                ← «que hora es» lo hace: dice la hora
y sonrie                     ← no lo entiende: lo dice
```

En los planes la posición de cada palabra cuenta **dentro de su paso** (`lib/aprende`:
`ranura(paso, k)`), así que el objeto de «echa te» y el de «compra te» caen en el mismo
sitio aunque los pasos de antes sean de distinto largo. Eso le deja deducir planes que no
ha visto: tras `haz te`, `haz cafe`, `compra te` y `compra pan`, a «haz pan» contesta
`hierve agua ; echa pan ; sirve la taza`. Medido con `benchmarks/bench_planes.py` (4
verbos × 4 objetos, 8 planes enseñados en 3 rondas, se piden los 8 restantes enteros, 12
semillas nuevas 110–121): 100 % de los vistos y **76 %** de los nunca vistos (mínimo 50 %;
azar 6 %), frente a 9 % con la posición contada desde el principio de la respuesta. Lo que
falla es casi siempre el último paso cuando en ese sitio unos verbos ponen el objeto
(«seca X», «dame X») y otros una palabra fija («sirve la taza», «cierra»): esa
interacción verbo×objeto no la deduce. Las respuestas sin `;` no cambian.

**Buscar el plan y comprobar cada paso** (`responder` en `lib/aprende`). Lo de arriba
dice, en cada posición, la palabra que más dispara; para una meta nueva a veces un paso
sale mal («lava arroz» → `... ; seca leche`). Por eso, antes de responder, el programa
comprueba cada paso **con lo que la red aprendió**, sin reglas escritas a mano:

1. *Qué impulsa cada palabra.* Para cada neurona de respuesta se mira qué entrada tiene
   más peso hacia ella (`conexion` y `peso`). Tras unas lecciones, a «red» la impulsa
   «rojo», a «seca» la impulsa «lava» y a «leche», «leche». Si varias empatan (una sola
   lección no deja saber cuál fue), cuentan todas.
2. *Moldes.* Cada paso enseñado se guarda como molde: sus palabras y, para cada una, de
   qué sitio de su frase venía lo que la impulsaba. En `seca leche` (tras «lava leche»),
   «seca» viene del 1.º sitio y «leche» del 2.º, y además «leche» es una copia de la frase.
   Una palabra que no impulsa nada de su frase es fija.
3. *Un paso vale* si sigue algún molde: las palabras fijas iguales; en cada sitio con
   impulso, una palabra a la que impulse la palabra de ese mismo sitio de la frase de
   ahora y que la red haya aprendido en ese mismo papel («red cat» para «gato rojo»: a
   «cat» la impulsa «gato», como a «dog» «perro»); y donde el molde copiaba,
   la palabra de ahora copiada (aunque la red aún no tenga neurona para «arroz» después de
   «seca»).
4. Si todo lo más votado vale, se dice tal cual (`responder` devuelve `[respuesta,
   verdadero]`). Si algún paso no vale, **busca** el plan paso a paso: cada molde,
   rellenado con las palabras que valen y más votos tienen, es un paso posible, y gana el
   de más votos en media (contando los del final del paso: `;` o FIN). Una copia sin
   neurona cuenta con los votos de la palabra del molde: la red vota «aquí va el objeto».
   Si no encuentra nada, devuelve lo más votado y `falso`: el programa sabe que no está
   comprobado.

Así la red propone y lo aprendido comprueba; nada se inventa fuera de lo que la red vota.
Medido con `bench_planes.py` y semillas nuevas (300–311 a 4×4, 300–303 a 6×6), los planes
nunca vistos salen enteros el **99 %** (mínimo 88 %) a 4×4 y el **100 %** a 6×6, frente a
66 % y 68 % sin comprobar. Lo que ya hacía no cambia: combinaciones nunca vistas
(`bench_dialogo_combina.py`, 4×4, semillas 300–307) y orden (`bench_dialogo_orden.py`, 3
parejas) siguen al 100 %. El fallo que queda mezcla dos moldes del mismo largo cuyas
palabras tienen el mismo papel: «pesa te» → `lee te peso` (de `pon te encima` y `lee el
peso`). Probado por partes: sin el **papel** de cada palabra (solo la sustituye una
aprendida impulsada desde el mismo sitio y en un paso del mismo largo), un molde como
`hierve agua` daba por buena `seca leche` y la búsqueda casi no cambiaba nada (69 % a 6×6).

El asistente, además, **comprueba que cada paso salió bien antes del siguiente**: si una
acción falla (una herramienta que no responde, o una `!x` que no sabe hacer), lo dice y
para el plan, porque los pasos de después suelen depender de él:

```
despega
No se que decir. Enseñame con no: y la respuesta.
no: saluda ; !vuela ; aterriza
Entendido.
despega
saluda
(no se hacer vuela)
No he podido con «!vuela»: paro aqui.
```

### Funciones

```soma
fn fact(n) {
    si n <= 1 { retorna 1 }
    retorna n * fact(n - 1)
}

fn escala(x, factor: decimal = 10) { retorna x * factor }

imprimir(fact(6), escala(2), escala(2, 3))   # 720, 20 y 6
imprimir(escala(factor = 3, x = 2))          # 6: argumentos por nombre
```

- **Orden**: se pueden llamar antes de definirlas y llamarse entre sí. Solo se definen en el
  nivel superior, no dentro de otro bloque.
- **Parámetros**: se pasan por posición o **por nombre** (`escala(2, factor = 3)`). Los
  que tienen valor por defecto van al final, y ese valor es una constante. Con nombre, los
  argumentos van después de los posicionales, en cualquier orden, y se pueden saltar los
  que tienen valor por defecto (`f(1, c = 5)` deja `b` con el suyo). Un nombre que no es
  parámetro, uno repetido o un parámetro sin valor ni defecto es un error al compilar.
  Los valores se calculan en el orden de los parámetros, no en el escrito (importa solo si
  un argumento tiene efectos, como `leer_texto()`). Las funciones del lenguaje
  (`longitud`, `conectar`…) solo admiten argumentos por posición. Las anotaciones `entero`, `decimal`, `booleano`, `texto`,
  `lista` y `diccionario` se admiten como documentación; no se comprueban.
- **Variables**: asignar dentro de una función, con o sin `var`, crea una variable local de
  esa llamada. Las globales se pueden leer pero no modificar: devuelve el valor con
  `retorna` y asígnalo fuera.
- **Locales sin valor**: es un error usar una local que podría no tenerlo, por ejemplo si
  solo se asigna en una rama de un `si` o dentro de un bucle.
- **`retorna`**: su valor va en la misma línea. Sin valor, o si la función acaba sin
  `retorna`, el resultado es 0. No se admite dentro de `en_transaccion`, porque la dejaría
  abierta.
- **Límites de la VM**: 64 llamadas anidadas (la recursión sin fin falla con `profundidad de
  llamadas excedida`) y 32 huecos por función, contando parámetros, locales y 2 por cada
  nivel de `para`.

`examples/vm_funciones_demo.soma` busca por bisección recursiva la corriente que hace
disparar a la neurona a 60 Hz; imprime `300.879` y `60`.

Ejemplo completo:

```soma
neuron LIF { i_ext: 250pA }
launch { duration 100 dt 0.1 }
pensar 1000
spikes 0
recordar "gato negro" como semantica saliencia = 0.9
recuperar "gato"
abrir_sesion "demo"
en_transaccion {
    recordar "temporal" saliencia = 0.5
}
cerrar_sesion
guardar "demo"
```

---

## 10. Las dos vías: C y VM

| Capacidad | `soma run` (C) | `soma vmrun` (VM) |
|---|---|---|
| Modelos `LIF`/`Izhikevich`/`AdEx`/`HH`/`Multi` | ✅ | ✅ |
| Tipos de sinapsis (basic/chemical/nmda/gabaa/gabab/electrical) | ✅ | ✅ |
| Redes con topologías y plasticidad | ✅ | ✅ (≤64 neuronas) |
| `launch record` | ✅ | ✅ (sin cuerpo) |
| Sentencias del cuerpo (memoria, sesiones, scripts) | ❌ (error explícito) | ✅ |
| Variables, textos, listas, expresiones, `si`/`mientras`/`para`, `fn`, `leer_entrada()`, `leer_texto()` | ❌ (error explícito) | ✅ |
| TRACE/BREAK | ❌ | ✅ (ensamblador VM) |
| Persistencia SQLite | ❌ | ✅ |

La vía C es la más rápida para simular; la VM es la que implementa el *cuerpo* persistente
de la tesis. Un programa con cuerpo debe ir por `soma vmrun`.

---

## 11. CLI de referencia

### Frontend `soma`

```sh
PYTHONPATH=src python3 -m soma run   archivo.soma   # compila a C, ejecuta, escribe CSV
PYTHONPATH=src python3 -m soma check archivo.soma   # solo parsea y resume
PYTHONPATH=src python3 -m soma vmrun archivo.soma [db]  # compila a bytecode y ejecuta
PYTHONPATH=src python3 -m soma repl                 # reservado (aún no implementado)
PYTHONPATH=src python3 -m soma --help               # ayuda; --version da la versión
```

Instalado con el paquete, es simplemente `soma vmrun archivo.soma`, etc. Los errores van a
la salida de errores y terminan con código 1.

### Runtime `soma_sim`

```sh
./build/soma_sim alive
./build/soma_sim --version            # versión de Soma
./build/soma_sim lif   [opciones]     # LIF sola
./build/soma_sim izh   [opciones]     # Izhikevich sola
./build/soma_sim adex  [opciones]     # AdEx sola
./build/soma_sim hh    [opciones]     # Hodgkin-Huxley (i-ext en uA/cm2)
./build/soma_sim multi [opciones]     # bicompartimental
./build/soma_sim two   [opciones]     # par pre->post (basic/chemical/nmda/gabaa/gabab/electrical)
./build/soma_sim network [opciones]   # red recurrente LIF
./build/soma_sim vm PROGRAMA.txt [DB] # VM de pila + memoria SQLite
./build/soma_sim script-save DB NOMBRE PROGRAMA.txt [AUTOR]
./build/soma_sim script-info DB NOMBRE
./build/soma_sim script-run  DB NOMBRE [TIMEOUT_S]
./build/soma_sim escuchar [WAV]       # escribe lo que oye (micrófono o WAV)
./build/soma_sim grabar WAV           # graba del micrófono sin transcribir
./build/soma_sim decir TEXTO [WAV]    # lo dice (altavoz o WAV)
```

`--out -` escribe el CSV a stdout (el resumen va a stderr). `soma_sim --help` lista todas
las opciones; los subcomandos nuevos se documentan en la tabla de la sección 7.

Los scripts guardados se ejecutan en un proceso hijo sandboxeado: límites de CPU y
memoria, timeout con SIGKILL y la BD abierta en **solo lectura** (`db:read`). Un script no
puede escribir memoria ni tocar el entorno del operador. Lanzado con `ejecutar` tampoco lee
la entrada estándar, que es del programa que lo llama; con `script-run`, sí.

---

## 12. Ensamblador de la VM

La VM ejecuta texto, una instrucción por línea: `OP`, `OP numero` u `OP "texto"`;
`#` inicia comentario (salvo entre comillas). El compilador añade a cada instrucción del
cuerpo la marca `#@línea:columna`, que sitúa sus errores en el `.soma`. Es la superficie de bajo nivel del lenguaje (y donde vive la
depuración). Referencia completa de la pila
en [`src/runtime/vm.h`](../src/runtime/vm.h); grupos principales:

| Grupo | Opcodes |
|---|---|
| Pila y aritmética | `PUSH_CONST`, `PUSH_TEXT`, `PUSH_NULL`, `POP`, `ADD`, `SUB`, `MUL`, `DIV`, `MOD`, `NEG`, `POW`, `DUP`, `SWAP` |
| Comparación y lógica | `EQ`, `NE`, `LT`, `LE`, `GT`, `GE`, `AND`, `OR`, `NOT` |
| Control | `JUMP`, `JUMP_IF_FALSE`, `CALL`, `RETURN`, `LOOP`, `BREAK`, `HALT` |
| Neuronas y red | `NEW_NEURON`, `NEW_NEURON_PARAMS`, `NEW_NEURON_IZH`, `NEW_NEURON_ADEX`, `NEW_NEURON_HH`, `NEW_NEURON_MULTI2`, `EXCITE`, `ACT`, `TICK`, `SPIKES`, `VOLTAGE`, `RECORD_TICK`, `SET_DT`, `READ_LAYER`, `SET_PARAM` |
| Sinapsis y plasticidad | `NEW_SYNAPSE`, `NEW_SYNAPSE_TAUS`, `NEW_SYNAPSE_BASIC`, `NEW_SYNAPSE_BASIC_REV`, `NEW_SYNAPSE_TAUS_REV`, `NEW_SYNAPSE_GAP`, `NEW_SYNAPSE_NMDA_REV`, `SET_DOPAMINE`, `SET_PLASTICITY`, `SET_HOMEOSTASIS`, `SET_PRUNING` |
| Memoria | `MEM_STORE`, `MEM_RECALL`, `MEM_RECALL_TEXT`, `MEM_RECALL_SIMILAR`, `MEM_LIST`, `MEM_RECALL_HYBRID`, `MEM_FORGET`, `MEM_FORGET_ID`, `MEM_CONSOLIDATE`, `MEM_REPLAY`, `MEM_LINK` |
| Persistencia y sesiones | `SNAPSHOT_SAVE`, `SNAPSHOT_LOAD`, `SESSION_OPEN`, `SESSION_CLOSE`, `TX_BEGIN`, `TX_COMMIT`, `TX_ROLLBACK`, `RUN_SCRIPT` |
| Colecciones | `BUILD_VECTOR`, `BUILD_DICT`, `INDEX`, `SET_INDEX`, `COLLECTION_LEN`, `STORE_GLOBAL`, `LOAD_GLOBAL` |
| Locales y nativos | `LOAD`, `STORE`, `NATIVE_CALL` |
| E/S y depuración | `INPUT`, `INPUT_TEXT`, `INPUT_READY`, `PRINT`, `TRACE` |

Los textos, las listas y los diccionarios son valores de la pila, como los números. `PUSH_TEXT "..."` es el único opcode
con escapes; en los demás la barra es literal. Los `MEM_*` que llevan texto lo toman del
tope de la pila si no se les da entre comillas.

Ejemplo mínimo:

```txt
# hola.somavm: una neurona LIF, 1000 pasos, imprime spikes
PUSH_CONST 250
NEW_NEURON
POP
PUSH_CONST 1000
TICK
PUSH_CONST 0
SPIKES
PRINT
HALT
```

```sh
./build/soma_sim vm hola.somavm
# -> 4
```

Los ejemplos de la VM están en `examples/vm_*.txt` (`vm_demo`, `vm_synapse_demo`,
`vm_control_demo`, y `vm_collections_demo.txt`).

Ver el bytecode que genera el frontend:

```sh
PYTHONPATH=src python3 -c "from src.soma.vm_codegen import soma_vm_text; from pathlib import Path; print(soma_vm_text(Path('examples/example1_neuron.soma').read_text()))"
```

---

## 13. Ejemplos completos

### Neurona LIF (ejemplo 1)

```soma
neuron LIF {
    tau_m: 20ms
    v_rest: -70mV
    v_thresh: -55mV
    v_reset: -75mV
    r_m: 100MOhm
    i_ext: 250pA
}
launch { duration 100 dt 0.1 }
```

- `soma run` → `LIF: 4 spikes` (CSV en `run.csv`)
- `soma vmrun` → `4`

### Par químico (ejemplo 4)

```soma
neuron LIF { tau_m: 20ms, v_rest: -70mV, v_thresh: -55mV, v_reset: -75mV, r_m: 100MOhm, i_ext: 250pA }
neuron LIF { tau_m: 20ms, v_rest: -70mV, v_thresh: -55mV, v_reset: -75mV, r_m: 100MOhm, i_ext: 0pA }
synapse chemical {
    delay: 5ms
    conductance: 50nS
    reversal: 0mV
    tau_rise: 0.5ms
    tau_decay: 10ms
}
launch { duration 100 dt 0.1 }
```

- `soma run` → `two: pre 4 spikes, post 38 spikes (...)`.
- `soma vmrun` → imprime primero el post (38) y luego el pre (4).

### Red (ejemplo 5)

Tres neuronas LIF excitadas y una sinapsis plantilla. `soma run` resume
`network: 3 neuronas, 6 sinapsis, 36 spikes`; `soma vmrun` imprime el conteo por
neurona: `9 / 9 / 18` (ambas vías reproducen la misma red por semilla).

### Cuerpo persistente

`examples/vm_body_demo.soma` (sección 9) imprime `4` (spikes) y `0.9` (score recuperado).

---

## 14. Errores comunes

| Mensaje | Causa y solución |
|---|---|
| `unidad invalida para tau_m: se esperaba ms, recibido mV` | unidad incorrecta; usa la de la tabla de la sección 4 |
| `las sentencias del cuerpo ... aun no estan en la via C` | el programa tiene cuerpo; ejecútalo con `soma vmrun` |
| `launch record no soportado con cuerpo en la VM` | quita el cuerpo o el `record` |
| `sentencia o declaracion desconocida: ...` | palabra mal escrita o carácter suelto en esa posición |
| `texto sin cerrar: falta la comilla final` | los textos van en una sola línea; usa `\n` para un salto |
| `escape no valido en el texto: ...` | para una barra literal escribe `\\` |
| `no se puede sumar un texto y un numero ...` | convierte con `texto(n)` o `numero(t)` |
| `se esperaba un numero y se recibio un texto` (o al revés) | la operación no admite ese tipo |
| `no queda entrada que leer (EOF)` | comprueba `hay_entrada()` antes de `leer_texto()` |
| `indice fuera de rango` | la lista o el texto es más corto; los índices empiezan en 0 |
| `clave no encontrada en el diccionario ...` | compruébala con `contiene` o usa `obtener` |
| `solo se pueden sumar dos listas ...` | para añadir un elemento usa `agregar` |
| `calibrar: estimula antes sus entradas ...` | llama a `calibrar` o `aprender_caso` justo después de presentar las señales |
| `esas neuronas ya estan conectadas ...` | solo hay una conexión de cada neurona a otra; búscala con `conexion` |
| `llama antes a aprender_con_recompensa` | `recompensar` necesita que las trazas estén activas |
| `variable no definida: x` | asígnala antes de usarla |
| `la variable local x puede no tener valor aqui` | dentro de `fn`, dale un valor inicial antes del `si` o del bucle |
| `funcion desconocida: f` / `f espera N argumento(s)` | revisa el nombre o los argumentos |
| `profundidad de llamadas excedida` | la recursión pasó de 64 niveles; revisa el caso base |
| `nombre de variable no valido (reservado): ...` | elige otro nombre (sección 9) |
| `tipo de engrama no valido: ...` | usa uno de los seis tipos de la sección 9 |
| `network VM: como maximo 1 sinapsis plantilla` | declara una sola sinapsis para la red |
| `Error: no existe .../build/soma_sim; ejecuta 'make' primero` | compila antes de `vmrun` |
| `conflicto de version optimista` | dos sesiones escribieron sobre el mismo cuerpo; reabre y reintenta |

---

## 15. Limitaciones actuales

Declaradas y verificadas en el repo:

- El **REPL** no está implementado (`soma repl` lo dice y termina con error).
- El frontend `.soma` no emite aún todos los opcodes de la VM (`TRACE`,
  `READ_LAYER`...): esos se usan por el ensamblador de la VM.
- Cuerpo: la memoria guarda textos (listas y diccionarios, con `a_json`/`de_json`). Las
  funciones no reasignan globales, y las del lenguaje solo admiten argumentos por
  posición.
- El asistente entiende lo que se le ha enseñado y lo que comparte palabras o sinónimos con
  eso; con pocas lecciones contesta lo único que sabe a cualquier frase. Planifica pasos
  que se le enseñan, deduce combinaciones verbo-objeto y comprueba cada paso con lo
  aprendido (y que salió bien antes del siguiente); pero solo arma planes con pasos que
  tienen la forma de alguno enseñado: no inventa un paso de una forma que nunca vio.
- `solver` admite `euler`, `midpoint` y `rk4` en la vía C; la VM exige `euler`.
- Memoria: la búsqueda vectorial indexada existe (sqlite-vec, `extensions/vec0.so`, si
  carga), pero falta un modelo semántico propio: el vectorizador por defecto es
  determinista por hashing (o el comando externo configurado con `SOMA_EMBED_CMD`, del
  operador). La consolidación por replay de episodios completa (§5.5) también está
  pendiente.
- Un script de `ejecutar` que escribe más de 64 KB termina bien, pero solo se muestran los
  primeros 64 KB, con `[salida recortada]` al final.
- El registro declarativo de la tesis (tabla `synapses`) admite una sinapsis por pareja:
  si una pareja tiene una básica y una química, solo se registra la primera. El snapshot
  (`guardar`/`cargar`) sí las conserva todas.
- Las filas que guardaron versiones anteriores a diciembre de 2026 tienen como fecha el
  tiempo simulado en ms, no la fecha real; las nuevas, la fecha real (ver «Memoria por
  cuerpo y fechas»).
- Sin backend GPU/Loihi/SpiNNaker ni salida HDF5; el formato documentado es CSV.
- Voz: solo el idioma que se configure (español por defecto) y una persona hablando;
  `escuchar` y `decir` bloquean el programa mientras graban, piensan o hablan. Las frases
  de una o dos palabras se entienden peor (el recorte del contexto que lo hace rápido).
  Sin modelo de whisper, `escuchar` falla con un error que lo dice; `decir` no lo necesita.
- El motor es tick-driven por defecto; el kernel de eventos (`event_driven: 1`, vía C) solo
  cubre redes LIF químicas con plasticidad pairwise.
- El sandbox por capacidades cubre `db:read`, no el diseño completo de §4.9.

---

## 16. Cómo mantener esta guía

Esta guía se actualiza con cada ola que cambie el lenguaje, la VM o el CLI:

1. Al añadir un **parámetro** de neurona/sinapsis/red, añádelo a su tabla (secciones 5–8).
2. Al añadir una **sentencia de cuerpo**, añádela a la tabla de la sección 9 con su opcode.
3. Al añadir un **opcode**, actualiza el grupo correspondiente de la sección 12.
4. Al añadir un **subcomando** o opción de CLI, actualiza la sección 11.
5. Mueve las limitaciones que se resuelvan de la sección 15 y añade las nuevas.
6. Verifica los ejemplos ejecutándolos antes de publicar (`soma check`, `soma run`,
   `soma vmrun`) y mantén la numeración de tests al día con `make test`.

La fuente de verdad del estado es `make test` + la §5.9 de la tesis; si esta guía y el
código discrepan, manda el código y hay que corregir la guía.
