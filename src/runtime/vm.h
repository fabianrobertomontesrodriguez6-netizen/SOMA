#ifndef SOMA_VM_H
#define SOMA_VM_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * VM de pila (arquitectura de la TESIS, §4.7/§5.2): ejecuta instrucciones
 * con operandos numericos y de texto, simula su propia red (cinco modelos
 * de neurona, sinapsis de todos los tipos, plasticidad, recompensa y
 * crecimiento) y persiste memoria, snapshots, sesiones y scripts en SQLite.
 * El frontend compila los .soma a su ensamblador (src/soma/vm_codegen.py);
 * explicacion completa en la documentacion (SOMA_VM_explicada.md).
 *
 * Valores: cada hueco de la pila, local o global guarda un numero, un
 * texto o una referencia a una lista o un diccionario (copiar el valor no
 * copia la coleccion). Aceptan todos POP, DUP, SWAP, LOAD/STORE,
 * LOAD/STORE_GLOBAL, PRINT, ADD (une dos textos o dos listas), EQ/NE (por
 * contenido; valores de distinto tipo nunca son iguales), LT..GE (solo dos
 * numeros o dos textos, estos byte a byte) y JUMP_IF_FALSE/NOT/AND/OR (lo
 * vacio es falso). El resto solo acepta numeros y falla con lo demas.
 *
 * Semántica de la pila (los ops consumen desde el tope):
 *   PUSH_TEXT "txt"  -> push(texto); admite \n \t \r \" \\
 *   PUSH_NULL        -> push(nulo): ningun valor; falso, solo igual a si
 *                       mismo; operar con el es error
 *   INPUT_TEXT       -> push(linea de stdin como texto; EOF: error)
 *   INPUT_READY      -> push(1 si queda entrada, 0 si EOF; espera a que
 *                       haya algo que leer)
 *   MEM_RECALL_TEXT ["txt"]    -> push(contenido del engrama mas reciente
 *                       que contiene txt, o "" si no hay)
 *   MEM_RECALL_SIMILAR ["txt"] -> push(contenido del engrama mas
 *                       relacionado con txt, por lemas y sinonimos
 *                       (lexicon.h), o "" si ninguno lo esta)
 *   MEM_RECALL, MEM_RECALL_TEXT y MEM_LIST no distinguen mayusculas,
 *   tampoco en las letras latinas con tilde
 *   MEM_STORE, MEM_RECALL*, MEM_LIST y MEM_RECALL_HYBRID sin "txt" toman
 *   el texto del tope de la pila (MEM_STORE, antes que el score)
 *   Toda la memoria es del cuerpo actual (el de la sesion abierta, o
 *   "default"): guardar, buscar, MEM_FORGET y MEM_CONSOLIDATE no ven los
 *   recuerdos de otros cuerpos. Las fechas de la BD son reales (UTC, ISO
 *   8601).
 *   PUSH_CONST x     -> push(x)
 *   POP              -> pop
 *   ADD/SUB/MUL/DIV  -> pop b, pop a, push(a op b)   (DIV por 0: error)
 *   NEW_NEURON       -> pop i_ext, crea LIF, push(indice)
 *   EXCITE           -> pop cantidad, pop indice, neuronas[idx].i_ext += cantidad
 *   TICK             -> pop n pasos de dt (0.1 ms salvo SET_DT), integra la red
 *   SPIKES           -> pop indice, push(conteo de spikes de esa neurona)
 *   NEW_SYNAPSE      -> pop retardo, pop conductancia, pop post, pop pre;
 *                       crea sinapsis chemical (tau 0.5/5) pre->post con
 *                       retardo, STDP pairwise y entrega programada
 *   NEW_SYNAPSE_TAUS -> como NEW_SYNAPSE pero pop decay, pop rise antes
 *                       del retardo (taus AMPA explicitos)
 *   NEW_SYNAPSE_BASIC_REV  -> como BASIC pero pop reversal tras el retardo
 *   NEW_SYNAPSE_TAUS_REV   -> como TAUS pero pop reversal tras el decay
 *   DUP / SWAP       -> duplica / intercambia el tope de la pila
 *   JUMP k           -> pc = k (indice de instruccion)
 *   JUMP_IF_FALSE k  -> pop; si es 0, pc = k
 *   MEM_STORE "txt" [tipo] -> pop score, INSERT en engrams con
 *                        brain_id (sesion actual o 'default'), tipo
 *                        (0 episodica .. 5 emocional; defecto 0) y
 *                        procedencia de sesion si la hay
 *   MEM_RECALL "txt" -> push(score del engrama mas reciente cuyo texto
 *                       contiene txt, o -1 si no hay ninguno)
 *   MEM_FORGET       -> pop umbral, DELETE engrams score<umbral,
 *                       push(conteo borrado) y audita en consolidations
 *   MEM_FORGET_ID    -> pop id, DELETE de ese engrama, push(1|0), audita
 *   MEM_CONSOLIDATE  -> fusiona textos duplicados (conserva el mas
 *                       reciente), push(duplicados eliminados), audita
 *   MEM_LIST "txt" k -> imprime hasta k scores (mas recientes primero)
 *                       y push(conteo impreso)   [num = k]
 *   MEM_RECALL_HYBRID "txt" k -> como MEM_LIST pero ordena por score
 *                       hibrido (0.7*(coseno+1)/2 de embeddings + 0.3*hit
 *                       textual) y loguea cada recuperacion [num = k]
 *   MEM_REPLAY       -> refuerza (+0.05 por recuperacion, tope 1.0) los
 *                       engramas presentes en el log de recalls;
 *                       push(conteo reforzado) y audita
 *   SNAPSHOT_SAVE "b" -> persiste neuronas+sinapsis de la VM bajo el
 *                        nombre de cuerpo b (sustituye snapshot previo)
 *   SNAPSHOT_LOAD "b" -> reemplaza neuronas/sinapsis por el snapshot b
 *                        (error si no existe; pendientes no se persisten)
 *   SESSION_OPEN "b" -> abre sesion sobre el cuerpo b (conflicto si la
 *                       tiene abierta un proceso vivo; las de procesos
 *                       muertos de esta maquina se abortan; la version
 *                       sube en TX_COMMIT). vm_destroy aborta la que
 *                       quede abierta.
 *   SESSION_CLOSE    -> cierra (rollback si hay tx abierta) y marca fin
 *   TX_BEGIN/COMMIT/ROLLBACK -> transaccion SQLite de la sesion VM
 *   NEW_NEURON_PARAMS -> pop r_m, pop v_reset, pop v_thresh, pop v_rest,
 *                        pop tau_m, pop i_ext; crea LIF con esos parametros
 *   NEW_NEURON_IZH    -> pop i_ext, pop d, pop c, pop b, pop a, pop v0;
 *                        crea Izhikevich (push indice como NEW_NEURON)
 *   NEW_SYNAPSE_BASIC -> como NEW_SYNAPSE pero sinapsis basic (pulso de
 *                        un paso al vencer el retardo, sin STDP)
 *   RUN_SCRIPT "nom"  -> ejecuta el script guardado en sandbox (proceso
 *                        hijo, BD readonly), vuelca su salida capturada
 *                        a stdout y push(rc) (0 ok, 1 timeout, -1 error)
 *   MEM_LINK          -> pop peso, pop id2, pop id1; inserta enlace
 *                        asociativo engram_links y push(1)
 *   SET_DT            -> pop dt_ms (>0); paso de integracion de la VM
 *                        (defecto 0.1; debe fijarse antes de crear
 *                        sinapsis para que sus decaimientos usen ese dt)
 *   NEW_NEURON_ADEX   -> pop b,a,tau_w,delta_t,r_m,v_reset,v_thresh,
 *                        v_rest,tau_m,i_ext; crea AdEx (push indice)
 *   NEW_SYNAPSE_GAP   -> pop conductancia, pop post, pop pre; sinapsis
 *                        electrica (instantanea y bidireccional)
 *   NEW_SYNAPSE_NMDA_REV -> pop reversal, pop decay, pop rise, pop retardo,
 *                        pop conductancia, pop post, pop pre; quimica con
 *                        bloqueo de Mg2+ (NMDA)
 *   SET_DOPAMINE      -> pop factor; escala el STDP pairwise
 *   NEW_NEURON_HH     -> pop i_ext (uA/cm2); crea Hodgkin-Huxley
 *   NEW_NEURON_MULTI2 -> pop g_c,r_d,v_rest_d,tau_d,r_m,v_reset,
 *                        v_thresh,v_rest,tau_m,i_dend,i_soma; crea el
 *                        bicompartimental (la corriente sinaptica entra
 *                        por la dendrita; EXCITE suma al soma)
 *   SET_PLASTICITY    -> pop modo (0 pairwise, 1 triplet, 2 BCM,
 *                        3 por recompensa: ver NATIVE_CALL 30 y 31)
 *   SET_HOMEOSTASIS   -> pop tau_ms, eta, target_hz; homeostasis de
 *                        umbral LIF (target=0 la apaga)
 *   SET_PRUNING       -> pop umbral_w, periodo_pasos; poda periodica
 *                        de sinapsis chemical debiles (0 apaga)
 *   MOD/NEG/POW       -> aritmetica ampliada (MOD por 0: error)
 *   EQ/NE/LT/LE/GT/GE -> pop b, pop a; push(1.0 si a cmp b, 0.0 si no)
 *   AND/OR/NOT        -> logica (valores != 0 son verdaderos)
 *   BUILD_VECTOR n    -> pop n valores; push(lista nueva)
 *   BUILD_DICT p      -> pop p pares clave,valor; push(diccionario); las
 *                        claves son numeros o textos
 *   INDEX             -> pop indice/clave, pop coleccion o texto;
 *                        push(elemento o caracter). Un indice negativo
 *                        cuenta desde el final; sin clave o fuera de
 *                        rango: error
 *   SET_INDEX         -> pop valor, pop indice/clave, pop coleccion;
 *                        push(1.0) (en una lista admite indice ==
 *                        longitud: anade al final)
 *   COLLECTION_LEN    -> pop coleccion; push(longitud)
 *   STORE_GLOBAL "n"  -> pop valor; guarda en global n
 *   LOAD_GLOBAL "n"   -> push(global n; error si no existe)
 *   VOLTAGE           -> pop indice; push(voltaje actual de la neurona)
 *   RECORD_TICK       -> pop indice, pop pasos; imprime la cabecera
 *                        time_ms,v_mv y una fila por paso con el
 *                        voltaje de la neurona (monitor record)
 *   CALL k            -> salta a k empujando la vuelta en la pila de
 *                        llamadas (max 64); RETURN la restaura
 *                        (RETURN sin CALL: error)
 *   LOAD s / STORE s  -> slot local s (0..31) del frame actual
 *                        (cada frame tiene los suyos; nacen a 0)
 *   LOOP k            -> contador en el tope: lo decrementa; si queda
 *                        > 0 salta a k (el contador sigue en la pila);
 *                        si llega a 0 lo consume y sigue. El cuerpo
 *                        se ejecuta al menos una vez.
 *   READ_LAYER        -> pop indice; push(nº de neuronas del mismo
 *                        modelo que esa neurona: tamano de su capa)
 *   SET_PARAM         -> pop valor, pop param, pop indice; fija el
 *                        parametro (0 i_ext, 1 v_thresh, 2 tau_m,
 *                        3 i_dend); push(1.0). Sin soporte en el
 *                        modelo: error.
 *   INPUT             -> lee una linea de stdin y push su numero
 *                        (EOF o linea que no empieza por un numero:
 *                        error; como strtod, "12abc" lee 12)
 *   ACT               -> pop valor, pop indice; fija base_ext[idx]
 *                        = valor (a diferencia de EXCITE, que suma);
 *                        push(1.0)
 *   NATIVE_CALL i a   -> pop a argumentos y push el resultado de la
 *                        funcion nativa i (0 sin, 1 cos, 2 sqrt,
 *                        3 exp, 4 log, 5 abs, 6 min, 7 max; sobre
 *                        textos: 8 texto(x), 9 numero(t), 10 es_numero(t),
 *                        11 longitud(t), 12 contiene(donde, que),
 *                        13 minusculas(t); sobre colecciones:
 *                        14 agregar(l, x), 15 quitar(c, i), 16 claves(d),
 *                        17 ordenar(l), 18 unir(l, sep),
 *                        19 dividir(t [, sep]), 20 trozo(x, ini [, fin]),
 *                        21 copiar(c), 22 obtener(d, clave, si_falta),
 *                        23 lista que recorre `para x en c`; sobre la red:
 *                        24 azar(), 25 semilla(n),
 *                        26 conectar(pre, post, nS [, retardo_ms]),
 *                        27 conexion(pre, post), 28 peso(c),
 *                        29 fijar_peso(c, w),
 *                        30 aprender_con_recompensa(tau_ms),
 *                        31 recompensar(r), 32 neuronas(),
 *                        33 conexiones(): lista de [pre, post, peso],
 *                        34 crear_neurona([modelo]), 35 desconectar(c),
 *                        36 podar(minimo),
 *                        37 brotar(desde, hacia, n, nS): ver vm_sprout,
 *                        38 plasticidad(c), 39 fijar_plasticidad(c, f),
 *                        40 calibrar(neurona): ver vm_calibrate,
 *                        41 aprender_caso(casos, entradas, salidas, r
 *                        [, nS]): ver vm_learn_case;
 *                        42 parecido(a, b): relacion de dos palabras
 *                        segun el lexico, 0..1: ver vm_native_similar;
 *                        43 escuchar([wav]): texto oido (microfono o
 *                        WAV), 44 decir(x [, wav]): habla (altavoz o
 *                        WAV), push(1): ver vm_native_voice y voz.h;
 *                        45 configurar_voz(voz [, velocidad [, tono]]):
 *                        ver vm_native_configure_voice;
 *                        46 fuente([nombre]), 47 recuerdos_de(fuente,
 *                        desde, hasta), 48 fuente_de(texto), 49
 *                        fecha_de(texto), 50 fecha_local([dias]): ver
 *                        vm_native_memory_source;
 *                        51 proceso(cmd, args, permiso, tiempo
 *                        [, descripcion]): ver vm_native_tool;
 *                        52 a_json(valor), 53 de_json(texto): ver
 *                        vm_native_json)
 *   TRACE 0|1         -> activa/desactiva el volcado de traza por
 *                        stderr (pc, opcode, profundidad de pila)
 *   BREAK             -> detiene la ejecucion con exito (como HALT)
 *   PRINT            -> pop y printf("%g\n")
 *   HALT             -> fin del programa (rc=0)
 *
 * Formato fuente del prototipo: texto, una instrucción por línea
 * (`OP`, `OP numero`, `OP "texto"`), comentarios con `#`. Un comentario
 * `#@linea:columna` tras la instruccion anota su posicion en el .soma
 * para los errores de ejecucion (lo emite el compilador). Compilar
 * `.soma` a este bytecode es trabajo futuro; hoy los programas VM se
 * escriben en assembler de texto (ver examples/vm_demo.txt).
 */

typedef enum {
    VM_HALT = 0,
    VM_PUSH_CONST,
    VM_POP,
    VM_ADD,
    VM_SUB,
    VM_MUL,
    VM_DIV,
    VM_NEW_NEURON,
    VM_EXCITE,
    VM_TICK,
    VM_SPIKES,
    VM_MEM_STORE,
    VM_MEM_RECALL,
    VM_PRINT,
    VM_DUP,
    VM_SWAP,
    VM_NEW_SYNAPSE,
    VM_JUMP,
    VM_JUMP_IF_FALSE,
    VM_NEW_SYNAPSE_TAUS,
    VM_MEM_FORGET,
    VM_MEM_CONSOLIDATE,
    VM_MEM_FORGET_ID,
    VM_MEM_LIST,
    VM_SNAPSHOT_SAVE,
    VM_SNAPSHOT_LOAD,
    VM_SESSION_OPEN,
    VM_SESSION_CLOSE,
    VM_TX_BEGIN,
    VM_TX_COMMIT,
    VM_TX_ROLLBACK,
    VM_NEW_NEURON_PARAMS,
    VM_NEW_NEURON_IZH,
    VM_NEW_SYNAPSE_BASIC,
    VM_RUN_SCRIPT,
    VM_MEM_LINK,
    VM_MEM_RECALL_HYBRID,
    VM_MEM_REPLAY,
    VM_NEW_SYNAPSE_BASIC_REV,
    VM_NEW_SYNAPSE_TAUS_REV,
    VM_NEW_SYNAPSE_GAP,
    VM_NEW_SYNAPSE_NMDA_REV,
    VM_SET_DOPAMINE,
    VM_SET_DT,
    VM_NEW_NEURON_ADEX,
    VM_NEW_NEURON_HH,
    VM_NEW_NEURON_MULTI2,
    VM_SET_PLASTICITY,
    VM_SET_HOMEOSTASIS,
    VM_SET_PRUNING,
    VM_MOD,
    VM_NEG,
    VM_POW,
    VM_EQ,
    VM_NE,
    VM_LT,
    VM_LE,
    VM_GT,
    VM_GE,
    VM_AND,
    VM_OR,
    VM_NOT,
    VM_BUILD_VECTOR,
    VM_BUILD_DICT,
    VM_INDEX,
    VM_SET_INDEX,
    VM_COLLECTION_LEN,
    VM_STORE_GLOBAL,
    VM_LOAD_GLOBAL,
    VM_VOLTAGE,
    VM_RECORD_TICK,
    VM_CALL,
    VM_RETURN,
    VM_LOOP,
    VM_LOAD,
    VM_STORE,
    VM_READ_LAYER,
    VM_SET_PARAM,
    VM_INPUT,
    VM_ACT,
    VM_NATIVE_CALL,
    VM_TRACE,
    VM_BREAK,
    VM_PUSH_TEXT,
    VM_INPUT_TEXT,
    VM_INPUT_READY,
    VM_MEM_RECALL_TEXT,
    VM_MEM_RECALL_SIMILAR,
    VM_PUSH_NULL
} VmOpcode;

typedef struct {
    int op;          /* VmOpcode */
    double num;      /* operando numerico (PUSH_CONST) */
    const char *text; /* operando de texto (MEM_*), o NULL */
    int line;        /* posicion en el .soma de origen; 0 = desconocida */
    int column;
    const char *file; /* modulo importado de origen, o NULL (el principal) */
} VmInstr;

typedef struct Vm Vm;

Vm *vm_create(const char *db_path); /* ":memory:" si db_path es NULL */
/* Como vm_create pero abriendo la BD en solo lectura (capacidad db:read
 * de los scripts recuperados en sandbox, §4.9). */
Vm *vm_create_readonly(const char *db_path);
void vm_destroy(Vm *vm);

/* Guarda (upsert por nombre) un script de la VM en la tabla scripts.
 * 0 ok, -1 error. */
int vm_script_save(Vm *vm, const char *name, const char *body);
/* Como vm_script_save pero con procedencia explicita: author (NULL =
 * $SOMA_AUTHOR o "unknown") y parent_hash (NULL = hash de la version
 * anterior del mismo script, o NULL si es la primera). */
int vm_script_save_ex(Vm *vm, const char *name, const char *body,
                      const char *author, const char *parent_hash);
/* Procedencia de la version vigente del script: 0 ok (los buffers se
 * rellenan con "" si un campo es NULL), -1 si no existe. */
int vm_script_info(Vm *vm, const char *name, int *out_version,
                   char *hash, size_t hash_cap,
                   char *parent_hash, size_t parent_cap,
                   char *author, size_t author_cap);
/* Version actual del script (0 ok via out; -1 si no existe). */
int vm_script_version(Vm *vm, const char *name, int *out_version);

/* Ejecuta el script guardado con `name` en un proceso hijo sandboxeado:
 * fork+exec del propio binario con RLIMIT_CPU/AS, timeout con SIGKILL y
 * la BD abierta en solo lectura. Captura su stdout en out_buf.
 * Devuelve 0 ok, 1 timeout, -1 error (script inexistente o hijo fallo). */
int vm_run_script_sandboxed(const char *db_path, const char *name,
                            double timeout_sec,
                            char *out_buf, size_t out_cap);

/* Conteos del registro declarativo del Apéndice B asociado a un cuerpo
 * (bodies/layers/neurons/synapses/plasticity_rules pobladas por
 * SNAPSHOT_SAVE) mas los totales de metrics/audit_log. Las sinapsis con
 * JOIN a neurons(pre/post) deben igualar a synapses (invariante I1). */
typedef struct {
    long bodies;
    long layers;
    long neurons;
    long synapses;
    long joined_synapses;
    long plasticity_rules;
    long metrics;
    long audit_log;
} VmRegistryInfo;

/* 0 ok, -1 si el cuerpo no tiene registro o falla la consulta. */
int vm_registry_info(Vm *vm, const char *brain, VmRegistryInfo *out);

/* Ejecuta hasta HALT o fin del programa. 0 ok, -1 error (vm_error). */
int vm_run(Vm *vm, const VmInstr *code, size_t len);
/* Último valor de la pila sin consumirlo. 0 ok, -1 si está vacía o el
 * tope no es un número. */
int vm_stack_top(const Vm *vm, double *out);
/* Como vm_stack_top si el tope es un texto; NULL si no lo es. Valido hasta
 * la siguiente llamada a la VM. */
const char *vm_stack_top_text(const Vm *vm);
const char *vm_error(const Vm *vm);
/* Posicion en el .soma de la instruccion que fallo en la ultima vm_run:
 * 1 si se conoce (marca #@linea:columna del ensamblador), 0 si no. */
int vm_error_position(const Vm *vm, int *line, int *column);
/* Modulo (fichero importado) donde fallo, o NULL si fue el principal. */
const char *vm_error_file(const Vm *vm);

/* Ensambla texto a instrucciones. 0 ok (hay que vm_free_program), -1 error. */
int vm_load_text(const char *text, VmInstr **out_code, size_t *out_len);
void vm_free_program(VmInstr *code, size_t len);

#ifdef __cplusplus
}
#endif

#endif /* SOMA_VM_H */
