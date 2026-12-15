#ifndef SOMA_VM_H
#define SOMA_VM_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * VM de pila mínima (prototipo de la arquitectura de la TESIS, §4.7/§5.2):
 * ejecuta instrucciones con operandos numéricos y de texto, mantiene un
 * conjunto de neuronas LIF propias (sin sinapsis en esta fase) y persiste
 * engramas (texto + score) en SQLite via MEM_STORE / MEM_RECALL.
 *
 * Semántica de la pila (los ops consumen desde el tope):
 *   PUSH_CONST x     -> push(x)
 *   POP              -> pop
 *   ADD/SUB/MUL/DIV  -> pop b, pop a, push(a op b)   (DIV por 0: error)
 *   NEW_NEURON       -> pop i_ext, crea LIF, push(indice)
 *   EXCITE           -> pop cantidad, pop indice, neuronas[idx].i_ext += cantidad
 *   TICK             -> pop n pasos (dt=0.1 ms), integra todas las neuronas
 *   SPIKES           -> pop indice, push(conteo de spikes de esa neurona)
 *   MEM_STORE "txt"  -> pop score, INSERT INTO engrams(text, score)
 *   MEM_RECALL "txt" -> push(score del engrama mas reciente cuyo texto
 *                       contiene txt, o -1 si no hay ninguno)
 *   PRINT            -> pop y printf("%g\n")
 *   HALT             -> fin del programa (rc=0)
 *
 * Formato fuente del prototipo: texto, una instrucción por línea
 * (`OP`, `OP numero`, `OP "texto"`), comentarios con `#`. Compilar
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
    VM_PRINT
} VmOpcode;

typedef struct {
    int op;          /* VmOpcode */
    double num;      /* operando numerico (PUSH_CONST) */
    const char *text; /* operando de texto (MEM_*), o NULL */
} VmInstr;

typedef struct Vm Vm;

Vm *vm_create(const char *db_path); /* ":memory:" si db_path es NULL */
void vm_destroy(Vm *vm);

/* Ejecuta hasta HALT o fin del programa. 0 ok, -1 error (vm_error). */
int vm_run(Vm *vm, const VmInstr *code, size_t len);
/* Último valor de la pila sin consumirlo. 0 ok, -1 si está vacía. */
int vm_stack_top(const Vm *vm, double *out);
const char *vm_error(const Vm *vm);

/* Ensambla texto a instrucciones. 0 ok (hay que vm_free_program), -1 error. */
int vm_load_text(const char *text, VmInstr **out_code, size_t *out_len);
void vm_free_program(VmInstr *code, size_t len);

#ifdef __cplusplus
}
#endif

#endif /* SOMA_VM_H */
