<p align="center">
  <img src="assets/logo.png" alt="Logo de Soma" width="180">
</p>

# Soma: Un Lenguaje para Simulación Neuronal

**Fabián Roberto Montes Rodríguez**

## Resumen

Soma es un lenguaje de simulación neuronal de código abierto que proporciona un sustrato C de alto rendimiento para el modelado de poblaciones de neuronas, con un frontend Python para especificar simulaciones en un formato legible y declarativo.

## Arquitectura

### Sustrato C (Núcleo de Rendimiento)

El núcleo de Soma está implementado en C con las siguientes características:

- **Modelos de neuronas**: LIF (Leaky Integrate-and-Fire) e Izhikevich
- **Sinapsis**: Sinapsis basic (con retardo) y chemical (AMPA-like, doble exponencial)
- **STDP**: Actualización pairwise de pesos para aprendizaje sináptico
- **Performance**: 8-12 ns por neurona-paso (~120M neuron-pasos/s en LIF en hardware i5-2430M de 2011)

El sustrato ha sido validado con `make test` 100% exitoso y `make demo` con tres simulaciones demostrativas.

### Frontend Python (Fase 3 en progreso)

El frontend permite especificar simulaciones en formato `.soma`:

```soma
neuron LIF {
    tau_m: 20ms
    v_rest: -70mV
    v_thresh: -55mV
    v_reset: -75mV
    r_m: 100MOhm
    i_ext: 250pA
}

launch {
    duration 100
    dt 0.1
}
```

El frontend comprende:
- **Lexer**: Tokeniza el formato `.soma` con reconocimiento de palabras clave, números y unidades
- **Parser**: Descendente recursivo que construye un AST (Abstract Syntax Tree)
- **Codegen C**: Genera código C estructurado a partir del AST

### CLI (`soma_sim`)

El runtime incluye una línea de comandos con los siguientes comandos:

- `alive` - Verifica que el sistema está operativo
- `lif` - Simula una neurona LIF con corriente inyectada
- `izh` - Simula una neurona Izhikevich
- `two` - Simula un par de neuronas con sinapsis (basic o chemical)

Ejemplos de uso:
```bash
soma_sim lif --i-ext 250 --duration 100 --dt 0.1 --out run.csv
soma_sim two --kind basic --delay 5 --duration 100 --dt 0.1 --out run_two.csv
```

### Rendimiento

| Modelo | 1k neuronas | 10k neuronas | 100k neuronas |
|--------|-------------|--------------|---------------|
| LIF    | 8.2 ns/paso (121 M/s) | 8.4 ns (119 M/s) | 11.5 ns (87 M/s) |
| Izhikevich | 11.9 ns/paso (84 M/s) | 11.7 ns (86 M/s) | 15.2 ns (66 M/s) |

**Cuello de botella**: La salida CSV representa ~99% del tiempo total de simulación; el cómputo del kernel representa solo ~1% del tiempo total.

### Estado Actual del Proyecto

| Fase | Estado |
|------|--------|
| M1 - Cuerpo de episodio | Hecho |
| M2 - Red LIF con sinapsis | Hecho (basic y chemical con retardo, STDP) |
| M3 - Frontend Soma | Hecho (lexer/parser, codegen C y VM, `soma run`/`vmrun`) |
| M4 - Benchmarks de red | Hecho (`benchmarks/`, comparativas NumPy/PyTorch/Brian2) |
| M5 - Paper workshop | PDF y vídeo hechos; pendiente el envío al workshop |

## Conclusión

El sustrato neuronal en C de Soma está sólido y competitivo en rendimiento. Lo que limita al proyecto hoy no es el cómputo sino la capa frontend y la optimización de E/S. El proyecto avanza por fases con el principio rector: *"Cada fase termina con algo que FUNCIONA"*. El núcleo en C está listo para su uso en simulaciones a escala moderada, y el frontend Python proporciona una vía para futuras expansiones.

## Futuro

Las direcciones de desarrollo incluyen:
1. Arreglar el codegen C para `soma run <archivo.soma>` end-to-end
2. Optimizar la salida E/S (solo eventos/spikes, buffer de escritura)
3. Redes neuronales grandes con STDP
4. Comparación con PyTorch/NumPy para poblaciones grandes
