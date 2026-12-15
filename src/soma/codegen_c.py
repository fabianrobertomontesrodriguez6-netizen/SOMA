from __future__ import annotations

from src.soma.ast_nodes import (
    Program,
    NeuronType,
    SynapseType,
)


# ---------------------------------------------------------------------------
# Ayudas de generación de C
# ---------------------------------------------------------------------------

def _c_identifier(name: str) -> str:
    """Devuelve un identificador C válido (saneamiento mínimo)."""
    out = []
    for ch in name:
        out.append(ch if (ch.isalnum() or ch == "_") else "_")
    return "".join(out) or "x"


def _c_double(value: float) -> str:
    """Formato constante de punto flotante para C."""
    value = float(value)
    if value == int(value):
        return f"{int(value)}.0"
    return repr(value)


def _c_string(text: str) -> str:
    """Literal de cadena C con escapes mínimos."""
    escaped = text.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


# ---------------------------------------------------------------------------
# CodegenC: genera código C a partir de un AST Program
#
# Formas soportadas (el resto levanta ValueError):
#   * 1 neurona LIF o Izhikevich, sin sinapsis
#       -> sim_run_lif / sim_run_izh con los parámetros de la neurona.
#   * 2 neuronas LIF + 1 sinapsis (basic o chemical)
#       -> sim_run_pair con PairConfig armado desde el programa.
#          Los parámetros LIF de cada neurona del .soma se pasan tal cual
#          (pre_params/post_params), igual que en la CLI `two`.
#   * network { ... } con neuronas LIF y <=1 sinapsis plantilla
#       -> sim_run_network (conectividad por defecto del runtime;
#          i_ext uniforme = el de la primera neurona declarada).
#   * otras formas -> ValueError.
# ---------------------------------------------------------------------------

class CodegenC:
    """Genera C a partir de un programa Soma."""

    def __init__(self, program: Program):
        self.program = program

    # --- Cabecera e includes ------------------------------------------------

    @property
    def includes(self) -> str:
        return "\n".join([
            "#include <stdio.h>",
            "#include <stdlib.h>",
            "#include <math.h>",
            '#include "neuron.h"',
            '#include "sim.h"',
            "",
        ])

    # --- Constantes de lanzamiento ------------------------------------------

    @property
    def declarations(self) -> str:
        launch = self.program.launch
        return "\n".join([
            f"static const double SIM_DURATION = {_c_double(launch.duration_ms)};",
            f"static const double SIM_DT     = {_c_double(launch.dt_ms)};",
            "",
        ])

    # --- main ---------------------------------------------------------------

    def _open_output(self, lines: list) -> None:
        out_name = _c_string(self.program.launch.output)
        lines.append(f"    FILE *out = fopen({out_name}, \"w\");")
        lines.append("    if (out == NULL) {")
        lines.append(f"        fprintf(stderr, \"error: no se pudo abrir %s para escritura\\n\", {out_name});")
        lines.append("        return 1;")
        lines.append("    }")

    def _main_single_lif(self, neuron) -> list:
        p = neuron.params
        lines = [
            "int main(void)",
            "{",
            "    LIF n;",
            "    lif_init(&n, "
            f"{_c_double(p.get('tau_m', 20.0))}, "
            f"{_c_double(p.get('v_rest', -70.0))}, "
            f"{_c_double(p.get('v_thresh', -55.0))}, "
            f"{_c_double(p.get('v_reset', -75.0))}, "
            f"{_c_double(p.get('r_m', 100.0))});",
            f"    n.i_ext = {_c_double(p.get('i_ext', 0.0))};",
        ]
        self._open_output(lines)
        lines += [
            "    int spikes = sim_run_lif(out, &n, SIM_DURATION, SIM_DT);",
            "    fclose(out);",
            "    if (spikes < 0) {",
            "        return 1;",
            "    }",
            "    printf(\"LIF: %d spikes\\n\", spikes);",
            "    return 0;",
            "}",
            "",
        ]
        return lines

    def _main_single_izh(self, neuron) -> list:
        p = neuron.params
        a = float(p.get("a", 0.02))
        b = float(p.get("b", 0.2))
        v0 = float(p.get("v0", -70.0))
        lines = [
            "int main(void)",
            "{",
            "    Izhikevich n;",
            "    izh_init(&n, "
            f"{_c_double(a)}, "
            f"{_c_double(b)}, "
            f"{_c_double(p.get('c', -65.0))}, "
            f"{_c_double(p.get('d', 8.0))});",
            f"    n.v = {_c_double(v0)};",
            f"    n.u = {_c_double(b * v0)};",
            f"    n.i_ext = {_c_double(p.get('i_ext', 0.0))};",
        ]
        self._open_output(lines)
        lines += [
            "    int spikes = sim_run_izh(out, &n, SIM_DURATION, SIM_DT);",
            "    fclose(out);",
            "    if (spikes < 0) {",
            "        return 1;",
            "    }",
            "    printf(\"Izhikevich: %d spikes\\n\", spikes);",
            "    return 0;",
            "}",
            "",
        ]
        return lines

    def _main_pair(self, pre, post, synapse) -> list:
        sp = synapse.params
        if synapse.kind == SynapseType.CHEMICAL:
            kind_const = "SOMA_SYNAPSE_CHEMICAL"
        elif synapse.kind == SynapseType.BASIC:
            kind_const = "SOMA_SYNAPSE_BASIC"
        else:  # pragma: no cover - enum cerrado
            raise ValueError(f"tipo de sinapsis no soportado: {synapse.kind!r}")

        lines = [
            "int main(void)",
            "{",
            "    PairConfig cfg;",
            "    pair_config_default(&cfg);",
            "    cfg.duration_ms = SIM_DURATION;",
            "    cfg.dt_ms = SIM_DT;",
            f"    cfg.pre_i_ext = {_c_double(pre.params.get('i_ext', 0.0))};",
            f"    cfg.post_i_ext = {_c_double(post.params.get('i_ext', 0.0))};",
        ]
        for role, neuron in (("pre", pre), ("post", post)):
            pp = neuron.params
            lines += [
                f"    cfg.{role}_params.tau_m = {_c_double(pp.get('tau_m', 20.0))};",
                f"    cfg.{role}_params.v_rest = {_c_double(pp.get('v_rest', -70.0))};",
                f"    cfg.{role}_params.v_thresh = {_c_double(pp.get('v_thresh', -55.0))};",
                f"    cfg.{role}_params.v_reset = {_c_double(pp.get('v_reset', -75.0))};",
                f"    cfg.{role}_params.r_m = {_c_double(pp.get('r_m', 100.0))};",
            ]
        lines += [
            f"    cfg.delay_ms = {_c_double(sp.get('delay', 5.0))};",
            f"    cfg.conductance_ns = {_c_double(sp.get('conductance', 50.0))};",
            f"    cfg.reversal_mv = {_c_double(sp.get('reversal', 0.0))};",
        ]
        if kind_const == "SOMA_SYNAPSE_CHEMICAL":
            lines += [
                f"    cfg.tau_rise_ms = {_c_double(sp.get('tau_rise', 0.5))};",
                f"    cfg.tau_decay_ms = {_c_double(sp.get('tau_decay', 5.0))};",
            ]
        lines.append(f"    cfg.synapse_kind = {kind_const};")
        self._open_output(lines)
        lines += [
            "    PairResult res;",
            "    int rc = sim_run_pair(out, &cfg, &res);",
            "    fclose(out);",
            "    if (rc != 0) {",
            "        return 1;",
            "    }",
            "    printf(\"two: pre %d spikes, post %d spikes \"",
            "           \"(primer spike pre=%.3f ms, post=%.3f ms; retardo=%.3f ms)\\n\",",
            "           res.pre_spikes, res.post_spikes,",
            "           res.pre_first_spike, res.post_first_spike,",
            "           cfg.delay_ms);",
            "    return 0;",
            "}",
            "",
        ]
        return lines

    def _main_network(self, neurons, synapse) -> list:
        sp = synapse.params if synapse is not None else {}
        if synapse is not None and synapse.kind == SynapseType.CHEMICAL:
            kind_const = "SOMA_SYNAPSE_CHEMICAL"
        else:
            kind_const = "SOMA_SYNAPSE_BASIC"

        lines = [
            "int main(void)",
            "{",
            "    NetworkConfig cfg;",
            "    network_config_default(&cfg);",
            f"    cfg.n_neurons = {len(neurons)};",
            "    cfg.duration_ms = SIM_DURATION;",
            "    cfg.dt_ms = SIM_DT;",
            # La red del runtime usa parametros LIF base y una unica
            # corriente externa: los de la primera neurona declarada.
            f"    cfg.i_ext_pa = {_c_double(neurons[0].params.get('i_ext', 0.0))};",
            f"    cfg.lif_params.tau_m = {_c_double(neurons[0].params.get('tau_m', 20.0))};",
            f"    cfg.lif_params.v_rest = {_c_double(neurons[0].params.get('v_rest', -70.0))};",
            f"    cfg.lif_params.v_thresh = {_c_double(neurons[0].params.get('v_thresh', -55.0))};",
            f"    cfg.lif_params.v_reset = {_c_double(neurons[0].params.get('v_reset', -75.0))};",
            f"    cfg.lif_params.r_m = {_c_double(neurons[0].params.get('r_m', 100.0))};",
            f"    cfg.delay_ms = {_c_double(sp.get('delay', 5.0))};",
            f"    cfg.conductance_ns = {_c_double(sp.get('conductance', 50.0))};",
            f"    cfg.reversal_mv = {_c_double(sp.get('reversal', 0.0))};",
        ]
        if kind_const == "SOMA_SYNAPSE_CHEMICAL":
            lines += [
                f"    cfg.tau_rise_ms = {_c_double(sp.get('tau_rise', 0.5))};",
                f"    cfg.tau_decay_ms = {_c_double(sp.get('tau_decay', 5.0))};",
            ]
        lines.append(f"    cfg.synapse_kind = {kind_const};")
        lines += [
            f"    cfg.inhibitory_fraction = {_c_double(sp.get('inhibitory_fraction', 0.2))};",
            f"    cfg.inhibitory_reversal_mv = {_c_double(sp.get('inhibitory_reversal', -80.0))};",
            f"    cfg.inhibitory_conductance_ns = {_c_double(sp.get('inhibitory_conductance', 50.0))};",
            f"    cfg.inhibitory_delay_ms = {_c_double(sp.get('inhibitory_delay', 2.0))};",
            f"    cfg.inhibitory_tau_rise_ms = {_c_double(sp.get('inhibitory_tau_rise', 0.3))};",
            f"    cfg.inhibitory_tau_decay_ms = {_c_double(sp.get('inhibitory_tau_decay', 3.0))};",
        ]
        # Redes de ejemplo pequenas: totalmente conectadas salvo orden.
        default_prob = 1.0 if len(neurons) <= 10 else 0.01
        lines.append(
            f"    cfg.connect_prob = {_c_double(sp.get('connect_prob', default_prob))};"
        )
        self._open_output(lines)
        lines += [
            "    NetworkResult res;",
            "    int rc = sim_run_network(out, &cfg, &res);",
            "    fclose(out);",
            "    if (rc != 0) {",
            "        return 1;",
            "    }",
            "    printf(\"network: %d neuronas, %ld sinapsis, %ld spikes\\n\",",
            "           res.n_neurons, res.n_synapses, res.total_spikes);",
            "    return 0;",
            "}",
            "",
        ]
        return lines

    def generate_main(self) -> str:
        program = self.program

        if program.body:
            raise ValueError(
                "las sentencias del cuerpo (pensar/recordar/...) aun no "
                "estan en la via C: ejecuta con `soma vmrun` (via VM)"
            )

        neurons = program.neurons
        synapses = program.synapses

        if program.networks:
            if (
                len(synapses) <= 1
                and len(neurons) >= 1
                and all(n.type == NeuronType.LIF for n in neurons)
            ):
                syn = synapses[0] if synapses else None
                return "\n".join(self._main_network(neurons, syn))
            raise ValueError(
                "network no soportada: se esperan neuronas LIF y como "
                "maximo 1 sinapsis de plantilla"
            )

        if len(neurons) == 1 and not synapses:
            neuron = neurons[0]
            if neuron.type == NeuronType.LIF:
                body = self._main_single_lif(neuron)
            elif neuron.type == NeuronType.IZHIKEVICH:
                body = self._main_single_izh(neuron)
            else:  # pragma: no cover - enum cerrado
                raise ValueError(f"tipo de neurona no soportado: {neuron.type!r}")
        elif (
            len(neurons) == 2
            and len(synapses) == 1
            and all(n.type == NeuronType.LIF for n in neurons)
        ):
            body = self._main_pair(neurons[0], neurons[1], synapses[0])
        else:
            raise ValueError(
                "programa no soportado aun: se espera 1 neurona sin sinapsis "
                "o 2 neuronas LIF con 1 sinapsis "
                f"(recibido: {len(neurons)} neuronas, {len(synapses)} sinapsis)"
            )

        return "\n".join(body)

    # --- Código completo ----------------------------------------------------

    def generate(self) -> str:
        """Retorna el código C completo como string."""
        parts = [
            self.includes,
            self.declarations,
            self.generate_main(),
        ]
        return "\n".join(parts)


# ---------------------------------------------------------------------------
# Función de ayuda: generar código a partir de un string .soma
# ---------------------------------------------------------------------------

def soma_code(soma_text: str, output_file: str = "/tmp/soma_generated.c") -> str:
    """Dado el texto Soma, genera el archivo C y lo retorna."""
    from src.soma.parser import parse_soma

    program = parse_soma(soma_text)
    cg = CodegenC(program)
    c_code = cg.generate()

    with open(output_file, "w") as f:
        f.write(c_code)

    return c_code
