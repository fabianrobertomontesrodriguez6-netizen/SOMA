from __future__ import annotations

from src.soma.ast_nodes import (
    Program,
    NeuronType,
    SynapseType,
)


# ---------------------------------------------------------------------------
# Ayudas de generación de C
# ---------------------------------------------------------------------------

_SYNAPSE_KIND_CONST = {
    SynapseType.BASIC: "SOMA_SYNAPSE_BASIC",
    SynapseType.CHEMICAL: "SOMA_SYNAPSE_CHEMICAL",
    SynapseType.NMDA: "SOMA_SYNAPSE_NMDA",
    SynapseType.GABAA: "SOMA_SYNAPSE_GABAA",
    SynapseType.GABAB: "SOMA_SYNAPSE_GABAB",
    SynapseType.ELECTRICAL: "SOMA_SYNAPSE_ELECTRICAL",
}

_PLASTICITY_CONST = {
    "pairwise": "SOMA_PLASTICITY_PAIRWISE",
    "triplet": "SOMA_PLASTICITY_TRIPLET",
    "bcm": "SOMA_PLASTICITY_BCM",
}

_TOPOLOGY_CONST = {
    "random": "SOMA_TOPOLOGY_RANDOM",
    "spatial": "SOMA_TOPOLOGY_SPATIAL",
    "smallworld": "SOMA_TOPOLOGY_SMALLWORLD",
    "scalefree": "SOMA_TOPOLOGY_SCALE_FREE",
    "layered": "SOMA_TOPOLOGY_LAYERED",
}


def _kind_const(kind):
    try:
        return _SYNAPSE_KIND_CONST[kind]
    except KeyError:
        raise ValueError(f"tipo de sinapsis no soportado: {kind!r}") from None


def _plasticity_const(sp):
    name = sp.get("plasticity", "pairwise")
    try:
        return _PLASTICITY_CONST[name]
    except (KeyError, TypeError):
        raise ValueError(f"plasticity no soportada: {name!r}") from None


def _kind_tau_defaults(kind):
    if kind in (SynapseType.NMDA, SynapseType.GABAB):
        return 50.0, 100.0
    return 0.5, 5.0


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

    def _spikes_flag(self) -> str:
        # record manda: con monitor se escribe la traza completa de
        # voltaje aunque mode sea spikes.
        if self.program.launch.record is not None:
            return "0"
        return "1" if self.program.launch.mode == "spikes" else "0"

    def _ext_or(self, params) -> float:
        inject = self.program.launch.inject_pa
        if inject is not None:
            return float(inject)
        return float(params.get("i_ext", 0.0))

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
            f"    n.i_ext = {_c_double(self._ext_or(p))};",
        ]
        self._open_output(lines)
        lines += [
            f"    int spikes = sim_run_lif_ex2(out, &n, SIM_DURATION, SIM_DT, {self._spikes_flag()}, { {'euler': 'SOMA_SOLVER_EULER', 'midpoint': 'SOMA_SOLVER_MIDPOINT', 'rk4': 'SOMA_SOLVER_RK4'}[self.program.launch.solver] });",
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
            f"    n.i_ext = {_c_double(self._ext_or(p))};",
        ]
        self._open_output(lines)
        lines += [
            f"    int spikes = sim_run_izh_ex(out, &n, SIM_DURATION, SIM_DT, {self._spikes_flag()});",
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

    def _main_single_adex(self, neuron) -> list:
        p = neuron.params
        lines = [
            "int main(void)",
            "{",
            "    AdEx n;",
            "    adex_init(&n, "
            f"{_c_double(p.get('tau_m', 20.0))}, "
            f"{_c_double(p.get('v_rest', -70.0))}, "
            f"{_c_double(p.get('v_thresh', -50.0))}, "
            f"{_c_double(p.get('v_reset', -60.0))}, "
            f"{_c_double(p.get('r_m', 100.0))}, "
            f"{_c_double(p.get('delta_t', 2.0))}, "
            f"{_c_double(p.get('tau_w', 30.0))}, "
            f"{_c_double(p.get('a', 2.0))}, "
            f"{_c_double(p.get('b', 60.0))});",
            f"    n.i_ext = {_c_double(self._ext_or(p))};",
        ]
        self._open_output(lines)
        lines += [
            f"    int spikes = sim_run_adex_ex(out, &n, SIM_DURATION, SIM_DT, {self._spikes_flag()});",
            "    fclose(out);",
            "    if (spikes < 0) {",
            "        return 1;",
            "    }",
            "    printf(\"AdEx: %d spikes\\n\", spikes);",
            "    return 0;",
            "}",
            "",
        ]
        return lines

    def _main_single_hh(self, neuron) -> list:
        p = neuron.params
        lines = [
            "int main(void)",
            "{",
            "    HodgkinHuxley n;",
            "    hh_init(&n);",
            f"    n.i_ext = {_c_double(self._ext_or(p))};",
        ]
        self._open_output(lines)
        lines += [
            f"    int spikes = sim_run_hh_ex(out, &n, SIM_DURATION, SIM_DT, {self._spikes_flag()});",
            "    fclose(out);",
            "    if (spikes < 0) {",
            "        return 1;",
            "    }",
            "    printf(\"HodgkinHuxley: %d spikes\\n\", spikes);",
            "    return 0;",
            "}",
            "",
        ]
        return lines

    def _main_single_multi(self, neuron) -> list:
        p = neuron.params
        lines = [
            "int main(void)",
            "{",
            "    Multi2 n;",
            "    multi2_init(&n, "
            f"{_c_double(p.get('tau_m', 20.0))}, "
            f"{_c_double(p.get('v_rest', -70.0))}, "
            f"{_c_double(p.get('v_thresh', -55.0))}, "
            f"{_c_double(p.get('v_reset', -75.0))}, "
            f"{_c_double(p.get('r_m', 100.0))}, "
            f"{_c_double(p.get('tau_d', 20.0))}, "
            f"{_c_double(p.get('v_rest_d', p.get('v_rest', -70.0)))}, "
            f"{_c_double(p.get('r_d', 100.0))}, "
            f"{_c_double(p.get('g_c', 10.0))});",
            f"    n.i_soma = {_c_double(self._ext_or(p))};",
            f"    n.i_dend = {_c_double(p.get('i_dend', 0.0))};",
        ]
        self._open_output(lines)
        lines += [
            f"    int spikes = sim_run_multi2_ex(out, &n, SIM_DURATION, SIM_DT, {self._spikes_flag()});",
            "    fclose(out);",
            "    if (spikes < 0) {",
            "        return 1;",
            "    }",
            "    printf(\"Multi2: %d spikes\\n\", spikes);",
            "    return 0;",
            "}",
            "",
        ]
        return lines

    def _main_pair(self, pre, post, synapse) -> list:
        sp = synapse.params
        kind_const = _kind_const(synapse.kind)
        synapse_kind_for_taus = synapse.kind
        rise_d, decay_d = _kind_tau_defaults(synapse.kind)
        rev_d = {SynapseType.GABAA: -80.0, SynapseType.GABAB: -90.0}.get(
            synapse.kind, 0.0)

        lines = [
            "int main(void)",
            "{",
            "    PairConfig cfg;",
            "    pair_config_default(&cfg);",
            "    cfg.duration_ms = SIM_DURATION;",
            "    cfg.dt_ms = SIM_DT;",
            f"    cfg.pre_i_ext = {_c_double(self._ext_or(pre.params))};",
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
            f"    cfg.reversal_mv = {_c_double(sp.get('reversal', rev_d))};",
        ]
        if synapse_kind_for_taus in (SynapseType.CHEMICAL, SynapseType.NMDA,
                                     SynapseType.GABAA, SynapseType.GABAB):
            lines += [
                f"    cfg.tau_rise_ms = {_c_double(sp.get('tau_rise', rise_d))};",
                f"    cfg.tau_decay_ms = {_c_double(sp.get('tau_decay', decay_d))};",
            ]
        lines.append(f"    cfg.synapse_kind = {kind_const};")
        lines.append(
            f"    cfg.dopamine = {_c_double(sp.get('dopamine', 1.0))};")
        lines.append(
            f"    cfg.plasticity_mode = {_plasticity_const(sp)};")
        self._open_output(lines)
        lines += [
            "    PairResult res;",
            f"    int rc = sim_run_pair_ex(out, &cfg, &res, {self._spikes_flag()});",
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
        if synapse is not None:
            kind_const = _kind_const(synapse.kind)
            synapse_kind_for_taus = synapse.kind
            rise_d, decay_d = _kind_tau_defaults(synapse.kind)
            rev_d = {SynapseType.GABAA: -80.0,
                     SynapseType.GABAB: -90.0}.get(synapse.kind, 0.0)
        else:
            kind_const = "SOMA_SYNAPSE_BASIC"
            synapse_kind_for_taus = SynapseType.BASIC
            rise_d, decay_d = 0.5, 5.0
            rev_d = 0.0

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
            f"    cfg.i_ext_pa = {_c_double(self._ext_or(neurons[0].params))};",
            f"    cfg.lif_params.tau_m = {_c_double(neurons[0].params.get('tau_m', 20.0))};",
            f"    cfg.lif_params.v_rest = {_c_double(neurons[0].params.get('v_rest', -70.0))};",
            f"    cfg.lif_params.v_thresh = {_c_double(neurons[0].params.get('v_thresh', -55.0))};",
            f"    cfg.lif_params.v_reset = {_c_double(neurons[0].params.get('v_reset', -75.0))};",
            f"    cfg.lif_params.r_m = {_c_double(neurons[0].params.get('r_m', 100.0))};",
            f"    cfg.delay_ms = {_c_double(sp.get('delay', 5.0))};",
            f"    cfg.conductance_ns = {_c_double(sp.get('conductance', 50.0))};",
            f"    cfg.reversal_mv = {_c_double(sp.get('reversal', rev_d))};",
        ]
        if synapse_kind_for_taus in (SynapseType.CHEMICAL, SynapseType.NMDA,
                                     SynapseType.GABAA, SynapseType.GABAB):
            lines += [
                f"    cfg.tau_rise_ms = {_c_double(sp.get('tau_rise', rise_d))};",
                f"    cfg.tau_decay_ms = {_c_double(sp.get('tau_decay', decay_d))};",
            ]
        lines.append(f"    cfg.synapse_kind = {kind_const};")
        lines.append(
            f"    cfg.dopamine = {_c_double(sp.get('dopamine', 1.0))};")
        lines.append(
            f"    cfg.plasticity_mode = {_plasticity_const(sp)};")
        lines += [
            f"    cfg.inhibitory_fraction = {_c_double(sp.get('inhibitory_fraction', 0.2))};",
            f"    cfg.inhibitory_reversal_mv = {_c_double(sp.get('inhibitory_reversal', -80.0))};",
            f"    cfg.inhibitory_conductance_ns = {_c_double(sp.get('inhibitory_conductance', 50.0))};",
            f"    cfg.inhibitory_delay_ms = {_c_double(sp.get('inhibitory_delay', 2.0))};",
            f"    cfg.inhibitory_tau_rise_ms = {_c_double(sp.get('inhibitory_tau_rise', 0.3))};",
            f"    cfg.inhibitory_tau_decay_ms = {_c_double(sp.get('inhibitory_tau_decay', 3.0))};",
        ]
        topo_name = sp.get("topology", "random")
        if topo_name not in _TOPOLOGY_CONST:
            raise ValueError(f"topology no soportada: {topo_name!r}")
        lines += [
            f"    cfg.topology = {_TOPOLOGY_CONST[topo_name]};",
            f"    cfg.topo_param = {_c_double(sp.get('topo_param', 0.0))};",
            f"    cfg.homeo_target_hz = {_c_double(sp.get('homeo_target_hz', 0.0))};",
            f"    cfg.homeo_eta = {_c_double(sp.get('homeo_eta', 0.1))};",
            f"    cfg.homeo_tau_ms = {_c_double(sp.get('homeo_tau', 1000.0))};",
            f"    cfg.prune_period_steps = {int(sp.get('prune_period', 0))};",
            f"    cfg.prune_w_threshold = {_c_double(sp.get('prune_w_threshold', 0.05))};",
            f"    cfg.record_idx = {self.program.launch.record if self.program.launch.record is not None else -1};",
            f"    cfg.noise_sigma_pa = {_c_double(sp.get('noise_sigma', 0.0))};",
            f"    cfg.corr_noise_frac = {_c_double(sp.get('corr_noise_frac', 0.0))};",
            f"    cfg.adapt_step_pa = {_c_double(sp.get('adapt_step', 0.0))};",
            f"    cfg.adapt_tau_ms = {_c_double(sp.get('adapt_tau', 100.0))};",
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
        if program.launch.record is not None and program.launch.record < 0:
            raise ValueError(
                f"launch record negativo: {program.launch.record}")
        if program.launch.solver not in ("euler", "midpoint", "rk4"):
            raise ValueError(
                f"solver no soportado en la via C: {program.launch.solver!r} "
                "(usa euler, midpoint o rk4)"
            )
        if program.launch.solver != "euler":
            # midpoint/RK4 verdaderos solo en neurona unica LIF (corriente
            # constante por paso); en par/red la corriente varia dentro
            # del paso y exigirian etapas sinapticas: se rechaza explicito
            # en vez de integrar Euler en silencio como antes.
            single_lif = (
                not program.networks
                and len(program.neurons) == 1
                and not program.synapses
                and program.neurons[0].type == NeuronType.LIF
            )
            if not single_lif:
                raise ValueError(
                    f"solver {program.launch.solver!r} solo soportado en "
                    "neurona unica LIF (usa euler en par/red)"
                )
        if program.launch.mode not in ("full", "spikes"):
            raise ValueError(
                f"mode no soportado en launch: {program.launch.mode!r} "
                "(usa full o spikes)"
            )

        neurons = program.neurons
        synapses = program.synapses

        if program.networks:
            if (
                len(synapses) <= 1
                and len(neurons) >= 1
                and all(n.type == NeuronType.LIF for n in neurons)
            ):
                if (program.launch.record is not None
                        and not (0 <= program.launch.record < len(neurons))):
                    raise ValueError(
                        "launch record fuera de rango para la red: "
                        f"{program.launch.record}")
                syn = synapses[0] if synapses else None
                return "\n".join(self._main_network(neurons, syn))
            raise ValueError(
                "network no soportada: se esperan neuronas LIF y como "
                "maximo 1 sinapsis de plantilla"
            )

        if len(neurons) == 1 and not synapses:
            if program.launch.record not in (None, 0):
                raise ValueError(
                    "launch record fuera de rango para una neurona: "
                    f"{program.launch.record}")
            neuron = neurons[0]
            if neuron.type == NeuronType.LIF:
                body = self._main_single_lif(neuron)
            elif neuron.type == NeuronType.IZHIKEVICH:
                body = self._main_single_izh(neuron)
            elif neuron.type == NeuronType.ADEX:
                body = self._main_single_adex(neuron)
            elif neuron.type == NeuronType.HH:
                body = self._main_single_hh(neuron)
            elif neuron.type == NeuronType.MULTI2:
                body = self._main_single_multi(neuron)
            else:  # pragma: no cover - enum cerrado
                raise ValueError(f"tipo de neurona no soportado: {neuron.type!r}")
        elif (
            len(neurons) == 2
            and len(synapses) == 1
            and all(n.type == NeuronType.LIF for n in neurons)
        ):
            if program.launch.record not in (None, 0, 1):
                raise ValueError(
                    "launch record fuera de rango para un par: "
                    f"{program.launch.record}")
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
