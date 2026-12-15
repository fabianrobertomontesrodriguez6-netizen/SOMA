"""Compilador de Soma (.soma) al bytecode de la VM (ensamblador texto).

Soporta:
  * 1 neurona (LIF con cualquier parámetro, o Izhikevich);
  * 2 neuronas + 1 sinapsis (basic o chemical con taus explícitos);
  * network de <=64 neuronas replicando la generacion de sim_run_network
    (semilla 1: conectividad, heterogeneidad e inhibidoras del runtime),
    que imprime el conteo de spikes por neurona.
Con cuerpo de sentencias presente, estas sustituyen al tick implícito.
Todo lo demás levanta ValueError con el motivo.
"""
from __future__ import annotations

import math

from src.soma.ast_nodes import NeuronType, SynapseType

_MASK64 = (1 << 64) - 1


class _Rng:
    """Espejo del xorshift64* de sim.c, para reproducir la misma red."""

    def __init__(self, state):
        self.state = state & _MASK64

    def next_u64(self):
        x = self.state
        x ^= x >> 12
        x ^= (x << 25) & _MASK64
        x ^= x >> 27
        self.state = x & _MASK64
        return (self.state * 0x2545F4914F6CDD1D) & _MASK64

    def uniform(self):
        return (self.next_u64() >> 11) * (1.0 / 9007199254740992.0)


def _is_inhibitory(idx, n, n_inhib):
    if n_inhib <= 0:
        return False
    if n_inhib >= n:
        return True
    return (idx + 1) * n_inhib // n > idx * n_inhib // n

_DEFAULT_LIF = {
    "tau_m": 20.0,
    "v_rest": -70.0,
    "v_thresh": -55.0,
    "v_reset": -75.0,
    "r_m": 100.0,
}


def _steps(program):
    return round(program.launch.duration_ms / program.launch.dt_ms)


def _emit_neuron(lines, neuron, i_ext_override=None):
    """Emite la creacion de una neurona (LIF por defecto/con parametros o Izh)."""
    if neuron.type not in (NeuronType.LIF, NeuronType.IZHIKEVICH):
        raise ValueError(
            f"neurona {neuron.type.value} no soportada en VM aun "
            "(usa la via C con soma run)"
        )
    params = neuron.params
    i_ext = (float(i_ext_override) if i_ext_override is not None
             else float(params.get("i_ext", 0.0)))
    if neuron.type == NeuronType.IZHIKEVICH:
        # Orden de pila VM: v0, a, b, c, d, i_ext (el tope se consume primero).
        lines.append(f"PUSH_CONST {float(params.get('v0', -70.0))!r}")
        lines.append(f"PUSH_CONST {float(params.get('a', 0.02))!r}")
        lines.append(f"PUSH_CONST {float(params.get('b', 0.2))!r}")
        lines.append(f"PUSH_CONST {float(params.get('c', -65.0))!r}")
        lines.append(f"PUSH_CONST {float(params.get('d', 8.0))!r}")
        lines.append(f"PUSH_CONST {i_ext!r}")
        lines.append("NEW_NEURON_IZH")
        return
    values = [float(params.get(k, d)) for k, d in _DEFAULT_LIF.items()]
    if all(float(params.get(k, d)) == d for k, d in _DEFAULT_LIF.items()):
        lines.append(f"PUSH_CONST {i_ext!r}")
        lines.append("NEW_NEURON")
        return
    tau_m, v_rest, v_thresh, v_reset, r_m = values
    for v in (i_ext, tau_m, v_rest, v_thresh, v_reset, r_m):
        lines.append(f"PUSH_CONST {v!r}")
    lines.append("NEW_NEURON_PARAMS")


def _num(value) -> str:
    value = float(value)
    return f"{int(value)}.0" if value == int(value) else repr(value)


def _quoted(text):
    if text is None or '"' in text or "\n" in text:
        raise ValueError("VM: texto no valido para el ensamblador")
    return f'"{text}"'


def _emit_body(lines, statements):
    """Emite las sentencias del cuerpo (pensar/recordar/...) tras construir."""
    for stmt in statements:
        kind = stmt.kind
        if kind == "pensar":
            lines.append(f"PUSH_CONST {_num(stmt.value)}")
            lines.append("TICK")
        elif kind == "excitar":
            lines.append(f"PUSH_CONST {_num(stmt.value)}")
            lines.append(f"PUSH_CONST {_num(stmt.value2)}")
            lines.append("EXCITE")
        elif kind == "spikes":
            lines.append(f"PUSH_CONST {_num(stmt.value)}")
            lines.append("SPIKES")
            lines.append("PRINT")
        elif kind == "recordar":
            lines.append(f"PUSH_CONST {_num(stmt.value)}")
            lines.append(f"MEM_STORE {_quoted(stmt.text)}")
        elif kind == "recuperar":
            if stmt.value2 is None:
                lines.append(f"MEM_RECALL {_quoted(stmt.text)}")
            else:
                lines.append(
                    f"MEM_LIST {_quoted(stmt.text)} {_num(stmt.value2)}")
            lines.append("PRINT")
        elif kind == "recuperar_hibrido":
            lines.append(
                f"MEM_RECALL_HYBRID {_quoted(stmt.text)} {_num(stmt.value2)}")
            lines.append("PRINT")
        elif kind == "replay":
            lines.append("MEM_REPLAY")
            lines.append("POP")
        elif kind == "olvidar":
            lines.append(f"PUSH_CONST {_num(stmt.value)}")
            lines.append("MEM_FORGET_ID")
            lines.append("POP")
        elif kind == "consolidar":
            lines.append("MEM_CONSOLIDATE")
            lines.append("POP")
        elif kind == "guardar":
            lines.append(f"SNAPSHOT_SAVE {_quoted(stmt.text)}")
        elif kind == "cargar":
            lines.append(f"SNAPSHOT_LOAD {_quoted(stmt.text)}")
        elif kind == "abrir_sesion":
            lines.append(f"SESSION_OPEN {_quoted(stmt.text)}")
        elif kind == "cerrar_sesion":
            lines.append("SESSION_CLOSE")
        elif kind == "ejecutar":
            # El opcode imprime la salida capturada del hijo y empuja rc.
            lines.append(f"RUN_SCRIPT {_quoted(stmt.text)}")
            lines.append("POP")
        elif kind == "en_transaccion":
            lines.append("TX_BEGIN")
            _emit_body(lines, stmt.block)
            lines.append("TX_COMMIT")
        else:  # pragma: no cover - el parser solo produce estos kinds
            raise ValueError(f"VM: sentencia no soportada: {kind}")


def soma_vm_text(soma_text: str) -> str:
    """Traduce un programa .soma a texto ensamblador de la VM."""
    from src.soma.parser import parse_soma

    program = parse_soma(soma_text)
    if program.launch.record is not None:
        raise ValueError("launch record aun no soportado en la VM")
    if program.launch.solver != "euler":
        raise ValueError(
            f"solver no soportado en VM: {program.launch.solver!r} "
            "(el tick VM es Euler)"
        )
    neurons = program.neurons
    synapses = program.synapses
    has_body = bool(program.body)
    lines: list[str] = []

    if program.networks:
        if not (1 <= len(neurons) <= 64):
            raise ValueError("network VM: se esperan 1..64 neuronas")
        if len(synapses) > 1:
            raise ValueError("network VM: como maximo 1 sinapsis plantilla")
        syn = synapses[0] if synapses else None
        # Replicar la generacion de sim_run_network (misma semilla=1):
        # heterogeneidad por neurona/sinapsis con su propio RNG y
        # reparto inhibidor uniforme, para que VM y via C coincidan.
        sp_net = syn.params if syn is not None else {}
        base = neurons[0].params
        het_rng = _Rng(((1 * 0x9E3779B97F4A7C15) ^ 0xA0761D6477A8D3D9) & _MASK64)
        if het_rng.state == 0:
            het_rng.state = 0x9E3779B97F4A7C15
        if "dopamine" in sp_net:
            lines.append(f"PUSH_CONST {float(sp_net['dopamine'])!r}")
            lines.append("SET_DOPAMINE")
        for _ in neurons:
            tau_factor = 1.0 + (het_rng.uniform() * 2.0 - 1.0) * 0.3
            ext_factor = max(0.05, 1.0 + (het_rng.uniform() * 2.0 - 1.0) * 0.5)
            lines.append(
                f"PUSH_CONST {(float(program.launch.inject_pa) if program.launch.inject_pa is not None else float(base.get('i_ext', 0.0))) * ext_factor!r}")
            lines.append(
                f"PUSH_CONST {float(base.get('tau_m', 20.0)) * tau_factor!r}")
            lines.append(f"PUSH_CONST {float(base.get('v_rest', -70.0))!r}")
            lines.append(f"PUSH_CONST {float(base.get('v_thresh', -55.0))!r}")
            lines.append(f"PUSH_CONST {float(base.get('v_reset', -75.0))!r}")
            lines.append(f"PUSH_CONST {float(base.get('r_m', 100.0))!r}")
            lines.append("NEW_NEURON_PARAMS")
            lines.append("POP")
        if syn is not None:
            sp = syn.params
            cond_base = float(sp.get("conductance", 50.0))
            delay = float(sp.get("delay", 5.0))
            rise = float(sp.get("tau_rise", 50.0 if syn.kind in (
                SynapseType.NMDA, SynapseType.GABAB) else 0.5))
            decay = float(sp.get("tau_decay", 100.0 if syn.kind in (
                SynapseType.NMDA, SynapseType.GABAB) else 5.0))
            rev_exc = float(sp.get("reversal", -80.0 if syn.kind == SynapseType.GABAA
                                   else -90.0 if syn.kind == SynapseType.GABAB
                                   else 0.0))
            inh_frac = float(sp.get("inhibitory_fraction", 0.2))
            inh_rev = float(sp.get("inhibitory_reversal", -80.0))
            inh_cond = float(sp.get("inhibitory_conductance", 50.0))
            inh_delay = float(sp.get("inhibitory_delay", 2.0))
            inh_rise = float(sp.get("inhibitory_tau_rise", 0.3))
            inh_decay = float(sp.get("inhibitory_tau_decay", 3.0))
            n_neur = len(neurons)
            n_inhib = int(math.ceil(inh_frac * n_neur))
            prob = float(sp.get(
                "connect_prob", 1.0 if n_neur <= 10 else 0.01))
            conn_rng = _Rng(1 | 1)
            for i in range(n_neur):
                for j in range(n_neur):
                    if i == j:
                        continue
                    if conn_rng.uniform() >= prob:
                        continue
                    cond_factor = max(
                        0.05, 1.0 + (het_rng.uniform() * 2.0 - 1.0) * 0.5)
                    inhib = _is_inhibitory(i, n_neur, n_inhib)
                    cond = (inh_cond if inhib else cond_base) * cond_factor
                    rev = inh_rev if inhib else rev_exc
                    delay_e = inh_delay if inhib else delay
                    rise_e = inh_rise if inhib else rise
                    decay_e = inh_decay if inhib else decay
                    lines.append(f"PUSH_CONST {i}.0")
                    lines.append(f"PUSH_CONST {j}.0")
                    lines.append(f"PUSH_CONST {cond!r}")
                    if syn.kind == SynapseType.ELECTRICAL:
                        lines.append("NEW_SYNAPSE_GAP")
                        continue
                    lines.append(f"PUSH_CONST {delay_e!r}")
                    if syn.kind in (SynapseType.CHEMICAL, SynapseType.NMDA,
                                    SynapseType.GABAA, SynapseType.GABAB):
                        lines.append(f"PUSH_CONST {rise_e!r}")
                        lines.append(f"PUSH_CONST {decay_e!r}")
                        lines.append(f"PUSH_CONST {rev!r}")
                        if syn.kind == SynapseType.NMDA and not inhib:
                            lines.append("NEW_SYNAPSE_NMDA_REV")
                        else:
                            lines.append("NEW_SYNAPSE_TAUS_REV")
                    else:
                        lines.append(f"PUSH_CONST {rev!r}")
                        lines.append("NEW_SYNAPSE_BASIC_REV")
        if not has_body:
            lines.append(f"PUSH_CONST {_steps(program)}.0")
            lines.append("TICK")
            for i in range(len(neurons)):
                lines.append(f"PUSH_CONST {i}.0")
                lines.append("SPIKES")
                lines.append("PRINT")
        else:
            _emit_body(lines, program.body)
        lines.append("HALT")
        return "\n".join(lines) + "\n"

    if len(neurons) == 1 and not synapses:
        neuron = neurons[0]
        _emit_neuron(lines, neuron, program.launch.inject_pa)
        lines.append("POP")
        if not has_body:
            lines.append(f"PUSH_CONST {_steps(program)}.0")
            lines.append("TICK")
            lines.append("PUSH_CONST 0.0")
            lines.append("SPIKES")
            lines.append("PRINT")
        else:
            _emit_body(lines, program.body)
        lines.append("HALT")
        return "\n".join(lines) + "\n"

    if len(neurons) == 2 and len(synapses) == 1:
        syn = synapses[0]
        sp = syn.params
        if "dopamine" in sp:
            lines.append(f"PUSH_CONST {float(sp['dopamine'])!r}")
            lines.append("SET_DOPAMINE")
        _emit_neuron(lines, neurons[0], program.launch.inject_pa)
        _emit_neuron(lines, neurons[1], program.launch.inject_pa)
        # Pila: [pre=0, post=1]; la sinapsis consume post/pre tras
        # conductancia y retardo (y taus/reversal segun el tipo).
        cond = float(sp.get("conductance", 50.0))
        delay = float(sp.get("delay", 5.0))
        rev = float(sp.get("reversal", 0.0))
        lines.append(f"PUSH_CONST {cond!r}")
        if syn.kind == SynapseType.ELECTRICAL:
            lines.append("NEW_SYNAPSE_GAP")
        elif syn.kind == SynapseType.BASIC:
            lines.append(f"PUSH_CONST {delay!r}")
            lines.append(f"PUSH_CONST {rev!r}")
            lines.append("NEW_SYNAPSE_BASIC_REV")
        else:
            rise_d = {"nmda": 50.0, "gabab": 50.0}.get(syn.kind.value, 0.5)
            decay_d = {"nmda": 100.0, "gabab": 100.0}.get(syn.kind.value, 5.0)
            rev_d = {"gabaa": -80.0, "gabab": -90.0}.get(syn.kind.value, rev)
            lines.append(f"PUSH_CONST {delay!r}")
            lines.append(f"PUSH_CONST {float(sp.get('tau_rise', rise_d))!r}")
            lines.append(f"PUSH_CONST {float(sp.get('tau_decay', decay_d))!r}")
            lines.append(f"PUSH_CONST {rev_d!r}")
            if syn.kind == SynapseType.NMDA:
                lines.append("NEW_SYNAPSE_NMDA_REV")
            else:
                lines.append("NEW_SYNAPSE_TAUS_REV")
        if not has_body:
            lines.append(f"PUSH_CONST {_steps(program)}.0")
            lines.append("TICK")
            lines.append("PUSH_CONST 1.0")
            lines.append("SPIKES")
            lines.append("PRINT")
            lines.append("PUSH_CONST 0.0")
            lines.append("SPIKES")
            lines.append("PRINT")
        else:
            _emit_body(lines, program.body)
        lines.append("HALT")
        return "\n".join(lines) + "\n"

    raise ValueError(
        "programa no soportado por el compilador VM: se espera "
        "1 neurona LIF, un par con sinapsis chemical o una network"
    )
