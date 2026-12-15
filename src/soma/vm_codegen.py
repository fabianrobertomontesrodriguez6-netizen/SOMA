"""Compilador mínimo de Soma (.soma) al bytecode de la VM (ensamblador texto).

Soporta, en este corte:
  * 1 neurona LIF con parámetros por defecto del runtime;
  * 2 neuronas LIF + 1 sinapsis chemical (taus explícitos);
  * network de <=64 neuronas LIF totalmente conectadas (chemical o sin
    sinapsis plantilla), que imprime el conteo de spikes por neurona.
Todo lo demás (Izhikevich, sinapsis basic, parámetros LIF no por defecto,
otras formas) levanta ValueError con el motivo: la VM aún no los expresa.
"""
from __future__ import annotations

from src.soma.ast_nodes import NeuronType, SynapseType

_DEFAULT_LIF = {
    "tau_m": 20.0,
    "v_rest": -70.0,
    "v_thresh": -55.0,
    "v_reset": -75.0,
    "r_m": 100.0,
}


def _check_default_lif(neuron, what="neurona"):
    for key, default in _DEFAULT_LIF.items():
        if float(neuron.params.get(key, default)) != default:
            raise ValueError(
                f"{what}: parametro {key} no por defecto "
                f"({neuron.params.get(key)}) aun no soportado por la VM"
            )


def _steps(program):
    return round(program.launch.duration_ms / program.launch.dt_ms)


def _emit_neuron(lines, params):
    lines.append(f"PUSH_CONST {float(params.get('i_ext', 0.0))!r}")
    lines.append("NEW_NEURON")


def soma_vm_text(soma_text: str) -> str:
    """Traduce un programa .soma a texto ensamblador de la VM."""
    from src.soma.parser import parse_soma

    program = parse_soma(soma_text)
    neurons = program.neurons
    synapses = program.synapses
    lines: list[str] = []

    if program.networks:
        if not (1 <= len(neurons) <= 64):
            raise ValueError("network VM: se esperan 1..64 neuronas")
        if len(synapses) > 1:
            raise ValueError("network VM: como maximo 1 sinapsis plantilla")
        for n in neurons:
            if n.type != NeuronType.LIF:
                raise ValueError("network VM: solo neuronas LIF por ahora")
            _check_default_lif(n)
        syn = synapses[0] if synapses else None
        if syn is not None and syn.kind != SynapseType.CHEMICAL:
            raise ValueError("network VM: la sinapsis VM es chemical por ahora")
        for n in neurons:
            _emit_neuron(lines, n.params)
            lines.append("POP")
        if syn is not None:
            sp = syn.params
            cond = float(sp.get("conductance", 50.0))
            delay = float(sp.get("delay", 5.0))
            rise = float(sp.get("tau_rise", 0.5))
            decay = float(sp.get("tau_decay", 5.0))
            for i in range(len(neurons)):
                for j in range(len(neurons)):
                    if i == j:
                        continue
                    lines.append(f"PUSH_CONST {i}.0")
                    lines.append(f"PUSH_CONST {j}.0")
                    lines.append(f"PUSH_CONST {cond!r}")
                    lines.append(f"PUSH_CONST {delay!r}")
                    lines.append(f"PUSH_CONST {rise!r}")
                    lines.append(f"PUSH_CONST {decay!r}")
                    lines.append("NEW_SYNAPSE_TAUS")
        lines.append(f"PUSH_CONST {_steps(program)}.0")
        lines.append("TICK")
        for i in range(len(neurons)):
            lines.append(f"PUSH_CONST {i}.0")
            lines.append("SPIKES")
            lines.append("PRINT")
        lines.append("HALT")
        return "\n".join(lines) + "\n"

    if len(neurons) == 1 and not synapses:
        neuron = neurons[0]
        if neuron.type != NeuronType.LIF:
            raise ValueError("VM: solo neuronas LIF por ahora")
        _check_default_lif(neuron)
        _emit_neuron(lines, neuron.params)
        lines.append("POP")
        lines.append(f"PUSH_CONST {_steps(program)}.0")
        lines.append("TICK")
        lines.append("PUSH_CONST 0.0")
        lines.append("SPIKES")
        lines.append("PRINT")
        lines.append("HALT")
        return "\n".join(lines) + "\n"

    if len(neurons) == 2 and len(synapses) == 1:
        syn = synapses[0]
        if syn.kind != SynapseType.CHEMICAL:
            raise ValueError("VM: la sinapsis VM es chemical por ahora")
        for n in neurons:
            if n.type != NeuronType.LIF:
                raise ValueError("VM: solo neuronas LIF por ahora")
            _check_default_lif(n)
        sp = syn.params
        _emit_neuron(lines, neurons[0].params)
        _emit_neuron(lines, neurons[1].params)
        # Pila: [pre=0, post=1]; NEW_SYNAPSE_TAUS consume post/pre tras
        # conductancia, retardo, tau_rise y tau_decay.
        lines.append(f"PUSH_CONST {float(sp.get('conductance', 50.0))!r}")
        lines.append(f"PUSH_CONST {float(sp.get('delay', 5.0))!r}")
        lines.append(f"PUSH_CONST {float(sp.get('tau_rise', 0.5))!r}")
        lines.append(f"PUSH_CONST {float(sp.get('tau_decay', 5.0))!r}")
        lines.append("NEW_SYNAPSE_TAUS")
        lines.append(f"PUSH_CONST {_steps(program)}.0")
        lines.append("TICK")
        lines.append("PUSH_CONST 1.0")
        lines.append("SPIKES")
        lines.append("PRINT")
        lines.append("PUSH_CONST 0.0")
        lines.append("SPIKES")
        lines.append("PRINT")
        lines.append("HALT")
        return "\n".join(lines) + "\n"

    raise ValueError(
        "programa no soportado por el compilador VM: se espera "
        "1 neurona LIF, un par con sinapsis chemical o una network"
    )
