from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
from enum import Enum

class NeuronType(Enum):
    LIF = "LIF"
    IZHIKEVICH = "Izhikevich"

class SynapseType(Enum):
    BASIC = "basic"
    CHEMICAL = "chemical"

@dataclass
class Neuron:
    name: str
    type: NeuronType
    params: Dict[str, Any] = field(default_factory=dict)

@dataclass
class Synapse:
    kind: SynapseType
    pre_neuron: str
    post_neuron: str
    params: Dict[str, Any] = field(default_factory=dict)

@dataclass
class Network:
    name: str
    neurons: List[str] = field(default_factory=list)
    synapses: List[Synapse] = field(default_factory=list)

@dataclass
class Launch:
    duration_ms: float = 100.0
    dt_ms: float = 0.1
    kind: str = "pair"  # 'pair' o 'network'
    pre_neuron: Optional[str] = None
    post_neuron: Optional[str] = None
    stimulus: Optional[Dict[str, Any]] = None
    monitors: List[str] = field(default_factory=list)
    output: str = "run.csv"

@dataclass
class Program:
    neurons: List[Neuron] = field(default_factory=list)
    synapses: List[Synapse] = field(default_factory=list)
    networks: List[Network] = field(default_factory=list)
    launch: Launch = field(default_factory=Launch)
