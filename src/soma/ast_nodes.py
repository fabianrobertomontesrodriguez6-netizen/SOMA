from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
from enum import Enum

class NeuronType(Enum):
    LIF = "LIF"
    IZHIKEVICH = "Izhikevich"
    ADEX = "AdEx"
    HH = "HH"
    MULTI2 = "Multi"

class SynapseType(Enum):
    BASIC = "basic"
    CHEMICAL = "chemical"
    NMDA = "nmda"
    GABAA = "gabaa"
    GABAB = "gabab"
    ELECTRICAL = "electrical"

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
    solver: str = "euler"   # euler | midpoint (rk4 aun no soportado)
    mode: str = "full"      # full | spikes
    inject_pa: Optional[float] = None  # override de i_ext si se fija
    record: Optional[int] = None       # monitorizar neurona: traza de voltaje
    kind: str = "pair"  # 'pair' o 'network'
    pre_neuron: Optional[str] = None
    post_neuron: Optional[str] = None
    stimulus: Optional[Dict[str, Any]] = None
    monitors: List[str] = field(default_factory=list)
    output: str = "run.csv"

@dataclass
class BodyStatement:
    """Sentencia ejecutable del cuerpo del programa (post-construccion).

    kind: pensar|excitar|spikes|recordar|recuperar|recuperar_hibrido|
          olvidar|consolidar|replay|guardar|cargar|abrir_sesion|
          cerrar_sesion|en_transaccion|ejecutar
    text: cadena entre comillas (recordar/recuperar/guardar/cargar/abrir_sesion)
    value: numero principal (pasos, indice, cantidad, saliencia, id)
    value2: numero secundario (cantidad en excitar, limite en recuperar)
    block: sentencias hijas (solo en_transaccion)
    tipo: tipo de engrama (solo recordar: episodica/semantica/...)
    """
    kind: str
    text: Optional[str] = None
    value: Optional[float] = None
    value2: Optional[float] = None
    block: List["BodyStatement"] = field(default_factory=list)
    tipo: Optional[str] = None


@dataclass
class Program:
    neurons: List[Neuron] = field(default_factory=list)
    synapses: List[Synapse] = field(default_factory=list)
    networks: List[Network] = field(default_factory=list)
    launch: Launch = field(default_factory=Launch)
    body: List[BodyStatement] = field(default_factory=list)
