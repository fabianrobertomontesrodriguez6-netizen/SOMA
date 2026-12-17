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
class Expr:
    """Expresion del cuerpo (las constantes numericas sueltas son float).

    op: texto (constante, en text) | var (global, name) | local (name, slot) |
        lista (elementos) | diccionario (clave, valor, clave...) |
        indice (coleccion, indice) | neg | no | llamada (name) | y | o |
        + - * / % ** == != < <= > >=
    En llamada, `user` distingue las `fn` del programa de las internas.
    """
    op: str
    args: List[Any] = field(default_factory=list)  # float | Expr
    name: Optional[str] = None
    text: Optional[str] = None
    slot: Optional[int] = None
    user: bool = False
    pos: Optional[tuple] = field(default=None, compare=False)  # (linea, col)


@dataclass
class BodyStatement:
    """Sentencia ejecutable del cuerpo del programa (post-construccion).

    kind: pensar|excitar|spikes|recordar|recuperar|recuperar_hibrido|
          olvidar|consolidar|replay|guardar|cargar|abrir_sesion|
          cerrar_sesion|en_transaccion|ejecutar|
          asignar|asignar_indice|si|mientras|para|para_en|imprimir|
          retorna|expresion
    text: texto de recordar/recuperar* (str si es constante, Expr si no),
          cadena literal (guardar/cargar/abrir_sesion/ejecutar) o nombre de
          variable (asignar/para/para_en)
    target: en asignar_indice, la Expr `indice` que se modifica
    value: valor principal (pasos, indice, cantidad, saliencia, id, condicion,
           inicio de para, coleccion de para_en); float si es constante,
           Expr si no
    value2: valor secundario (cantidad en excitar, limite en recuperar,
            fin de para)
    step: paso de para (constante distinta de 0)
    args: expresiones de imprimir
    block: sentencias hijas (en_transaccion/si/mientras/para*)
    orelse: sentencias de la rama sino
    slot: hueco local de la variable (asignar/para* dentro de fn); None=global
    tipo: tipo de engrama (solo recordar: episodica/semantica/...)
    """
    kind: str
    text: Any = None
    target: Optional[Expr] = None
    value: Any = None
    value2: Any = None
    step: float = 1.0
    args: List[Any] = field(default_factory=list)
    block: List["BodyStatement"] = field(default_factory=list)
    orelse: List["BodyStatement"] = field(default_factory=list)
    tipo: Optional[str] = None
    slot: Optional[int] = None
    pos: Optional[tuple] = field(default=None, compare=False)  # (linea, col)


@dataclass
class Function:
    """fn nombre(params) { body }. Los parametros ocupan los huecos locales
    0..len(params)-1 y las demas variables los siguientes hasta n_slots;
    a partir de ahi van los contadores de `para`."""
    name: str
    params: List[str] = field(default_factory=list)
    defaults: List[Optional[float]] = field(default_factory=list)
    body: List[BodyStatement] = field(default_factory=list)
    n_slots: int = 0


@dataclass
class Program:
    neurons: List[Neuron] = field(default_factory=list)
    synapses: List[Synapse] = field(default_factory=list)
    networks: List[Network] = field(default_factory=list)
    launch: Launch = field(default_factory=Launch)
    functions: List[Function] = field(default_factory=list)
    body: List[BodyStatement] = field(default_factory=list)
    # Bloque persona: clave -> texto o numero, en el orden escrito (None si
    # no hay). El parser lo pone tambien al principio del cuerpo.
    persona: Optional[Dict[str, Any]] = None
    # Bloques herramienta: nombre -> {cmd, permiso, tiempo}. Como persona,
    # el parser los pone tambien al principio del cuerpo.
    herramientas: Dict[str, Dict[str, Any]] = field(default_factory=dict)
