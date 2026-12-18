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

from src.soma.ast_nodes import Expr, NeuronType, SynapseType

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


_TOPOLOGIES = ("random", "spatial", "smallworld", "scalefree", "layered")


def _round_half_away(value):
    """Espejo de llround() para valores >= 0 (prob * n)."""
    return math.floor(value + 0.5) if value >= 0 else math.ceil(value - 0.5)


def _generate_edges(n, prob, topology, topo_param):
    """Genera la lista de aristas (pre, post) espejando sim_run_network.

    Mismo orden de consumo del RNG de conectividad que sim.c:
    random/spatial/layered sortean un uniforme por par ordenado (sin
    sortear en la diagonal); smallworld sortea beta (+ candidato si
    recablea) por vecino; scalefree sortea hasta m destinos únicos por
    neurona nueva con probabilidad proporcional al grado."""
    if topology is None:
        topology = "random"
    if topology not in _TOPOLOGIES:
        raise ValueError(f"topology no soportada en VM: {topology!r}")
    prob = float(prob)
    topo_param = float(topo_param)
    if not (0.0 <= prob <= 1.0):
        raise ValueError(f"connect_prob fuera de [0,1]: {prob!r}")
    rng = _Rng(1 | 1)
    edges = []
    if topology == "smallworld":
        kk = _round_half_away(prob * n)
        if kk < 2:
            kk = 2
        half = kk // 2
        if half < 1:
            half = 1
        beta = topo_param if topo_param > 0.0 else 0.1
        for i in range(n):
            for off in range(1, half + 1):
                j = (i + off) % n
                if rng.uniform() < beta:
                    cand = int(rng.uniform() * n)
                    if 0 <= cand < n and cand != i:
                        j = cand
                edges.append((i, j))
    elif topology == "scalefree":
        m = int(topo_param) if topo_param >= 1.0 else 2
        if m > n - 1:
            m = n - 1
        deg = [0] * n
        init_nodes = min(m + 1, n)
        for a in range(init_nodes):
            for b in range(init_nodes):
                if a == b:
                    continue
                edges.append((a, b))
                deg[a] += 1
                deg[b] += 1
        for v in range(init_nodes, n):
            chosen = []
            picked = 0
            while picked < m:
                total = sum(deg[u] for u in range(v))
                if total <= 0:
                    break
                r = rng.uniform() * total
                pick = v - 1
                cum = 0
                for u in range(v):
                    cum += deg[u]
                    if r < cum:
                        pick = u
                        break
                if pick not in chosen:
                    chosen.append(pick)
                    picked += 1
            for t in chosen:
                edges.append((v, t))
                deg[v] += 1
                deg[t] += 1
    else:
        # Espejo del generador O(E) de sim.c: salto geometrico por fila
        # (spatial: envolvente p + thinning exp(-d/sigma); layered:
        # solo el bloque de la capa siguiente). Misma distribucion y
        # mismo consumo de RNG que la via C.
        sigma = topo_param if topo_param > 0.0 else 0.1
        layers = int(topo_param) if topo_param >= 1.0 else 4
        is_spatial = topology == "spatial"
        is_layered = topology == "layered"
        for i in range(n):
            if is_layered:
                li = i * layers // n if n else 0
                if li + 1 >= layers:
                    continue
                blo = ((li + 1) * n + layers - 1) // layers
                bhi = min(n, ((li + 2) * n + layers - 1) // layers)
                slot_count = bhi - blo
            else:
                blo = 0
                slot_count = n - 1
            if slot_count <= 0 or prob <= 0.0:
                continue
            if prob >= 1.0 and not is_spatial:
                for slot in range(slot_count):
                    j = blo + slot if is_layered else (
                        slot if slot < i else slot + 1)
                    edges.append((i, j))
                continue
            if prob >= 1.0 and is_spatial:
                for j in range(n):
                    if j == i:
                        continue
                    d = abs(i - j) / n if n else 0.0
                    if d > 0.5:
                        d = 1.0 - d
                    if rng.uniform() < math.exp(-d / sigma):
                        edges.append((i, j))
                continue
            denom_log = math.log(1.0 - prob)
            slot = -1
            while True:
                gap = math.floor(math.log(1.0 - rng.uniform()) / denom_log)
                slot += gap + 1
                if slot >= slot_count:
                    break
                j = blo + slot if is_layered else (
                    slot if slot < i else slot + 1)
                if is_spatial:
                    d = abs(i - j) / n if n else 0.0
                    if d > 0.5:
                        d = 1.0 - d
                    if rng.uniform() >= math.exp(-d / sigma):
                        continue
                edges.append((i, j))
    return edges


_PLASTICITY_MODE = {"pairwise": 0, "triplet": 1, "bcm": 2}


def _emit_dynamics(lines, sp, *, network):
    """Emite SET_PLASTICITY (+ homeostasis/poda en red) si el programa
    los pide; valida valores como el runtime para no divergir en silencio."""
    if "plasticity" in sp:
        name = sp["plasticity"]
        if name not in _PLASTICITY_MODE:
            raise ValueError(f"plasticity no soportada en VM: {name!r}")
        lines.append(f"PUSH_CONST {float(_PLASTICITY_MODE[name])!r}")
        lines.append("SET_PLASTICITY")
    if not network:
        return
    if any(k in sp for k in ("homeo_target_hz", "homeo_eta", "homeo_tau")):
        target = float(sp.get("homeo_target_hz", 0.0))
        eta = float(sp.get("homeo_eta", 0.1))
        tau = float(sp.get("homeo_tau", 1000.0))
        if target < 0.0 or eta < 0.0 or (target > 0.0 and tau <= 0.0):
            raise ValueError("homeostasis VM: target/eta/tau invalidos")
        if target > 0.0:
            lines.append(f"PUSH_CONST {target!r}")
            lines.append(f"PUSH_CONST {eta!r}")
            lines.append(f"PUSH_CONST {tau!r}")
            lines.append("SET_HOMEOSTASIS")
    if "prune_period" in sp or "prune_w_threshold" in sp:
        period_f = float(sp.get("prune_period", 0))
        threshold = float(sp.get("prune_w_threshold", 0.05))
        if period_f < 0 or period_f != int(period_f) or threshold < 0.0:
            raise ValueError("poda VM: periodo/umbral invalidos")
        if int(period_f) > 0:
            lines.append(f"PUSH_CONST {float(int(period_f))!r}")
            lines.append(f"PUSH_CONST {threshold!r}")
            lines.append("SET_PRUNING")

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
    """Emite la creacion de una neurona (LIF/Izhikevich/AdEx/HH/Multi)."""
    params = neuron.params
    i_ext = (float(i_ext_override) if i_ext_override is not None
             else float(params.get("i_ext", 0.0)))
    if neuron.type == NeuronType.ADEX:
        # Pila VM: i_ext, tau_m, v_rest, v_thresh, v_reset, r_m,
        # delta_t, tau_w, a, b (el tope se consume primero).
        for v in (i_ext,
                  float(params.get("tau_m", 20.0)),
                  float(params.get("v_rest", -70.0)),
                  float(params.get("v_thresh", -50.0)),
                  float(params.get("v_reset", -60.0)),
                  float(params.get("r_m", 100.0)),
                  float(params.get("delta_t", 2.0)),
                  float(params.get("tau_w", 30.0)),
                  float(params.get("a", 2.0)),
                  float(params.get("b", 60.0))):
            lines.append(f"PUSH_CONST {float(v)!r}")
        lines.append("NEW_NEURON_ADEX")
        return
    if neuron.type == NeuronType.HH:
        lines.append(f"PUSH_CONST {i_ext!r}")
        lines.append("NEW_NEURON_HH")
        return
    if neuron.type == NeuronType.MULTI2:
        # Pila VM: i_soma, i_dend, tau_m, v_rest, v_thresh, v_reset,
        # r_m, tau_d, v_rest_d, r_d, g_c.
        v_rest = float(params.get("v_rest", -70.0))
        for v in (i_ext,
                  float(params.get("i_dend", 0.0)),
                  float(params.get("tau_m", 20.0)),
                  v_rest,
                  float(params.get("v_thresh", -55.0)),
                  float(params.get("v_reset", -75.0)),
                  float(params.get("r_m", 100.0)),
                  float(params.get("tau_d", 20.0)),
                  float(params.get("v_rest_d", v_rest)),
                  float(params.get("r_d", 100.0)),
                  float(params.get("g_c", 10.0))):
            lines.append(f"PUSH_CONST {float(v)!r}")
        lines.append("NEW_NEURON_MULTI2")
        return
    if neuron.type not in (NeuronType.LIF, NeuronType.IZHIKEVICH):
        raise ValueError(
            f"neurona {neuron.type.value} no soportada en VM aun "
            "(usa la via C con soma run)"
        )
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


_BINARY_OPS = {
    "+": "ADD", "-": "SUB", "*": "MUL", "/": "DIV", "%": "MOD", "**": "POW",
    "==": "EQ", "!=": "NE", "<": "LT", "<=": "LE", ">": "GT", ">=": "GE",
}
# Funciones nativas: indice de NATIVE_CALL (ver vm.h).
_NATIVES = {"sin": 0, "cos": 1, "sqrt": 2, "exp": 3, "log": 4, "abs": 5,
            "min": 6, "max": 7, "texto": 8, "numero": 9, "es_numero": 10,
            "longitud": 11, "contiene": 12, "minusculas": 13, "agregar": 14,
            "quitar": 15, "claves": 16, "ordenar": 17, "unir": 18,
            "dividir": 19, "trozo": 20, "copiar": 21, "obtener": 22,
            "azar": 24, "semilla": 25, "conectar": 26, "conexion": 27,
            "peso": 28, "fijar_peso": 29, "aprender_con_recompensa": 30,
            "recompensar": 31, "neuronas": 32, "conexiones": 33,
            "crear_neurona": 34, "desconectar": 35, "podar": 36, "brotar": 37,
            "plasticidad": 38, "fijar_plasticidad": 39, "calibrar": 40,
            "aprender_caso": 41, "parecido": 42,
            "escuchar": 43, "decir": 44, "configurar_voz": 45,
            "fuente": 46, "recuerdos_de": 47, "fuente_de": 48,
            "fecha_de": 49, "fecha_local": 50, "proceso": 51,
            "a_json": 52, "de_json": 53}
_ITERABLE = 23  # nativa: la lista que recorre `para x en coleccion`
# Elementos de un literal que pasan por la pila (256 huecos); los demas se
# anaden uno a uno a la coleccion ya creada.
_LITERAL_ON_STACK = 16
_RECALLS = {"recuperar": "MEM_RECALL", "recuperar_texto": "MEM_RECALL_TEXT",
            "recuperar_similar": "MEM_RECALL_SIMILAR"}
_VM_LOCALS = 32  # VM_LOCALS_PER_FRAME; cada `para` anidado usa dos
_CALL_MARK = "CALL @"  # llamada a una fn pendiente de direccion


class _Code(list):
    """Instrucciones emitidas, cada una con la posicion (linea, columna) del
    .soma que la origino, para situar los errores de ejecucion."""

    def __init__(self):
        super().__init__()
        self.pos = None       # posicion de lo que se emite ahora
        self.positions = []

    def append(self, line):
        super().append(line)
        self.positions.append(self.pos)

    def text(self):
        return "".join(
            line + (f" #@{pos[0]}:{pos[1]}" if pos else "")
            + (f"@{pos[2]}" if pos and len(pos) > 2 else "") + "\n"
            for line, pos in zip(self, self.positions))


def _jump(lines, op):
    """Emite un salto hacia delante; devuelve su posicion para _land."""
    lines.append(op)
    return len(lines) - 1


def _land(lines, pos):
    """Resuelve el salto `pos` a la siguiente instruccion. Los destinos son
    indices absolutos: `lines` debe tener una instruccion por elemento."""
    lines[pos] += f" {len(lines)}"


def _text_operand(text):
    """Cadena para PUSH_TEXT, el unico opcode con escapes."""
    for char, code in (("\\", "\\\\"), ('"', '\\"'), ("\n", "\\n"),
                       ("\t", "\\t"), ("\r", "\\r")):
        text = text.replace(char, code)
    return f'"{text}"'


def _emit_text_op(lines, op, text, operand=""):
    """Emite una operacion de memoria con su texto: en la instruccion si es
    una constante simple, o por la pila si se calcula o lleva escapes."""
    if isinstance(text, str) and not set(text) & set('"\n\r'):
        lines.append(f"{op} {_quoted(text)}{operand}")
        return
    if isinstance(text, str):
        lines.append(f"PUSH_TEXT {_text_operand(text)}")
    else:
        _emit_expr(lines, text)
    lines.append(f"{op}{operand}")


def _emit_expr(lines, expr):
    """Emite una expresion: deja exactamente un valor en la pila."""
    outer = lines.pos
    if isinstance(expr, Expr):
        lines.pos = expr.pos
    _emit_expr_code(lines, expr)
    lines.pos = outer


def _emit_expr_code(lines, expr):
    if not isinstance(expr, Expr):
        lines.append(f"PUSH_CONST {_num(expr)}")
        return
    if expr.op == "var":
        lines.append(f"LOAD_GLOBAL {_quoted(expr.name)}")
        return
    if expr.op == "texto":
        lines.append(f"PUSH_TEXT {_text_operand(expr.text)}")
        return
    if expr.op == "nulo":
        lines.append("PUSH_NULL")
        return
    if expr.op == "llamada" and expr.name in _RECALLS:
        arg = expr.args[0]
        constant = isinstance(arg, Expr) and arg.op == "texto"
        _emit_text_op(lines, _RECALLS[expr.name],
                      arg.text if constant else arg)
        return
    if expr.op == "local":
        lines.append(f"LOAD {expr.slot}")
        return
    if expr.op == "lista":
        _emit_list(lines, expr.args)
        return
    if expr.op == "diccionario":
        _emit_dict(lines, expr.args)
        return
    if expr.op in ("y", "o"):
        # Cortocircuito (AND/OR de la VM evaluan ambos lados):
        # permite `i < n y spikes(i) > 0`.
        stop_on_true = expr.op == "o"
        exits = []
        for arg in expr.args:
            _emit_expr(lines, arg)
            if stop_on_true:
                lines.append("NOT")
            exits.append(_jump(lines, "JUMP_IF_FALSE"))
        lines.append(f"PUSH_CONST {0.0 if stop_on_true else 1.0}")
        end = _jump(lines, "JUMP")
        for pos in exits:
            _land(lines, pos)
        lines.append(f"PUSH_CONST {1.0 if stop_on_true else 0.0}")
        _land(lines, end)
        return
    for arg in expr.args:
        _emit_expr(lines, arg)
    if expr.op == "neg":
        lines.append("NEG")
    elif expr.op == "indice":
        lines.append("INDEX")
    elif expr.op == "no":
        lines.append("NOT")
    elif expr.op in _BINARY_OPS:
        lines.append(_BINARY_OPS[expr.op])
    elif expr.user:
        # La direccion se conoce al final: la resuelve _finish.
        lines.append(f"{_CALL_MARK}{expr.name}")
    elif expr.name in _NATIVES:
        lines.append(f"NATIVE_CALL {_NATIVES[expr.name]} {len(expr.args)}")
    else:
        lines.append({"spikes": "SPIKES", "voltaje": "VOLTAGE",
                      "leer_entrada": "INPUT", "leer_texto": "INPUT_TEXT",
                      "hay_entrada": "INPUT_READY"}[expr.name])


def _emit_list(lines, items):
    for item in items[:_LITERAL_ON_STACK]:
        _emit_expr(lines, item)
    lines.append(f"BUILD_VECTOR {len(items[:_LITERAL_ON_STACK])}")
    for item in items[_LITERAL_ON_STACK:]:
        _emit_expr(lines, item)
        lines.append(f"NATIVE_CALL {_NATIVES['agregar']} 2")


def _emit_dict(lines, items):
    """items: clave, valor, clave, valor..."""
    first = items[:_LITERAL_ON_STACK]
    for item in first:
        _emit_expr(lines, item)
    lines.append(f"BUILD_DICT {len(first) // 2}")
    for i in range(len(first), len(items), 2):
        lines.append("DUP")
        _emit_expr(lines, items[i])
        _emit_expr(lines, items[i + 1])
        lines.append("SET_INDEX")
        lines.append("POP")


def _emit_store(lines, stmt):
    """Guarda el tope de la pila en la variable de la sentencia."""
    if stmt.slot is None:
        lines.append(f"STORE_GLOBAL {_quoted(stmt.text)}")
    else:
        lines.append(f"STORE {stmt.slot}")


def _for_slots(free):
    if free + 1 >= _VM_LOCALS:
        raise ValueError(
            f"VM: demasiados `para` anidados (maximo {_VM_LOCALS // 2})")
    return free, free + 1


def _emit_for_each(lines, stmt, free):
    """`para x en coleccion`: la longitud se mira en cada vuelta, asi que se
    recorren tambien los elementos agregados dentro del bloque."""
    i, items = _for_slots(free)
    _emit_expr(lines, stmt.value)
    lines.append(f"NATIVE_CALL {_ITERABLE} 1")
    lines.append(f"STORE {items}")
    lines.append("PUSH_CONST 0.0")
    lines.append(f"STORE {i}")
    start = len(lines)
    lines.append(f"LOAD {i}")
    lines.append(f"LOAD {items}")
    lines.append("COLLECTION_LEN")
    lines.append("LT")
    end = _jump(lines, "JUMP_IF_FALSE")
    lines.append(f"LOAD {items}")
    lines.append(f"LOAD {i}")
    lines.append("INDEX")
    _emit_store(lines, stmt)
    _emit_body(lines, stmt.block, free + 2)
    lines.append(f"LOAD {i}")
    lines.append("PUSH_CONST 1.0")
    lines.append("ADD")
    lines.append(f"STORE {i}")
    lines.append(f"JUMP {start}")
    _land(lines, end)


def _emit_for(lines, stmt, free):
    """`para`: contador y fin viven en locales propios, asi que reasignar
    la variable dentro del bloque no altera las vueltas."""
    i, stop = _for_slots(free)
    _emit_expr(lines, stmt.value)
    _emit_expr(lines, stmt.value2)
    lines.append(f"STORE {stop}")
    lines.append(f"STORE {i}")
    start = len(lines)
    lines.append(f"LOAD {i}")
    lines.append(f"LOAD {stop}")
    lines.append("LT" if stmt.step > 0 else "GT")
    end = _jump(lines, "JUMP_IF_FALSE")
    lines.append(f"LOAD {i}")
    _emit_store(lines, stmt)
    _emit_body(lines, stmt.block, free + 2)
    lines.append(f"LOAD {i}")
    lines.append(f"PUSH_CONST {_num(stmt.step)}")
    lines.append("ADD")
    lines.append(f"STORE {i}")
    lines.append(f"JUMP {start}")
    _land(lines, end)


def _emit_body(lines, statements, free=0):
    """Emite las sentencias del cuerpo (pensar/recordar/...) tras construir.

    Cada sentencia deja la pila como estaba (los bucles dependen de ello).
    free: primer hueco local libre del marco (para los `para`).
    """
    outer = lines.pos
    for stmt in statements:
        lines.pos = stmt.pos
        try:
            _emit_statement(lines, stmt, free)
        except RecursionError:
            line, column = (stmt.pos or (0, 0))[:2]
            raise ValueError(f"VM l{line}:c{column}: expresion demasiado "
                             "larga o anidada: dividela en varias") from None
    lines.pos = outer


def _emit_statement(lines, stmt, free):
    kind = stmt.kind
    if kind == "pensar":
        _emit_expr(lines, stmt.value)
        lines.append("TICK")
    elif kind == "excitar":
        _emit_expr(lines, stmt.value)
        _emit_expr(lines, stmt.value2)
        lines.append("EXCITE")
    elif kind == "spikes":
        _emit_expr(lines, stmt.value)
        lines.append("SPIKES")
        lines.append("PRINT")
    elif kind == "recordar":
        _emit_expr(lines, stmt.value)
        if stmt.tipo is None:
            _emit_text_op(lines, "MEM_STORE", stmt.text)
        else:
            tipo_codes = {"episodica": 0, "semantica": 1,
                          "procedimental": 2, "asociativa": 3,
                          "identidad": 4, "emocional": 5}
            if stmt.tipo not in tipo_codes:
                raise ValueError(f"tipo de engrama no valido: {stmt.tipo!r}")
            _emit_text_op(lines, "MEM_STORE", stmt.text,
                          f" {_num(float(tipo_codes[stmt.tipo]))}")
    elif kind == "recuperar":
        if stmt.value2 is None:
            _emit_text_op(lines, "MEM_RECALL", stmt.text)
        else:
            _emit_text_op(lines, "MEM_LIST", stmt.text,
                          f" {_num(stmt.value2)}")
        lines.append("PRINT")
    elif kind == "recuperar_hibrido":
        _emit_text_op(lines, "MEM_RECALL_HYBRID", stmt.text,
                      f" {_num(stmt.value2)}")
        lines.append("PRINT")
    elif kind == "replay":
        if stmt.value is None:
            lines.append("MEM_REPLAY")
        else:
            lines.append(f"MEM_REPLAY {_num(stmt.value)}")
        lines.append("POP")
    elif kind == "olvidar":
        _emit_expr(lines, stmt.value)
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
        _emit_body(lines, stmt.block, free)
        lines.append("TX_COMMIT")
    elif kind == "asignar":
        _emit_expr(lines, stmt.value)
        _emit_store(lines, stmt)
    elif kind == "asignar_indice":
        container, index = stmt.target.args
        _emit_expr(lines, container)
        _emit_expr(lines, index)
        _emit_expr(lines, stmt.value)
        lines.append("SET_INDEX")
        lines.append("POP")
    elif kind == "expresion":
        _emit_expr(lines, stmt.value)
        lines.append("POP")
    elif kind == "retorna":
        _emit_expr(lines, stmt.value)
        lines.append("RETURN")
    elif kind == "imprimir":
        for arg in stmt.args:
            _emit_expr(lines, arg)
            lines.append("PRINT")
    elif kind == "si":
        _emit_expr(lines, stmt.value)
        skip = _jump(lines, "JUMP_IF_FALSE")
        _emit_body(lines, stmt.block, free)
        if stmt.orelse:
            end = _jump(lines, "JUMP")
            _land(lines, skip)
            _emit_body(lines, stmt.orelse, free)
            _land(lines, end)
        else:
            _land(lines, skip)
    elif kind == "mientras":
        start = len(lines)
        _emit_expr(lines, stmt.value)
        end = _jump(lines, "JUMP_IF_FALSE")
        _emit_body(lines, stmt.block, free)
        lines.append(f"JUMP {start}")
        _land(lines, end)
    elif kind == "para":
        _emit_for(lines, stmt, free)
    elif kind == "para_en":
        _emit_for_each(lines, stmt, free)
    else:  # pragma: no cover - el parser solo produce estos kinds
        raise ValueError(f"VM: sentencia no soportada: {kind}")


def _finish(lines, program):
    """Cierra el programa, anade las fn tras el HALT y enlaza las llamadas.

    Convenio: el llamante apila los argumentos en orden, la fn los guarda en
    sus locales y deja siempre un valor en la pila (0 sin `retorna`).
    """
    lines.append("HALT")
    entry = {}
    for function in program.functions:
        entry[function.name] = len(lines)
        for slot in reversed(range(len(function.params))):
            lines.append(f"STORE {slot}")
        _emit_body(lines, function.body, function.n_slots)
        lines.append("PUSH_CONST 0.0")
        lines.append("RETURN")
    for pos, line in enumerate(lines):
        if line.startswith(_CALL_MARK):
            lines[pos] = f"CALL {entry[line[len(_CALL_MARK):]]}"
    return lines.text()


def soma_vm_text(soma_text: str, path=None) -> str:
    """Traduce un programa .soma a texto ensamblador de la VM. path: su
    fichero, para buscar los `import` junto a el."""
    from src.soma.parser import parse_soma

    program = parse_soma(soma_text, path)
    if program.launch.record is not None and program.launch.record < 0:
        raise ValueError(
            f"launch record negativo: {program.launch.record}")
    if program.launch.solver != "euler":
        raise ValueError(
            f"solver no soportado en VM: {program.launch.solver!r} "
            "(el tick VM es Euler)"
        )
    if program.launch.dt_ms <= 0.0:
        raise ValueError("launch dt debe ser positivo en la VM")
    neurons = program.neurons
    synapses = program.synapses
    has_body = bool(program.body)
    lines = _Code()
    if program.launch.dt_ms != 0.1:
        # Antes de crear neuronas/sinapsis: los factores de decaimiento
        # sinaptico se precomputan con el dt de la VM al crearlas.
        lines.append(f"PUSH_CONST {float(program.launch.dt_ms)!r}")
        lines.append("SET_DT")
    if program.launch.record is not None and has_body:
        # Con cuerpo no hay tick implicito que reemitir como RECORD_TICK;
        # el assembler puede usar VOLTAGE entre TICKs de 1 paso.
        raise ValueError(
            "launch record no soportado con cuerpo en la VM "
            "(sin cuerpo se emite RECORD_TICK con la traza completa)"
        )

    if program.networks:
        if not (1 <= len(neurons) <= 64):
            raise ValueError("network VM: se esperan 1..64 neuronas")
        if len(synapses) > 1:
            raise ValueError("network VM: como maximo 1 sinapsis plantilla")
        if (program.launch.record is not None
                and not (0 <= program.launch.record < len(neurons))):
            raise ValueError(
                "launch record fuera de rango para la red: "
                f"{program.launch.record}")
        syn = synapses[0] if synapses else None
        if any(n.type != NeuronType.LIF for n in neurons):
            raise ValueError(
                "network VM: solo se soportan neuronas LIF "
                "(otros tipos van por la via C con soma run)"
            )
        # Replicar la generacion de sim_run_network (misma semilla=1):
        # heterogeneidad por neurona/sinapsis con su propio RNG y
        # reparto inhibidor uniforme, para que VM y via C coincidan.
        sp_net = syn.params if syn is not None else {}
        if (float(sp_net.get("noise_sigma", 0.0)) > 0.0
                or float(sp_net.get("corr_noise_frac", 0.0)) > 0.0
                or float(sp_net.get("adapt_step", 0.0)) > 0.0):
            raise ValueError(
                "network VM: noise_sigma/corr_noise_frac/adapt_step "
                "no soportados en VM aun (usa la via C con soma run)")
        if float(sp_net.get("event_driven", 0.0)) != 0.0:
            raise ValueError(
                "network VM: event_driven no soportado en VM "
                "(usa la via C con soma run)")
        base = neurons[0].params
        het_rng = _Rng(((1 * 0x9E3779B97F4A7C15) ^ 0xA0761D6477A8D3D9) & _MASK64)
        if het_rng.state == 0:
            het_rng.state = 0x9E3779B97F4A7C15
        if "dopamine" in sp_net:
            lines.append(f"PUSH_CONST {float(sp_net['dopamine'])!r}")
            lines.append("SET_DOPAMINE")
        _emit_dynamics(lines, sp_net, network=True)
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
        # Sin sinapsis plantilla, la via C usa el defecto basic/50nS/5ms
        # de network_config_default; la VM replica ese mismo defecto.
        sp = sp_net
        syn_kind = syn.kind if syn is not None else SynapseType.BASIC
        cond_base = float(sp.get("conductance", 50.0))
        delay = float(sp.get("delay", 5.0))
        rise = float(sp.get("tau_rise", 50.0 if syn_kind in (
            SynapseType.NMDA, SynapseType.GABAB) else 0.5))
        decay = float(sp.get("tau_decay", 100.0 if syn_kind in (
            SynapseType.NMDA, SynapseType.GABAB) else 5.0))
        rev_exc = float(sp.get("reversal", -80.0 if syn_kind == SynapseType.GABAA
                               else -90.0 if syn_kind == SynapseType.GABAB
                               else 0.0))
        # Presets GABA del nucleo (sim.c): en aristas no inhibidoras fijan
        # reversal (y en GABA-B tambien los taus), ignorando lo declarado.
        if syn_kind == SynapseType.GABAA:
            rev_exc = -80.0
        elif syn_kind == SynapseType.GABAB:
            rev_exc = -90.0
            rise = 50.0
            decay = 100.0
        inh_frac = float(sp.get("inhibitory_fraction", 0.2))
        if not (0.0 <= inh_frac <= 1.0):
            raise ValueError(
                f"inhibitory_fraction fuera de [0,1]: {inh_frac!r}")
        inh_rev = float(sp.get("inhibitory_reversal", -80.0))
        inh_cond = float(sp.get("inhibitory_conductance", 50.0))
        inh_delay = float(sp.get("inhibitory_delay", 2.0))
        inh_rise = float(sp.get("inhibitory_tau_rise", 0.3))
        inh_decay = float(sp.get("inhibitory_tau_decay", 3.0))
        n_neur = len(neurons)
        n_inhib = int(math.ceil(inh_frac * n_neur))
        prob = float(sp.get(
            "connect_prob", 1.0 if n_neur <= 10 else 0.01))
        edges = _generate_edges(
            n_neur, prob, sp.get("topology", "random"),
            sp.get("topo_param", 0.0))
        for (i, j) in edges:
            cond_factor = max(
                0.05, 1.0 + (het_rng.uniform() * 2.0 - 1.0) * 0.5)
            inhib = _is_inhibitory(i, n_neur, n_inhib)
            if syn_kind == SynapseType.ELECTRICAL:
                # En el nucleo la electrica usa siempre la conductancia
                # excitadora base (sin rama inhibidora).
                cond = cond_base * cond_factor
            else:
                cond = (inh_cond if inhib else cond_base) * cond_factor
            rev = inh_rev if inhib else rev_exc
            delay_e = inh_delay if inhib else delay
            rise_e = inh_rise if inhib else rise
            decay_e = inh_decay if inhib else decay
            lines.append(f"PUSH_CONST {float(i)!r}")
            lines.append(f"PUSH_CONST {float(j)!r}")
            lines.append(f"PUSH_CONST {cond!r}")
            if syn_kind == SynapseType.ELECTRICAL:
                lines.append("NEW_SYNAPSE_GAP")
                continue
            lines.append(f"PUSH_CONST {delay_e!r}")
            if syn_kind in (SynapseType.CHEMICAL, SynapseType.NMDA,
                            SynapseType.GABAA, SynapseType.GABAB):
                lines.append(f"PUSH_CONST {rise_e!r}")
                lines.append(f"PUSH_CONST {decay_e!r}")
                lines.append(f"PUSH_CONST {rev!r}")
                if syn_kind == SynapseType.NMDA and not inhib:
                    lines.append("NEW_SYNAPSE_NMDA_REV")
                else:
                    lines.append("NEW_SYNAPSE_TAUS_REV")
            else:
                lines.append(f"PUSH_CONST {rev!r}")
                lines.append("NEW_SYNAPSE_BASIC_REV")
        if program.launch.record is not None:
            lines.append(f"PUSH_CONST {_steps(program)}.0")
            lines.append(f"PUSH_CONST {float(program.launch.record)!r}")
            lines.append("RECORD_TICK")
        elif not has_body:
            lines.append(f"PUSH_CONST {_steps(program)}.0")
            lines.append("TICK")
            for i in range(len(neurons)):
                lines.append(f"PUSH_CONST {i}.0")
                lines.append("SPIKES")
                lines.append("PRINT")
        else:
            _emit_body(lines, program.body)
        return _finish(lines, program)

    if len(neurons) == 1 and not synapses:
        if program.launch.record not in (None, 0):
            raise ValueError(
                "launch record fuera de rango para una neurona: "
                f"{program.launch.record}")
        neuron = neurons[0]
        _emit_neuron(lines, neuron, program.launch.inject_pa)
        lines.append("POP")
        if program.launch.record is not None:
            lines.append(f"PUSH_CONST {_steps(program)}.0")
            lines.append("PUSH_CONST 0.0")
            lines.append("RECORD_TICK")
        elif not has_body:
            lines.append(f"PUSH_CONST {_steps(program)}.0")
            lines.append("TICK")
            lines.append("PUSH_CONST 0.0")
            lines.append("SPIKES")
            lines.append("PRINT")
        else:
            _emit_body(lines, program.body)
        return _finish(lines, program)

    if len(neurons) >= 2 and not synapses and has_body:
        # Neuronas sueltas: las conexiones las pone el cuerpo con conectar.
        for neuron in neurons:
            _emit_neuron(lines, neuron, program.launch.inject_pa)
            lines.append("POP")
        _emit_body(lines, program.body)
        return _finish(lines, program)

    if len(neurons) == 2 and len(synapses) == 1:
        if program.launch.record not in (None, 0, 1):
            raise ValueError(
                "launch record fuera de rango para un par: "
                f"{program.launch.record}")
        syn = synapses[0]
        sp = syn.params
        if "dopamine" in sp:
            lines.append(f"PUSH_CONST {float(sp['dopamine'])!r}")
            lines.append("SET_DOPAMINE")
        _emit_dynamics(lines, sp, network=False)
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
            rise_e = float(sp.get("tau_rise", rise_d))
            decay_e = float(sp.get("tau_decay", decay_d))
            if syn.kind == SynapseType.GABAB:
                # Preset del nucleo: taus lentos fijos (ver sim_run_pair).
                rise_e = 50.0
                decay_e = 100.0
            lines.append(f"PUSH_CONST {delay!r}")
            lines.append(f"PUSH_CONST {rise_e!r}")
            lines.append(f"PUSH_CONST {decay_e!r}")
            lines.append(f"PUSH_CONST {rev_d!r}")
            if syn.kind == SynapseType.NMDA:
                lines.append("NEW_SYNAPSE_NMDA_REV")
            else:
                lines.append("NEW_SYNAPSE_TAUS_REV")
        if program.launch.record is not None:
            lines.append(f"PUSH_CONST {_steps(program)}.0")
            lines.append(f"PUSH_CONST {float(program.launch.record)!r}")
            lines.append("RECORD_TICK")
        elif not has_body:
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
        return _finish(lines, program)

    raise ValueError(
        "programa no soportado por el compilador VM: se espera "
        "1 neurona LIF, un par con sinapsis chemical, una network o "
        "varias neuronas con cuerpo"
    )
