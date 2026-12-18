# -*- coding: utf-8 -*-

# Parser recursivo descendente para el lenguaje Soma.

from __future__ import annotations

import math

from src.soma.ast_nodes import Program, Neuron, Synapse, Network, Launch, NeuronType, SynapseType, BodyStatement, Expr, Function


class Token:
    def __init__(self, type_: str, value: object, line: int, column: int):
        self.type = type_
        self.value = value
        self.line = line
        self.column = column

    def __repr__(self):
        return f"Token({self.type}, {self.value!r}, l{self.line}:c{self.column})"


class SyntaxError(Exception):
    def __init__(self, message: str, line: int, column: int, file=None):
        self.message = message
        self.line = line
        self.column = column
        self.file = file  # modulo importado donde esta, o None
        where = f"{file} " if file else ""
        super().__init__(
            f"Sintaxis error {where}l{line}:c{column}: {message}")


class _Imports:
    """Estado de los `import` de un programa: donde buscar, que modulos ya
    se cargaron (cada uno una vez) y cuales se estan cargando (ciclos)."""

    def __init__(self, base_dir):
        from pathlib import Path
        self.dirs = [Path(base_dir),
                     Path(__file__).resolve().parents[2] / "lib"]
        self.done = set()
        self.loading = []


class Parser:
    def __init__(self, tokens: list[Token], imports=None, module=None):
        self.tokens = tokens
        self._imports = imports or _Imports(".")
        self._module = module   # nombre del fichero si es un modulo
        self.pos = 0
        self.len = len(tokens)
        self._neuron_count = 0
        self._variables = set()  # globales asignadas hasta este punto
        self._functions = {}     # nombre -> Function
        self._pending_fns = []   # (Function, posicion de su '{')
        self._user_calls = []    # (Expr, token) a validar al final
        # Estado de la `fn` que se esta leyendo (None en el nivel superior):
        self._locals = None      # nombre -> hueco
        self._assigned = set()   # locales asignadas con seguridad aqui
        self._for_depth = 0
        self._max_for_depth = 0
        self._tx_depth = 0
        self._n_decl = 0  # persona/herramienta ya puestas al principio

    def _peek(self):
        if self.pos < self.len:
            return self.tokens[self.pos]
        return None

    def _peek_at(self, offset):
        idx = self.pos + offset
        if 0 <= idx < self.len:
            return self.tokens[idx]
        return None

    def _consume(self, token_type=None):
        if self.pos >= self.len:
            raise SyntaxError("Se alcanzó el final inesperado del input", 0, 0)
        tok = self.tokens[self.pos]
        if token_type and tok.type != token_type:
            raise SyntaxError(
                f"Se esperaba {token_type}, got {tok.type}",
                tok.line, tok.column,
            )
        self.pos += 1
        return tok

    def _expect(self, token_type, message=None):
        tok = self._peek()
        if tok is None or tok.type != token_type:
            # Al final del fichero, la posicion del ultimo token.
            at = tok or (self.tokens[-1] if self.tokens else Token("", "", 0, 0))
            raise SyntaxError(message or f"Se esperaba {token_type}",
                              at.line, at.column)
        self.pos += 1
        return tok

    def _expect_ident(self):
        tok = self._expect("IDENT")
        return tok.value

    def _expect_number(self):
        tok = self._expect("NUMBER")
        return float(tok.value)

    BODY_KEYWORDS = {
        "pensar", "excitar", "spikes", "recordar", "recuperar", "olvidar",
        "consolidar", "guardar", "cargar", "abrir_sesion", "cerrar_sesion",
        "en_transaccion", "ejecutar", "recuperar_hibrido", "replay",
        "var", "si", "mientras", "para", "imprimir", "retorna",
    }

    # Funciones utilizables en expresiones: nombre -> numero de argumentos
    # (o (minimo, maximo)).
    FUNCTIONS = {
        "spikes": 1, "voltaje": 1, "leer_entrada": 0,
        "sin": 1, "cos": 1, "sqrt": 1, "exp": 1, "log": 1, "abs": 1,
        "min": 2, "max": 2,
        "leer_texto": 0, "hay_entrada": 0,
        "texto": 1, "numero": 1, "es_numero": 1,
        "longitud": 1, "contiene": 2, "minusculas": 1,
        "agregar": 2, "quitar": 2, "claves": 1, "ordenar": 1, "copiar": 1,
        "obtener": 3, "unir": 2, "dividir": (1, 2), "trozo": (2, 3),
        "azar": 0, "semilla": 1, "conectar": (3, 4), "conexion": 2,
        "peso": 1, "fijar_peso": 2, "aprender_con_recompensa": 1,
        "recompensar": 1, "neuronas": 0, "conexiones": 0,
        "crear_neurona": (0, 1), "desconectar": 1, "podar": 1, "brotar": 4,
        "plasticidad": 1, "fijar_plasticidad": 2, "calibrar": 1,
        "aprender_caso": (4, 5), "parecido": (2, 2),
        "escuchar": (0, 1), "decir": (1, 2), "persona": 1,
        "interlocutor": (0, 1), "recuerdos": (1, 2), "quien_dijo": 1,
        "cuando": 1, "usar": (1, 2),
        "recuperar": 1, "recuperar_texto": 1, "recuperar_similar": 1,
    }

    # Nombres que no pueden ser variables. Las funciones si pueden (`texto`,
    # `numero`...): una llamada se distingue por el parentesis.
    RESERVED = BODY_KEYWORDS | {
        "sino", "en", "con", "como", "saliencia", "limite", "rango",
        "y", "o", "no", "verdadero", "falso", "fn", "nulo",
    }

    # Anotaciones de parametro admitidas: documentan la intencion y no se
    # comprueban (el tipado es dinamico).
    PARAM_TYPES = {"entero", "decimal", "booleano", "texto", "lista",
                   "diccionario"}

    MAX_LOCALS = 32  # VM_LOCALS_PER_FRAME

    # Lista de keywords para neuronas
    NEURON_KEYWORDS = {"neuron", "LIF", "Izhikevich", "AdEx", "HH", "Multi"}
    SYNAPSE_KEYWORDS = {"synapse"}
    NETWORK_KEYWORDS = {"network"}
    LAUNCH_KEYWORDS = {"launch"}

    def parse(self) -> Program:
        """Parsea todo el programa y retorna un objeto Program."""
        program = Program()
        
        while self.pos < self.len:
            tok = self._peek()
            
            if self._module is not None and (
                    (tok.type == "KEYWORD" and tok.value in
                     self.NEURON_KEYWORDS | self.SYNAPSE_KEYWORDS
                     | self.NETWORK_KEYWORDS | self.LAUNCH_KEYWORDS)
                    or ((self._at_word("persona") or self._at_word(
                        "herramienta")) and self._peek_at(1) is not None
                        and self._peek_at(1).type in ("LBRACE", "IDENT"))):
                raise SyntaxError(
                    f"{tok.value}: solo en el programa principal, no en un "
                    "modulo", tok.line, tok.column)

            if self._at_word("import"):
                self._parse_import(program)

            # Chequear palabra clave neuron
            elif tok.type == "KEYWORD" and tok.value in self.NEURON_KEYWORDS:
                # Consumir el keyword NEURON/LIF/Izhikevich
                self._consume("KEYWORD")
                neuron = self._parse_neuron()
                program.neurons.append(neuron)
            
            # Chequear palabra clave sinapsis
            elif tok.type == "KEYWORD" and tok.value in self.SYNAPSE_KEYWORDS:
                self._consume("KEYWORD")
                synapse = self._parse_synapse()
                program.synapses.append(synapse)

            # Chequear palabra clave network
            elif tok.type == "KEYWORD" and tok.value in self.NETWORK_KEYWORDS:
                self._consume("KEYWORD")
                network = self._parse_network()
                program.networks.append(network)
            
            # Chequear palabra clave launch
            elif tok.type == "KEYWORD" and tok.value in self.LAUNCH_KEYWORDS:
                # Consumir el keyword LAUNCH
                self._consume("KEYWORD")
                launch = self._parse_launch()
                program.launch = launch
            
            elif self._at_word("fn"):
                self._parse_function_header()

            elif (self._at_word("persona") and self._peek_at(1) is not None
                  and self._peek_at(1).type == "LBRACE"):
                if program.persona is not None:
                    raise SyntaxError("solo puede haber un bloque persona",
                                      tok.line, tok.column)
                program.persona = self._parse_persona(program)

            elif (self._at_word("herramienta") and self._peek_at(1) is not None
                  and self._peek_at(1).type == "IDENT"):
                self._parse_tool(program)

            # Sentencia del cuerpo (pensar/recordar/...) tras las declaraciones
            elif self._at_body_statement():
                program.body.append(self._parse_body_statement())

            # Saltarlo en silencio convertiria una errata en otro programa
            # (p. ej. `mientra c { ... }` ejecutaria el bloque una vez).
            else:
                self._reject_reserved_assignment()
                raise SyntaxError(
                    f"sentencia o declaracion desconocida: {tok.value}",
                    tok.line, tok.column)

        # Los cuerpos de las fn se leen al final, con todas las globales y
        # funciones ya conocidas: el orden de declaracion no importa.
        for function, pos in self._pending_fns:
            self._parse_function_body(function, pos)
        self._resolve_user_calls()
        program.functions = list(self._functions.values())
        return program

    # ------------------------------------------------------------------
    # Parsing de neurona: formato NEURON tipo { params }
    # ------------------------------------------------------------------

    # Unidades esperadas por parametro (analisis dimensional en compilacion).
    EXPECTED_UNITS = {
        "tau_m": "ms", "v_rest": "mV", "v_thresh": "mV", "v_reset": "mV",
        "r_m": "MOhm", "i_ext": "pA", "conductance": "nS",
        "reversal": "mV", "delay": "ms", "tau_rise": "ms", "tau_decay": "ms",
        "inhibitory_fraction": None, "inhibitory_reversal": "mV",
        "inhibitory_conductance": "nS", "inhibitory_delay": "ms",
        "inhibitory_tau_rise": "ms", "inhibitory_tau_decay": "ms",
        "delta_t": "ms", "tau_w": "ms", "a": "nS", "b": "pA",
        "tau_d": "ms", "r_d": "MOhm", "g_c": "nS", "i_dend": "pA",
        "duration": "ms", "dt": "ms", "inject": "pA",
    }

    def _consume_unit_checked(self, var_name, tok):
        expected = self.EXPECTED_UNITS.get(var_name)
        if self._peek() and self._peek().type == "UNIT":
            unit_tok = self._consume("UNIT")
            if expected is not None and unit_tok.value != expected:
                raise SyntaxError(
                    f"unidad invalida para {var_name}: se esperaba "
                    f"{expected}, recibido {unit_tok.value}",
                    unit_tok.line, unit_tok.column,
                )

    def _parse_neuron(self) -> Neuron:
        """Parsea NEURON LIF { tau_m: 20ms, v_rest: -70mV, ... }"""
        # Ya consumimos NEURON (o LIF) en el caller; el próximo token es el tipo.
        # Formato: NEURON LIF { tau_m: 20ms, v_rest: -70mV, v_thresh: -55mV,
        #             v_reset: -75mV, r_m: 10MOhm, i_ext: 250pA }
        
        # Consumir el tipo (LIF o Izhikevich)
        explicit_type = None
        tipo_tok = self._peek()
        if tipo_tok.type == "KEYWORD" and tipo_tok.value in (
                "LIF", "Izhikevich", "AdEx", "HH", "Multi"):
            explicit_type = tipo_tok.value
            self._consume("KEYWORD")
        # Si no hay tipo explícito, defaults a LIF (lo manejaremos después)
        
        # Ahora el siguiente token debería ser LBRACE
        self._consume("LBRACE")
        
        # Parsear parámetros dentro de las llaves
        params = {}
        while self._peek() and self._peek().type != "RBRACE":
            tok = self._peek()
            
            # Parámetros con formato KEYWORD: NUMBER UNIT
            if tok.type == "KEYWORD" and tok.value in (
                "tau_m", "v_rest", "v_thresh", "v_reset", "r_m", "i_ext",
                "conductance", "reversal", "delay", "tau_rise", "tau_decay"
            ):
                var_name = tok.value
                self._consume("KEYWORD")
                # Esperar dos puntos
                if self._peek() and self._peek().type == "COLON":
                    self._consume("COLON")
                    # Valor numérico con unit opcional
                    if self._peek() and self._peek().type == "NUMBER":
                        val = float(self._consume("NUMBER").value)
                        self._consume_unit_checked(var_name, tok)
                        params[var_name] = val
                    else:
                        # Si no hay número, el parámetro toma un default interno
                        pass
                else:
                    raise SyntaxError(
                        "Se esperaba dos puntos después del nombre de la variable",
                        tok.line, tok.column,
                    )
            # Parámetro IDENT con valor (p. ej. Izhikevich: a: 0.02, c: -65)
            # o flag booleano sin valor si no sigue un ':'.
            elif tok.type == "IDENT":
                var_name = tok.value
                self._consume("IDENT")
                nxt = self._peek()
                if nxt is not None and nxt.type == "COLON":
                    self._consume("COLON")
                    if self._peek() and self._peek().type == "NUMBER":
                        val = float(self._consume("NUMBER").value)
                        self._consume_unit_checked(var_name, tok)
                        params[var_name] = val
                    else:
                        params[var_name] = True
                else:
                    params[var_name] = True
            else:
                # Saltar token inesperado dentro de las llaves
                self._consume()
        
        # Consumir RBRACE
        self._consume("RBRACE")
        
        # Determinar tipo de neurona: el explícito manda; si no, heurística.
        _explicit_map = {
            "Izhikevich": NeuronType.IZHIKEVICH,
            "LIF": NeuronType.LIF,
            "AdEx": NeuronType.ADEX,
            "HH": NeuronType.HH,
            "Multi": NeuronType.MULTI2,
        }
        if explicit_type in _explicit_map:
            ntype = _explicit_map[explicit_type]
        elif "tau_m" not in params and "a" in params:
            ntype = NeuronType.IZHIKEVICH
        else:
            ntype = NeuronType.LIF

        # Nombre único por orden de declaración: neuron0, neuron1, ...
        name = f"neuron{self._neuron_count}"
        self._neuron_count += 1

        return Neuron(name=name, type=ntype, params=params)

    # ------------------------------------------------------------------
    # Parsing de sinapsis: formato SYNAPSE { params }
    # ------------------------------------------------------------------

    def _parse_synapse(self) -> Synapse:
        """Parsea SYNAPSE { conductance: 50nS, reversal: 0mV, delay: 5ms }"""
        # El keyword SYNAPSE ya fue consumido en parse().
        # Formato: SYNAPSE [basic|chemical] { params }
        kind = SynapseType.BASIC
        tok = self._peek()
        _kind_by_name = {
            "basic": SynapseType.BASIC,
            "chemical": SynapseType.CHEMICAL,
            "nmda": SynapseType.NMDA,
            "gabaa": SynapseType.GABAA,
            "gabab": SynapseType.GABAB,
            "electrical": SynapseType.ELECTRICAL,
        }
        if tok.type == "IDENT" and tok.value in _kind_by_name:
            kind = _kind_by_name[tok.value]
            self._consume("IDENT")
            tok = self._peek()

        if tok is not None and tok.type == "LBRACE":
            self._consume("LBRACE")
            # Parámetros dentro de llaves
            params = {}
            while self._peek() and self._peek().type != "RBRACE":
                tok = self._peek()
                if tok.type == "KEYWORD" and tok.value in (
                    "conductance", "reversal", "delay", "tau_rise", "tau_decay",
                    "inhibitory_fraction", "inhibitory_reversal",
                    "inhibitory_conductance", "inhibitory_delay",
                    "inhibitory_tau_rise", "inhibitory_tau_decay",
                ):
                    var_name = tok.value
                    self._consume("KEYWORD")
                    if self._peek() and self._peek().type == "COLON":
                        self._consume("COLON")
                        if self._peek() and self._peek().type == "NUMBER":
                            val = float(self._consume("NUMBER").value)
                            self._consume_unit_checked(var_name, tok)
                            params[var_name] = val
                        else:
                            params[var_name] = val
                    else:
                        raise SyntaxError("Se esperaba dos puntos después del nombre de la variable", tok.line, tok.column)
                elif tok.type == "IDENT":
                    var_name = tok.value
                    self._consume("IDENT")
                    nxt = self._peek()
                    nxt2 = self._peek_at(1)
                    if (nxt is not None and nxt.type == "COLON"
                            and nxt2 is not None and nxt2.type == "IDENT"):
                        # Parametro cadena: plasticity: triplet, topology: spatial
                        self._consume("COLON")
                        params[var_name] = self._consume("IDENT").value
                    elif nxt is not None and nxt.type == "COLON":
                        self._consume("COLON")
                        if self._peek() and self._peek().type == "NUMBER":
                            val = float(self._consume("NUMBER").value)
                            self._consume_unit_checked(var_name, tok)
                            params[var_name] = val
                        else:
                            params[var_name] = True
                    else:
                        params[var_name] = True
                else:
                    self._consume()
            self._consume("RBRACE")
            # pre/post se resuelven por orden de declaracion en el codegen.
            return Synapse(kind=kind, pre_neuron="pre", post_neuron="post", params=params)
        else:
            tok = self._peek()
            line = tok.line if tok else 0
            col = tok.column if tok else 0
            raise SyntaxError("Se esperaba '{' en la definicion de synapse", line, col)

    # ------------------------------------------------------------------
    # Parsing de network
    # ------------------------------------------------------------------

    def _parse_network(self) -> Network:
        # Consumir NETWORK keyword (ya fue consumido en parse)
        name_tok = self._peek()
        if name_tok and name_tok.type == "IDENT":
            name = self._consume("IDENT").value
        else:
            name = "default_network"
        self._consume("LBRACE")
        neurons = []
        synapses = []
        while self._peek() and self._peek().type != "RBRACE":
            tok = self._peek()
            if tok.type == "IDENT":
                neurons.append(tok.value)
                self._consume("IDENT")
            elif tok.type == "KEYWORD" and tok.value == "synapse":
                syn = self._parse_synapse()
                synapses.append(syn)
            else:
                self._consume()
        self._consume("RBRACE")
        return Network(name=name, neurons=neurons, synapses=synapses)

    # ------------------------------------------------------------------
    # Parsing de launch
    # ------------------------------------------------------------------

    def _parse_import(self, program):
        """import nombre: lee nombre.soma (junto al programa o en lib/ de
        Soma) y lo pone en este punto. Sus funciones y variables globales
        son las del programa (un solo espacio de nombres) y sus sentencias
        se ejecutan aqui. Cada modulo se carga una vez."""
        from pathlib import Path
        from src.soma.lexer import tokenize
        start = self._consume("IDENT")
        name_tok = self._expect("IDENT", "se esperaba el nombre del modulo")
        name = name_tok.value
        if self._at_word("como"):
            tok = self._peek()
            raise SyntaxError("import ... como: aun no (falta el acceso con "
                              "punto); usa import " + name,
                              tok.line, tok.column)
        if name in self._imports.loading:
            raise SyntaxError(
                "import circular: " + " -> ".join(
                    self._imports.loading + [name]),
                name_tok.line, name_tok.column)
        if name in self._imports.done:
            return
        path = next((d / f"{name}.soma" for d in self._imports.dirs
                     if (d / f"{name}.soma").is_file()), None)
        if path is None:
            raise SyntaxError(
                f"no se encuentra el modulo {name} ({name}.soma junto al "
                "programa o en lib/ de Soma)", start.line, start.column)
        fname = path.name
        tokens, _, _ = tokenize(path.read_text(encoding="utf-8"))
        sub = Parser(tokens, self._imports, fname)
        # Un solo espacio de nombres: globales y funciones compartidas.
        sub._variables = self._variables
        sub._functions = self._functions
        before = set(self._functions)
        self._imports.loading.append(name)
        try:
            module = sub.parse()
        except SyntaxError as exc:
            if exc.file is not None:
                raise
            raise SyntaxError(exc.message, exc.line, exc.column,
                              fname) from None
        except RecursionError:
            raise SyntaxError("modulo demasiado anidado", 0, 0,
                              fname) from None
        finally:
            self._imports.loading.pop()
        self._imports.done.add(name)
        own = [f for n, f in self._functions.items() if n not in before]
        _tag_positions(module.body, fname)
        for function in own:
            _tag_positions(function.body, fname)
        program.body.extend(module.body)

    # Campos de persona con tipo fijo (los demas son libres: texto o numero).
    PERSONA_TEXTS = {"nombre", "voz", "estilo"}
    PERSONA_NUMBERS = {"velocidad": (80, 450), "tono": (0, 100)}

    def _parse_persona(self, program):
        """persona { nombre: "Ada", voz: "es+f3", velocidad: 150, ... }

        Cada campo es `clave: valor` (texto o numero, comas opcionales). Se
        compila como la primera sentencia del cuerpo: la nativa interna
        `_persona` con un diccionario, que fija la voz de decir y lo que
        devuelve persona(clave)."""
        start = self._consume("IDENT")
        self._expect("LBRACE", "se esperaba '{' tras persona")
        fields = {}
        pairs = []
        while self._peek() is not None and self._peek().type != "RBRACE":
            key_tok = self._peek()
            if key_tok.type not in ("IDENT", "KEYWORD"):
                raise SyntaxError(
                    f"se esperaba el nombre de un campo de persona, "
                    f"recibido {key_tok.value}", key_tok.line,
                    key_tok.column)
            self._consume()
            key = key_tok.value
            if key in fields:
                raise SyntaxError(f"campo de persona repetido: {key}",
                                  key_tok.line, key_tok.column)
            self._expect("COLON", f"se esperaba ':' tras {key}")
            val_tok = self._peek()
            if val_tok is not None and val_tok.type == "NUMBER":
                value = float(self._consume("NUMBER").value)
            elif val_tok is not None and (
                    val_tok.type == "STRING" or (val_tok.type == "UNKNOWN"
                                                 and val_tok.value == '"')):
                value = self._parse_string_value()
            else:
                at = val_tok or key_tok
                raise SyntaxError(
                    f"persona: {key} necesita un texto o un numero",
                    at.line, at.column)
            if key in self.PERSONA_TEXTS and not isinstance(value, str):
                raise SyntaxError(f"persona: {key} debe ser un texto",
                                  val_tok.line, val_tok.column)
            if key in self.PERSONA_NUMBERS:
                lo, hi = self.PERSONA_NUMBERS[key]
                if isinstance(value, str) or not lo <= value <= hi:
                    raise SyntaxError(
                        f"persona: {key} debe ser un numero de {lo} a {hi}",
                        val_tok.line, val_tok.column)
            fields[key] = value
            at = (val_tok.line, val_tok.column)
            pairs += [Expr("texto", text=key, pos=at),
                      Expr("texto", text=value, pos=at)
                      if isinstance(value, str) else value]
            if self._peek() is not None and self._peek().type == "COMMA":
                self._consume("COMMA")
        self._expect("RBRACE", "falta '}' al final de persona")
        at = (start.line, start.column)
        self._declare(program, "_persona",
                      [Expr("diccionario", pairs, pos=at)], at)
        return fields

    def _declare(self, program, native, args, at):
        """Pone la declaracion (llamada a una nativa interna) al principio
        del cuerpo, tras las anteriores: rige desde el principio."""
        program.body.insert(self._n_decl, BodyStatement(
            kind="expresion", pos=at,
            value=Expr("llamada", args, name=native, pos=at)))
        self._n_decl += 1

    TOOL_PERMISOS = ("libre", "confirmar")

    def _parse_tool(self, program):
        """herramienta nombre { cmd: "date +%H:%M", permiso: "libre",
        tiempo: 10 }

        cmd: programa y argumentos fijos, separados por espacios (no pasa
        por un shell). permiso: "confirmar" (por defecto: pregunta antes en
        la terminal) o "libre". tiempo: segundos, de 0.1 a 600 (10)."""
        start = self._consume("IDENT")
        name_tok = self._consume("IDENT")
        name = name_tok.value
        if name in program.herramientas:
            raise SyntaxError(f"herramienta repetida: {name}",
                              name_tok.line, name_tok.column)
        self._expect("LBRACE", f"se esperaba '{{' tras herramienta {name}")
        fields = {}
        while self._peek() is not None and self._peek().type != "RBRACE":
            key_tok = self._peek()
            if key_tok.type not in ("IDENT", "KEYWORD") or key_tok.value \
                    not in ("cmd", "permiso", "tiempo", "descripcion"):
                raise SyntaxError(
                    f"campo de herramienta desconocido: {key_tok.value} "
                    "(cmd, permiso, tiempo, descripcion)",
                    key_tok.line, key_tok.column)
            self._consume()
            key = key_tok.value
            if key in fields:
                raise SyntaxError(f"campo de herramienta repetido: {key}",
                                  key_tok.line, key_tok.column)
            self._expect("COLON", f"se esperaba ':' tras {key}")
            val_tok = self._peek()
            if key == "tiempo":
                if val_tok is None or val_tok.type != "NUMBER":
                    at = val_tok or key_tok
                    raise SyntaxError("tiempo debe ser un numero de segundos",
                                      at.line, at.column)
                value = float(self._consume("NUMBER").value)
                if self._peek() is not None and self._peek().type == "UNIT":
                    self._consume("UNIT")
                if not 0.1 <= value <= 600:
                    raise SyntaxError("tiempo va de 0.1 a 600 segundos",
                                      val_tok.line, val_tok.column)
            else:
                value = self._parse_string_value()
            fields[key] = value
            if self._peek() is not None and self._peek().type == "COMMA":
                self._consume("COMMA")
        end = self._expect("RBRACE", f"falta '}}' al final de herramienta {name}")
        if not fields.get("cmd", "").split():
            raise SyntaxError(f"herramienta {name}: falta cmd",
                              end.line, end.column)
        fields.setdefault("permiso", "confirmar")
        if fields["permiso"] not in self.TOOL_PERMISOS:
            raise SyntaxError(
                f"herramienta {name}: permiso es \"libre\" o \"confirmar\"",
                start.line, start.column)
        fields.setdefault("tiempo", 10.0)
        program.herramientas[name] = fields
        at = (start.line, start.column)
        pairs = []
        for key in ("cmd", "permiso", "tiempo", "descripcion"):
            if key not in fields:
                continue
            value = fields[key]
            pairs += [Expr("texto", text=key, pos=at),
                      Expr("texto", text=value, pos=at)
                      if isinstance(value, str) else value]
        self._declare(program, "_herramienta",
                      [Expr("texto", text=name, pos=at),
                       Expr("diccionario", pairs, pos=at)], at)

    def _parse_launch(self) -> Launch:
        """Parsea LAUNCH { duration 100 dt 0.1 solver euler mode spikes inject 250pA }"""
        self._expect("LBRACE")
        duration = 100.0
        dt = 0.1
        solver = "euler"
        mode = "full"
        inject = None
        record = None
        positional = []

        while self._peek() and self._peek().type != "RBRACE":
            tok = self._peek()
            if tok.type == "KEYWORD" and tok.value in ("duration", "dt", "inject"):
                key = tok.value
                self._consume("KEYWORD")
                if self._peek() and self._peek().type == "COLON":
                    self._consume("COLON")
                val = self._expect_number()
                self._consume_unit_checked(key, tok)
                if key == "duration":
                    duration = val
                elif key == "dt":
                    dt = val
                else:
                    inject = val
            elif tok.type == "KEYWORD" and tok.value in ("solver", "mode"):
                key = tok.value
                self._consume("KEYWORD")
                if self._peek() and self._peek().type == "COLON":
                    self._consume("COLON")
                val_tok = self._expect("IDENT")
                if key == "solver":
                    solver = val_tok.value
                else:
                    mode = val_tok.value
            elif tok.type == "KEYWORD" and tok.value == "record":
                self._consume("KEYWORD")
                if self._peek() and self._peek().type == "COLON":
                    self._consume("COLON")
                record = int(self._expect_number())
            elif tok.type == "NUMBER":
                # Forma posicional heredada: LAUNCH { 100 0.1 }
                positional.append(float(self._consume("NUMBER").value))
                if self._peek() and self._peek().type == "UNIT":
                    self._consume("UNIT")
            else:
                self._consume()

        if positional:
            duration = positional[0]
            if len(positional) > 1:
                dt = positional[1]

        self._expect("RBRACE")
        return Launch(duration_ms=duration, dt_ms=dt, solver=solver,
                      mode=mode, inject_pa=inject, record=record)


    # ------------------------------------------------------------------
    # Sentencias del cuerpo: pensar/recordar/recuperar/... (ver TESIS §4.5)
    # ------------------------------------------------------------------

    ESCAPES = {"n": "\n", "t": "\t", '"': '"', "\\": "\\"}

    def _parse_string_value(self):
        tok = self._peek()
        if tok is not None and tok.type == "UNKNOWN" and tok.value == '"':
            raise SyntaxError("texto sin cerrar: falta la comilla final",
                              tok.line, tok.column)
        tok = self._expect("STRING", "se esperaba un texto entre comillas")
        raw = tok.value[1:-1]
        out = []
        i = 0
        while i < len(raw):
            if raw[i] == "\\":
                code = raw[i + 1]
                if code not in self.ESCAPES:
                    raise SyntaxError(
                        f"escape no valido en el texto: \\{code} "
                        "(para una barra escribe \\\\)",
                        tok.line, tok.column + 1 + i)
                out.append(self.ESCAPES[code])
                i += 2
            else:
                out.append(raw[i])
                i += 1
        return "".join(out)

    def _parse_text_expr(self):
        """Expresion usada como texto: str si es constante, Expr si no."""
        at = self._position()
        expr = self._parse_expr()
        if isinstance(expr, float):
            raise SyntaxError("se esperaba un texto, recibido un numero",
                              *(at or (0, 0)))
        return expr.text if expr.op == "texto" else expr

    def _parse_number_value(self):
        val = self._expect_number()
        if self._peek() and self._peek().type == "UNIT":
            self._consume("UNIT")
        return val

    def _position(self):
        tok = self._peek()
        return (tok.line, tok.column) if tok is not None else None

    def _at_word(self, word):
        tok = self._peek()
        return tok is not None and tok.type == "IDENT" and tok.value == word

    def _at_op(self, *ops):
        tok = self._peek()
        return tok is not None and tok.type == "OP" and tok.value in ops

    def _at_negative_number(self):
        # El lexer pega el signo al numero: en `x -1` y `x-1` llega un solo
        # NUMBER negativo, que tras un operando es una resta.
        tok = self._peek()
        return (tok is not None and tok.type == "NUMBER"
                and math.copysign(1.0, tok.value) < 0)

    def _take_minus(self):
        """Consume un '-' suelto o el signo pegado al numero siguiente."""
        if self._at_op("-"):
            self._consume("OP")
            return True
        if self._at_negative_number():
            tok = self._peek()
            self.tokens[self.pos] = Token(
                "NUMBER", -tok.value, tok.line, tok.column + 1)
            return True
        return False

    # Expresiones (TESIS, apendice A), de menor a mayor precedencia. Las
    # constantes se devuelven como float y el resto como Expr.

    def _parse_expr(self):
        left = self._parse_and()
        while self._at_word("o"):
            at = self._position()
            self._consume("IDENT")
            left = Expr("o", [left, self._parse_and()], pos=at)
        return left

    def _parse_and(self):
        left = self._parse_equality()
        while self._at_word("y"):
            at = self._position()
            self._consume("IDENT")
            left = Expr("y", [left, self._parse_equality()], pos=at)
        return left

    def _parse_equality(self):
        left = self._parse_comparison()
        while self._at_op("==", "!="):
            at = self._position()
            op = self._consume("OP").value
            left = Expr(op, [left, self._parse_comparison()], pos=at)
        return left

    def _parse_comparison(self):
        left = self._parse_sum()
        while self._at_op("<", "<=", ">", ">="):
            at = self._position()
            op = self._consume("OP").value
            left = Expr(op, [left, self._parse_sum()], pos=at)
        return left

    def _parse_sum(self):
        left = self._parse_product()
        while True:
            at = self._position()
            if self._at_op("+"):
                self._consume("OP")
                op = "+"
            elif self._take_minus():
                op = "-"
            else:
                return left
            left = Expr(op, [left, self._parse_product()], pos=at)

    def _parse_product(self):
        left = self._parse_unary()
        while self._at_op("*", "/", "%"):
            at = self._position()
            op = self._consume("OP").value
            left = Expr(op, [left, self._parse_unary()], pos=at)
        return left

    def _parse_unary(self):
        at = self._position()
        if self._take_minus():
            arg = self._parse_unary()
            return -arg if isinstance(arg, float) else Expr("neg", [arg], pos=at)
        if self._at_word("no"):
            self._consume("IDENT")
            return Expr("no", [self._parse_unary()], pos=at)
        base = self._parse_primary()
        if self._at_op("**"):
            at = self._position()
            self._consume("OP")
            return Expr("**", [base, self._parse_unary()], pos=at)
        return base

    def _parse_primary(self):
        expr = self._parse_atom()
        # El corchete va en la misma linea que lo que indexa: los saltos no
        # son tokens, y en una lista [a\n [b]] es que falta una coma.
        while (self._peek() is not None and self._peek().type == "LBRACKET"
               and self._peek().line == self.tokens[self.pos - 1].line):
            at = self._position()
            self._consume("LBRACKET")
            index = self._parse_expr()
            self._expect_closing("RBRACKET", "]", at)
            expr = Expr("indice", [expr, index], pos=at)
        return expr

    def _expect_closing(self, token_type, char, opened):
        if self._peek() is None:
            raise SyntaxError(f"falta '{char}' para cerrar", *opened)
        self._expect(token_type, f"se esperaba '{char}' o ','")

    def _parse_items(self, closing, char, parse_item):
        """Elementos entre comas hasta el cierre; se admite una coma final."""
        opened = self._position()
        self._consume()
        items = []
        while self._peek() is not None and self._peek().type != closing:
            items.extend(parse_item())
            if self._peek() is None or self._peek().type != "COMMA":
                break
            self._consume("COMMA")
        self._expect_closing(closing, char, opened)
        return items

    def _parse_pair(self):
        key = self._parse_expr()
        self._expect("COLON", "se esperaba ':' tras la clave del diccionario")
        return [key, self._parse_expr()]

    def _parse_atom(self):
        tok = self._peek()
        if tok is None:
            last = self.tokens[-1]
            raise SyntaxError("se esperaba una expresion",
                              last.line, last.column)
        if tok.type == "NUMBER":
            return self._parse_number_value()
        if tok.type == "STRING" or (tok.type == "UNKNOWN"
                                    and tok.value == '"'):
            return Expr("texto", text=self._parse_string_value(),
                        pos=(tok.line, tok.column))
        at = (tok.line, tok.column)
        if tok.type == "LBRACKET":
            return Expr("lista", self._parse_items(
                "RBRACKET", "]", lambda: [self._parse_expr()]), pos=at)
        if tok.type == "LBRACE":
            return Expr("diccionario", self._parse_items(
                "RBRACE", "}", self._parse_pair), pos=at)
        if tok.type == "LPAREN":
            self._consume("LPAREN")
            inner = self._parse_expr()
            self._expect("RPAREN", "se esperaba ')'")
            return inner
        if tok.type != "IDENT":
            raise SyntaxError(
                f"se esperaba una expresion, recibido {tok.value}",
                tok.line, tok.column)
        self._consume("IDENT")
        name = tok.value
        if name in ("verdadero", "falso"):
            return 1.0 if name == "verdadero" else 0.0
        nxt = self._peek()
        if nxt is not None and nxt.type == "LPAREN":
            return self._parse_call(tok)
        if name in self.RESERVED:
            raise SyntaxError(f"se esperaba una expresion, recibido {name}",
                              tok.line, tok.column)
        if self._locals is not None and name in self._locals:
            if name not in self._assigned:
                raise SyntaxError(
                    f"la variable local {name} puede no tener valor aqui "
                    "(dentro de fn, asignar una variable la hace local)",
                    tok.line, tok.column)
            return Expr("local", name=name, slot=self._locals[name],
                        pos=at)
        if name not in self._variables:
            raise SyntaxError(f"variable no definida: {name}",
                              tok.line, tok.column)
        return Expr("var", name=name, pos=at)

    def _parse_call(self, tok):
        name = tok.value
        at = (tok.line, tok.column)
        if name in self.RESERVED and name not in self.FUNCTIONS:
            raise SyntaxError(f"se esperaba una expresion, recibido {name}",
                              tok.line, tok.column)
        args, named = self._parse_args(named_ok=True)
        if name not in self.FUNCTIONS:
            call = Expr("llamada", args, name=name, user=True, pos=at)
            self._user_calls.append((call, tok, named))
            return call
        if named:
            ntok = named[0][2]
            raise SyntaxError(
                f"{name} no admite argumentos por nombre (solo las fn)",
                ntok.line, ntok.column)
        expected = self.FUNCTIONS[name]
        low, high = (expected if isinstance(expected, tuple)
                     else (expected, expected))
        if not low <= len(args) <= high:
            wanted = low if low == high else f"de {low} a {high}"
            raise SyntaxError(
                f"{name} espera {wanted} argumento(s), recibido {len(args)}",
                tok.line, tok.column)
        return Expr("llamada", args, name=name, pos=at)

    def _parse_args(self, named_ok=False):
        """Argumentos entre parentesis. Con `named_ok` admite tambien
        `nombre = valor` despues de los posicionales y devuelve
        (posicionales, [(nombre, valor, token)])."""
        self._expect("LPAREN", "se esperaba '('")
        args, named = [], []
        if self._peek() is not None and self._peek().type != "RPAREN":
            while True:
                tok, nxt = self._peek(), self._peek_at(1)
                if (named_ok and tok is not None and tok.type == "IDENT"
                        and nxt is not None and nxt.type == "EQ"):
                    self._consume("IDENT")
                    self._consume("EQ")
                    named.append((tok.value, self._parse_expr(), tok))
                elif named:
                    raise SyntaxError(
                        "un argumento sin nombre no puede ir despues de uno "
                        "con nombre", tok.line if tok else 0,
                        tok.column if tok else 0)
                else:
                    args.append(self._parse_expr())
                if self._peek() is None or self._peek().type != "COMMA":
                    break
                self._consume("COMMA")
        self._expect("RPAREN", "se esperaba ')'")
        return (args, named) if named_ok else args

    def _parse_variable_name(self):
        tok = self._peek()
        if tok is None or tok.type != "IDENT" or tok.value in self.RESERVED:
            raise SyntaxError(
                "nombre de variable no valido"
                + (f" (reservado): {tok.value}" if tok else ""),
                tok.line if tok else 0, tok.column if tok else 0)
        self._consume("IDENT")
        return tok.value

    def _reject_reserved_assignment(self):
        """`s = 1`: la unidad (o palabra reservada) no llega como nombre y
        el error generico no dice por que; este si."""
        tok, nxt = self._peek(), self._peek_at(1)
        if tok is not None and nxt is not None and nxt.type == "EQ":
            raise SyntaxError(
                f"nombre de variable no valido (reservado): {tok.value}",
                tok.line, tok.column)

    def _at_body_statement(self):
        tok = self._peek()
        if tok is None or tok.type != "IDENT":
            return False
        nxt = self._peek_at(1)
        return (tok.value in self.BODY_KEYWORDS
                or (nxt is not None and nxt.type in (
                    "EQ", "LPAREN", "LBRACKET")))

    def _parse_block(self, owner):
        self._expect("LBRACE", f"se esperaba '{{' en {owner}")
        block = []
        while self._peek() and self._peek().type != "RBRACE":
            if not self._at_body_statement():
                self._reject_reserved_assignment()
                tok = self._peek()
                raise SyntaxError(
                    f"Sentencia no valida dentro de {owner}: {tok.value}",
                    tok.line, tok.column)
            block.append(self._parse_body_statement())
        self._expect("RBRACE", f"falta '}}' para cerrar {owner}")
        return block

    def _parse_index_assignment(self):
        """`x[i] = valor`, `x[i][j] = valor`. No crea ni reasigna x."""
        target = self._parse_primary()
        if target.op != "indice":
            tok = self._peek() or self.tokens[-1]
            raise SyntaxError("se esperaba un elemento, como x[0]",
                              tok.line, tok.column)
        self._expect("EQ", "se esperaba '=' tras el elemento")
        return BodyStatement(kind="asignar_indice", target=target,
                             value=self._parse_expr())

    def _parse_assignment(self):
        name = self._parse_variable_name()
        self._expect("EQ", f"se esperaba '=' tras {name}")
        value = self._parse_expr()
        # Despues de leer el valor: `x = x + 1` exige x previa.
        slot = self._define(name)
        return BodyStatement(kind="asignar", text=name, value=value, slot=slot)

    def _define(self, name):
        """Da por asignada la variable; devuelve su hueco (None = global)."""
        if self._locals is None:
            self._variables.add(name)
            return None
        self._assigned.add(name)
        return self._locals[name]

    # --- Funciones -----------------------------------------------------------

    def _parse_function_header(self):
        """Lee `fn nombre(params)` y salta el cuerpo, que se lee al final."""
        self._consume("IDENT")
        tok = self._peek() or self.tokens[-1]
        if (tok.type != "IDENT" or tok.value in self.RESERVED
                or tok.value in self.FUNCTIONS):
            raise SyntaxError(f"nombre de funcion no valido: {tok.value}",
                              tok.line, tok.column)
        self._expect("IDENT", "se esperaba el nombre de la funcion")
        if tok.value in self._functions:
            raise SyntaxError(f"funcion ya definida: {tok.value}",
                              tok.line, tok.column)
        function = Function(name=tok.value)
        self._expect("LPAREN", f"se esperaba '(' tras fn {tok.value}")
        while self._peek() is not None and self._peek().type != "RPAREN":
            if function.params:
                self._expect("COMMA", "se esperaba ',' o ')' en los parametros")
            self._parse_param(function)
        self._expect("RPAREN", "se esperaba ')' en los parametros")

        self._pending_fns.append((function, self.pos))
        self._functions[function.name] = function
        self._expect("LBRACE", f"se esperaba '{{' en fn {function.name}")
        depth = 1
        while depth > 0:
            if self._peek() is None:
                raise SyntaxError(
                    f"falta '}}' para cerrar fn {function.name}",
                    tok.line, tok.column)
            kind = self._consume().type
            depth += (kind == "LBRACE") - (kind == "RBRACE")

    def _parse_param(self, function):
        tok = self._peek()
        name = self._parse_variable_name()
        if name in function.params:
            raise SyntaxError(f"parametro repetido: {name}",
                              tok.line, tok.column)
        if self._peek() is not None and self._peek().type == "COLON":
            self._consume("COLON")
            type_tok = self._expect("IDENT", "se esperaba un tipo")
            if type_tok.value not in self.PARAM_TYPES:
                raise SyntaxError(
                    f"tipo de parametro no soportado: {type_tok.value}",
                    type_tok.line, type_tok.column)
        default = None
        if self._peek() is not None and self._peek().type == "EQ":
            self._consume("EQ")
            at = self._peek() or tok
            default = self._parse_expr()
            if not (isinstance(default, float)
                    or (isinstance(default, Expr) and default.op == "texto")):
                raise SyntaxError(
                    f"el valor por defecto de {name} debe ser una constante",
                    at.line, at.column)
        elif function.defaults and function.defaults[-1] is not None:
            raise SyntaxError(
                f"{name} necesita valor por defecto (el anterior lo tiene)",
                tok.line, tok.column)
        function.params.append(name)
        function.defaults.append(default)

    def _local_names(self, pos):
        """Nombres asignados en el cuerpo que empieza en `pos`."""
        names = []
        depth = parens = 0
        while True:
            tok = self.tokens[pos]
            depth += (tok.type == "LBRACE") - (tok.type == "RBRACE")
            parens += (tok.type == "LPAREN") - (tok.type == "RPAREN")
            if depth == 0:
                return names
            nxt = self.tokens[pos + 1]
            if tok.type == "IDENT" and tok.value == "para":
                candidate = nxt
            elif parens > 0:    # `f(x = 1)`: argumento por nombre, no local
                candidate = None
            else:
                candidate = tok if nxt.type == "EQ" else None
            if (candidate is not None and candidate.type == "IDENT"
                    and candidate.value not in self.RESERVED):
                names.append(candidate.value)
            pos += 1

    def _parse_function_body(self, function, pos):
        self.pos = pos
        names = dict.fromkeys(function.params + self._local_names(pos))
        self._locals = {name: slot for slot, name in enumerate(names)}
        self._assigned = set(function.params)
        self._for_depth = self._max_for_depth = 0
        function.n_slots = len(names)
        where = self._peek()
        function.body = self._parse_block(f"fn {function.name}")
        self._locals = None
        needed = len(names) + 2 * self._max_for_depth
        if needed > self.MAX_LOCALS:
            raise SyntaxError(
                f"fn {function.name} necesita {needed} huecos locales "
                f"(maximo {self.MAX_LOCALS}; cada `para` anidado usa 2)",
                where.line, where.column)

    def _resolve_user_calls(self):
        for call, tok, named in self._user_calls:
            function = self._functions.get(call.name)
            if function is None:
                raise SyntaxError(f"funcion desconocida: {call.name}",
                                  tok.line, tok.column)
            if named:
                self._place_named_args(call, function, named, tok)
                continue
            total = len(function.params)
            required = function.defaults.count(None)
            if not required <= len(call.args) <= total:
                expected = (str(total) if required == total
                            else f"de {required} a {total}")
                raise SyntaxError(
                    f"{call.name} espera {expected} argumento(s), "
                    f"recibido {len(call.args)}", tok.line, tok.column)
            call.args.extend(function.defaults[len(call.args):])

    def _place_named_args(self, call, function, named, tok):
        """`f(1, b = 2)`: cada argumento con nombre va al hueco de su
        parametro; los que falten toman su valor por defecto. Los valores se
        calculan en el orden de los parametros, no en el escrito."""
        params = function.params
        if len(call.args) > len(params):
            raise SyntaxError(
                f"{call.name} espera como mucho {len(params)} argumento(s), "
                f"recibido {len(call.args)}", tok.line, tok.column)
        final = list(call.args) + [None] * (len(params) - len(call.args))
        for name, value, ntok in named:
            if name not in params:
                raise SyntaxError(f"{call.name} no tiene el parametro {name}",
                                  ntok.line, ntok.column)
            k = params.index(name)
            if final[k] is not None:
                raise SyntaxError(f"argumento repetido: {name}",
                                  ntok.line, ntok.column)
            final[k] = value
        for k, value in enumerate(final):
            if value is None:
                if function.defaults[k] is None:
                    raise SyntaxError(
                        f"{call.name}: falta el argumento {params[k]}",
                        tok.line, tok.column)
                final[k] = function.defaults[k]
        call.args[:] = final

    def _parse_return(self, tok):
        if self._locals is None:
            raise SyntaxError("retorna solo puede usarse dentro de una fn",
                              tok.line, tok.column)
        if self._tx_depth > 0:
            raise SyntaxError(
                "retorna dentro de en_transaccion la dejaria abierta: "
                "guarda el valor y retorna despues del bloque",
                tok.line, tok.column)
        # Los saltos de linea no son tokens: el valor va en la misma linea.
        nxt = self._peek()
        value = 0.0
        if (nxt is not None and nxt.line == tok.line
                and nxt.type != "RBRACE"):
            value = self._parse_expr()
        return BodyStatement(kind="retorna", value=value)

    @classmethod
    def _always_returns(cls, block):
        """Cierto si ninguna ejecucion del bloque llega a su final."""
        for stmt in block:
            if stmt.kind == "retorna":
                return True
            if (stmt.kind == "si" and stmt.orelse
                    and cls._always_returns(stmt.block)
                    and cls._always_returns(stmt.orelse)):
                return True
            if (stmt.kind == "mientras" and isinstance(stmt.value, float)
                    and stmt.value != 0.0):
                return True
        return False

    def _parse_loop_block(self, owner):
        """Bloque que puede no ejecutarse: lo que asigna no cuenta fuera."""
        before = set(self._assigned)
        block = self._parse_block(owner)
        self._assigned = before
        return block

    # --- Control de flujo ----------------------------------------------------

    def _parse_if(self):
        cond = self._parse_expr()
        before = set(self._assigned)
        block = self._parse_block("si")
        after_then = self._assigned
        self._assigned = set(before)
        orelse = self._parse_else()
        # Tras el si solo es segura una local asignada en todas las ramas
        # que continuan.
        if self._always_returns(orelse):
            self._assigned = after_then
        elif not self._always_returns(block):
            self._assigned &= after_then
        return BodyStatement(kind="si", value=cond, block=block, orelse=orelse)

    def _parse_else(self):
        orelse = []
        if self._at_word("sino"):
            self._consume("IDENT")
            if self._at_word("si"):
                orelse = [self._parse_body_statement()]
            else:
                orelse = self._parse_block("sino")
        return orelse

    def _parse_for(self):
        name = self._parse_variable_name()
        if not self._at_word("en"):
            tok = self._peek()
            raise SyntaxError("se esperaba 'en' en para",
                              tok.line if tok else 0, tok.column if tok else 0)
        self._consume("IDENT")
        tok = self._peek()
        if not self._at_word("rango"):
            return self._parse_for_each(name)
        self._consume("IDENT")
        args = self._parse_args()
        if not 1 <= len(args) <= 3:
            raise SyntaxError("rango espera 1, 2 o 3 argumentos",
                              tok.line, tok.column)
        start, stop = (0.0, args[0]) if len(args) == 1 else args[:2]
        step = args[2] if len(args) == 3 else 1.0
        if not isinstance(step, float) or step == 0.0:
            raise SyntaxError(
                "el paso de rango debe ser una constante distinta de 0",
                tok.line, tok.column)
        slot, block = self._parse_for_block(name)
        return BodyStatement(kind="para", text=name, value=start, value2=stop,
                             step=step, block=block, slot=slot)

    def _parse_for_each(self, name):
        value = self._parse_expr()
        slot, block = self._parse_for_block(name)
        return BodyStatement(kind="para_en", text=name, value=value,
                             block=block, slot=slot)

    def _parse_for_block(self, name):
        before = set(self._assigned)
        slot = self._define(name)
        self._for_depth += 1
        self._max_for_depth = max(self._max_for_depth, self._for_depth)
        block = self._parse_loop_block("para")
        self._for_depth -= 1
        self._assigned = before
        return slot, block

    def _parse_body_statement(self) -> BodyStatement:
        at = self._position()
        statement = self._parse_statement_at_cursor()
        statement.pos = at
        return statement

    def _parse_statement_at_cursor(self) -> BodyStatement:
        tok = self._peek()
        if tok.value not in self.BODY_KEYWORDS:
            if self._peek_at(1).type == "LPAREN":
                self._consume("IDENT")
                return BodyStatement(kind="expresion",
                                     value=self._parse_call(tok))
            if self._peek_at(1).type == "LBRACKET":
                return self._parse_index_assignment()
            return self._parse_assignment()
        kw = self._consume("IDENT").value

        if kw == "var":
            return self._parse_assignment()
        if kw == "si":
            return self._parse_if()
        if kw == "mientras":
            cond = self._parse_expr()
            return BodyStatement(kind=kw, value=cond,
                                 block=self._parse_loop_block(kw))
        if kw == "para":
            return self._parse_for()
        if kw == "retorna":
            return self._parse_return(tok)
        if kw == "imprimir":
            tok = self._peek()
            args = self._parse_args()
            if not args:
                raise SyntaxError("imprimir espera al menos un argumento",
                                  tok.line, tok.column)
            return BodyStatement(kind=kw, args=args)
        if kw == "pensar":
            return BodyStatement(kind=kw, value=self._parse_expr())
        if kw == "excitar":
            # `excitar i con x` (TESIS) o `excitar 0 50`. Sin `con` el indice
            # es un solo termino, para que `excitar 0 -50` no sea una resta.
            start = self.pos
            idx = self._parse_primary()
            if self._at_word("con"):
                self._consume("IDENT")
            elif self._peek() is not None and self._peek().type == "OP":
                self.pos = start
                idx = self._parse_expr()
                if not self._at_word("con"):
                    tok = self._peek() or self.tokens[-1]
                    raise SyntaxError("se esperaba 'con' en excitar",
                                      tok.line, tok.column)
                self._consume("IDENT")
            return BodyStatement(kind=kw, value=idx, value2=self._parse_expr())
        if kw == "spikes":
            return BodyStatement(kind=kw, value=self._parse_expr())
        if kw == "recordar":
            text = self._parse_text_expr()
            saliencia = 0.5
            tipo = None
            nxt = self._peek()
            if nxt is not None and nxt.type == "IDENT" and nxt.value == "como":
                self._consume("IDENT")
                tipo_tok = self._expect("IDENT")
                if tipo_tok.value not in (
                        "episodica", "semantica", "procedimental",
                        "asociativa", "identidad", "emocional"):
                    raise SyntaxError(
                        f"tipo de engrama no valido: {tipo_tok.value}",
                        tipo_tok.line, tipo_tok.column)
                tipo = tipo_tok.value
                nxt = self._peek()
            if nxt is not None and nxt.type == "IDENT" and nxt.value == "saliencia":
                self._consume("IDENT")
                if self._peek() and self._peek().type == "EQ":
                    self._consume("EQ")
                saliencia = self._parse_expr()
            return BodyStatement(kind=kw, text=text, value=saliencia, tipo=tipo)
        if kw == "recuperar_hibrido":
            text = self._parse_text_expr()
            limite = 5.0
            nxt = self._peek()
            if nxt is not None and nxt.type == "IDENT" and nxt.value == "limite":
                self._consume("IDENT")
                if self._peek() and self._peek().type == "EQ":
                    self._consume("EQ")
                limite = self._parse_number_value()
            return BodyStatement(kind=kw, text=text, value2=limite)
        if kw == "replay":
            limite = None
            nxt = self._peek()
            if nxt is not None and nxt.type == "IDENT" and nxt.value == "limite":
                self._consume("IDENT")
                if self._peek() and self._peek().type == "EQ":
                    self._consume("EQ")
                limite = self._parse_number_value()
            elif nxt is not None and nxt.type == "NUMBER":
                limite = self._parse_number_value()
            return BodyStatement(kind=kw, value=limite)
        if kw == "recuperar":
            text = self._parse_text_expr()
            limite = None
            nxt = self._peek()
            if nxt is not None and nxt.type == "IDENT" and nxt.value == "limite":
                self._consume("IDENT")
                if self._peek() and self._peek().type == "EQ":
                    self._consume("EQ")
                limite = self._parse_number_value()
            return BodyStatement(kind=kw, text=text, value2=limite)
        if kw == "olvidar":
            return BodyStatement(kind=kw, value=self._parse_expr())
        if kw == "consolidar":
            return BodyStatement(kind=kw)
        if kw in ("guardar", "cargar", "abrir_sesion", "ejecutar"):
            return BodyStatement(kind=kw, text=self._parse_string_value())
        if kw == "cerrar_sesion":
            return BodyStatement(kind=kw)
        if kw == "en_transaccion":
            self._tx_depth += 1
            block = self._parse_block(kw)
            self._tx_depth -= 1
            return BodyStatement(kind=kw, block=block)

        tok = self._peek()
        raise SyntaxError(
            f"Sentencia del cuerpo desconocida: {kw}",
            tok.line if tok else 0, tok.column if tok else 0,
        )


def _tag_positions(node, fname, seen=None):
    """Anade el fichero a las posiciones (linea, columna) de un modulo, para
    que sus errores de ejecucion digan donde estan."""
    if seen is None:
        seen = set()
    if isinstance(node, list):
        for item in node:
            _tag_positions(item, fname, seen)
        return
    if not isinstance(node, (Expr, BodyStatement)) or id(node) in seen:
        return
    seen.add(id(node))
    if node.pos is not None and len(node.pos) == 2:
        node.pos = (node.pos[0], node.pos[1], fname)
    for value in vars(node).values():
        if isinstance(value, (list, Expr, BodyStatement)):
            _tag_positions(value, fname, seen)


def parse_soma(texto: str, path=None) -> Program:
    """Dado el texto de un archivo .soma, retorna un objeto Program. path:
    su fichero, para buscar los `import` junto a el (si no, el directorio
    actual)."""
    import os
    from src.soma.lexer import tokenize
    tokens, _, _ = tokenize(texto)
    base = os.path.dirname(os.path.abspath(path)) if path else os.getcwd()
    parser = Parser(tokens, _Imports(base))
    try:
        return parser.parse()
    except RecursionError:
        tok = parser._peek() or parser.tokens[-1]
        raise SyntaxError("programa demasiado anidado",
                          tok.line, tok.column) from None
