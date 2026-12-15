# -*- coding: utf-8 -*-

# Parser recursivo descendente para el lenguaje Soma.

from __future__ import annotations

from src.soma.ast_nodes import Program, Neuron, Synapse, Network, Launch, NeuronType, SynapseType, BodyStatement


class Token:
    def __init__(self, type_: str, value: object, line: int, column: int):
        self.type = type_
        self.value = value
        self.line = line
        self.column = column

    def __repr__(self):
        return f"Token({self.type}, {self.value!r}, l{self.line}:c{self.column})"


class SyntaxError(Exception):
    def __init__(self, message: str, line: int, column: int):
        self.message = message
        self.line = line
        self.column = column
        super().__init__(f"Sintaxis error l{line}:c{column}: {message}")


class Parser:
    def __init__(self, tokens: list[Token]):
        self.tokens = tokens
        self.pos = 0
        self.len = len(tokens)
        self._neuron_count = 0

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
            line = self._peek().line if self._peek() else 0
            col = self._peek().column if self._peek() else 0
            raise SyntaxError(message or f"Se esperaba {token_type}", line, col)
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
    }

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
            
            # Chequear palabra clave neuron
            if tok.type == "KEYWORD" and tok.value in self.NEURON_KEYWORDS:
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
            
            # Sentencia del cuerpo (pensar/recordar/...) tras las declaraciones
            elif tok.type == "IDENT" and tok.value in self.BODY_KEYWORDS:
                program.body.append(self._parse_body_statement())

            # Token desconocido: saltarlo para no bloquear
            else:
                self._consume()
        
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

    def _parse_string_value(self):
        tok = self._expect("STRING")
        raw = tok.value
        if len(raw) >= 2 and raw[0] == '"' and raw[-1] == '"':
            return raw[1:-1]
        return raw

    def _parse_number_value(self):
        val = self._expect_number()
        if self._peek() and self._peek().type == "UNIT":
            self._consume("UNIT")
        return val

    def _parse_body_statement(self) -> BodyStatement:
        kw = self._consume("IDENT").value

        if kw == "pensar":
            return BodyStatement(kind=kw, value=self._parse_number_value())
        if kw == "excitar":
            idx = self._parse_number_value()
            amount = self._parse_number_value()
            return BodyStatement(kind=kw, value=idx, value2=amount)
        if kw == "spikes":
            return BodyStatement(kind=kw, value=self._parse_number_value())
        if kw == "recordar":
            text = self._parse_string_value()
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
                saliencia = self._parse_number_value()
            return BodyStatement(kind=kw, text=text, value=saliencia, tipo=tipo)
        if kw == "recuperar_hibrido":
            text = self._parse_string_value()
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
            text = self._parse_string_value()
            limite = None
            nxt = self._peek()
            if nxt is not None and nxt.type == "IDENT" and nxt.value == "limite":
                self._consume("IDENT")
                if self._peek() and self._peek().type == "EQ":
                    self._consume("EQ")
                limite = self._parse_number_value()
            return BodyStatement(kind=kw, text=text, value2=limite)
        if kw == "olvidar":
            return BodyStatement(kind=kw, value=self._parse_number_value())
        if kw == "consolidar":
            return BodyStatement(kind=kw)
        if kw in ("guardar", "cargar", "abrir_sesion", "ejecutar"):
            return BodyStatement(kind=kw, text=self._parse_string_value())
        if kw == "cerrar_sesion":
            return BodyStatement(kind=kw)
        if kw == "en_transaccion":
            self._expect("LBRACE")
            block = []
            while self._peek() and self._peek().type != "RBRACE":
                tok = self._peek()
                if tok.type == "IDENT" and tok.value in self.BODY_KEYWORDS:
                    block.append(self._parse_body_statement())
                else:
                    raise SyntaxError(
                        "Sentencia no valida dentro de en_transaccion",
                        tok.line, tok.column,
                    )
            self._expect("RBRACE")
            return BodyStatement(kind=kw, block=block)

        tok = self._peek()
        raise SyntaxError(
            f"Sentencia del cuerpo desconocida: {kw}",
            tok.line if tok else 0, tok.column if tok else 0,
        )


def parse_soma(texto: str) -> Program:
    """Dado el texto de un archivo .soma, retorna un objeto Program."""
    from src.soma.lexer import tokenize
    tokens, _, _ = tokenize(texto)
    parser = Parser(tokens)
    return parser.parse()
