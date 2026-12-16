# -*- coding: utf-8 -*-

# Lexer para el lenguaje Soma.
# Tokens con posición (línea, columna) para poder reportar errores con línea/columna.

# Palabras clave del lenguaje (orden: más específicas primero).
# El lexer las reconoce antes que IDENT.
KEYWORDS = {
    "neuron": "NEURON",
    "LIF": "LIF_TYPE",
    "Izhikevich": "IZHI_TYPE",
    "AdEx": "ADEX_TYPE",
    "HH": "HH_TYPE",
    "Multi": "MULTI_TYPE",
    "synapse": "SYNAPSE",
    "network": "NETWORK",
    "launch": "LAUNCH",
    "duration": "DURATION",
    "dt": "DT",
    "solver": "SOLVER",
    "mode": "MODE",
    "inject": "INJECT",
    "record": "RECORD",
    "tau_m": "TAU_M",
    "v_rest": "V_REST",
    "v_thresh": "V_THRESH",
    "v_reset": "V_RESET",
    "r_m": "R_M",
    "i_ext": "I_EXT",
    "conductance": "CONDUCTANCE",
    "reversal": "REVERSAL",
    "delay": "DELAY",
    "tau_rise": "TAU_RISE",
    "tau_decay": "TAU_DECAY",
    "inhibitory_fraction": "INHIBITORY_FRACTION",
    "inhibitory_reversal": "INHIBITORY_REVERSAL",
    "inhibitory_conductance": "INHIBITORY_CONDUCTANCE",
    "inhibitory_delay": "INHIBITORY_DELAY",
    "inhibitory_tau_rise": "INHIBITORY_TAU_RISE",
    "inhibitory_tau_decay": "INHIBITORY_TAU_DECAY",
}

TOKEN_SPEC = [
    ("COMMENT",   r"#[^\n]*"),
    # Palabras clave (coinciden antes que IDENT por el orden en la lista)
    ("KEYWORD",   r"(?:neuron|LIF|Izhikevich|AdEx|HH|Multi|synapse|network|launch|duration|dt|solver|mode|inject|record|tau_m|v_rest|v_thresh|v_reset|r_m|i_ext|conductance|reversal|delay|tau_rise|tau_decay|inhibitory_fraction|inhibitory_reversal|inhibitory_conductance|inhibitory_delay|inhibitory_tau_rise|inhibitory_tau_decay)\b"),
    ("NUMBER",    r"-?\d+\.?\d*"),
    ("UNIT",      r"(ms|mV|pA|nS|Hz|s|mM|MOhm)\b"),
    ("IDENT",     r"[A-Za-z_][A-Za-z0-9_]*"),
    ("LBRACE",    r"\{"),
    ("RBRACE",    r"\}"),
    ("COLON",     r":"),
    ("COMMA",     r","),
    ("ARROW",     r"->"),
    ("OP",        r"\*\*|==|!=|<=|>=|[-+*/%<>]"),
    ("EQ",        r"="),
    ("LPAREN",    r"\("),
    ("RPAREN",    r"\)"),
    ("LBRACKET",  r"\["),
    ("RBRACKET",  r"\]"),
    ("STRING",    r'"(?:[^"\\\n]|\\.)*"'),
    ("NEWLINE",   r"\n"),
    ("SKIP",      r"[ \t\r\ufeff]+"),
    # Cualquier otro caracter: el parser decide (en el cuerpo es un error).
    ("UNKNOWN",   r"."),
]

import re


class Token:
    def __init__(self, type_: str, value: object, line: int, column: int):
        self.type = type_
        self.value = value
        self.line = line
        self.column = column

    def __repr__(self):
        return f"Token({self.type}, {self.value!r}, l{self.line}:c{self.column})"


def tokenize(texto):
    """Tokeniza el texto de entrada, retornando una lista de Token,
    el número de línea final y el número de columna final."""

    line = 1
    column = 1
    tokens = []
    pos = 0
    texto_len = len(texto)

    # Combinar todos los patrones en uno solo, priorizando los keywords
    # Al usar | en el orden especificado, regex las probará en orden.
    master_pattern = '|'.join(f'(?P<{name}>{pattern})' for name, pattern in TOKEN_SPEC)

    for mo in re.finditer(master_pattern, texto):
        kind = mo.lastgroup
        value = mo.group()

        if kind == "COMMENT":
            column += len(value)
            continue
        if kind == "SKIP":
            # Actualizar columna para espacios (tabulaciones cuentan como 1 columna en nuestro modelo simple)
            column += len(value.replace("\t", " "))
            continue
        if kind == "NEWLINE":
            line += 1
            column = 1
            continue

        # Para KEYWORD, el value es el texto original (ej. "neuron")
        # Para NUMBER, convertimos a float
        if kind == "NUMBER":
            try:
                float_val = float(value)
            except ValueError:
                float_val = 0.0
            tokens.append(Token(kind, float_val, line, column))
            column += len(value)
            continue

        # Para IDENT, el valor es el texto; pero si es una palabra clave,
        # el type ya fue setenciado a KEYWORD por el regex.
        # Así que aquí solo creamos Token con el type que ya tiene.
        tokens.append(Token(kind, value, line, column))
        column += len(value)
        continue

    return tokens, line, column
