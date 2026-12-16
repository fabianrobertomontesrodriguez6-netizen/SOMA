#!/usr/bin/env python3
"""Soma CLI de entrada frontal."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

# Raíz del repo: este fichero vive en src/soma/.
ROOT = Path(__file__).resolve().parents[2]
RUNTIME_DIR = ROOT / "src" / "runtime"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RUNTIME_SOURCES = ["neuron.c", "synapse.c", "sim.c"]


def _cmd_run(archivo: str) -> int:
    from src.soma.codegen_c import soma_code

    with open(archivo, "r", encoding="utf-8") as f:
        texto = f.read()

    with tempfile.TemporaryDirectory(prefix="soma_run_") as tmp:
        tmpdir = Path(tmp)
        c_file = tmpdir / "soma_generated.c"
        exe = tmpdir / "soma_sim"

        # Traduce .soma -> C (levanta ValueError si la forma no es soportada).
        soma_code(texto, output_file=str(c_file))

        compile_cmd = (
            ["gcc", str(c_file)]
            + [str(RUNTIME_DIR / name) for name in RUNTIME_SOURCES]
            + ["-I", str(RUNTIME_DIR), "-o", str(exe), "-lm"]
        )
        compiled = subprocess.run(compile_cmd, capture_output=True, text=True)
        if compiled.returncode != 0:
            print("Error compilando el C generado:", file=sys.stderr)
            print(compiled.stderr, file=sys.stderr)
            return 1

        # El programa escribe su CSV (run.csv por defecto) en el cwd actual.
        result = subprocess.run([str(exe)])
        return result.returncode


def _cmd_vmrun(archivo: str, db: str | None = None) -> int:
    from src.soma.vm_codegen import soma_vm_text

    with open(archivo, "r", encoding="utf-8") as f:
        texto = f.read()

    vm_text = soma_vm_text(texto)
    binary = ROOT / "build" / "soma_sim"
    if not binary.exists():
        print(f"Error: no existe {binary}; ejecuta `make` primero")
        return 1

    with tempfile.TemporaryDirectory(prefix="soma_vmrun_") as tmp:
        prog = Path(tmp) / "programa.vmass"
        prog.write_text(vm_text, encoding="utf-8")
        args = [str(binary), "vm", str(prog)]
        if db is not None:
            args.append(db)
        result = subprocess.run(args)
        return result.returncode


def _cmd_check(archivo: str) -> int:
    from src.soma.parser import parse_soma

    with open(archivo, "r", encoding="utf-8") as f:
        texto = f.read()

    program = parse_soma(texto)
    print(
        f"OK: {len(program.neurons)} neurona(s), "
        f"{len(program.synapses)} sinapsis, "
        f"{len(program.networks)} network(s); "
        f"duration={program.launch.duration_ms:g}ms dt={program.launch.dt_ms:g}ms"
    )
    return 0


def main() -> int:
    args = sys.argv[1:]
    if not args:
        print("Uso: soma <comando> [args]")
        print("Comandos: run, vmrun, check, repl")
        return 1

    comando = args[0]

    if comando in ("run", "check", "vmrun"):
        usage = f"Uso: soma {comando} <archivo.soma> [db]"
        if len(args) < 2:
            print(usage)
            return 1
        # No es el SyntaxError de Python: lleva su formato con línea:columna.
        from src.soma.parser import SyntaxError as SomaSyntaxError
        try:
            if comando == "run":
                return _cmd_run(args[1])
            if comando == "check":
                return _cmd_check(args[1])
            return _cmd_vmrun(args[1], args[2] if len(args) > 2 else None)
        except (OSError, ValueError, SomaSyntaxError) as exc:
            print(f"Error: {exc}")
            return 1

    if comando == "repl":
        print("Modo REPL interactivo (aun no implementado)")
        return 0

    print(f"Comando desconocido: {comando}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
