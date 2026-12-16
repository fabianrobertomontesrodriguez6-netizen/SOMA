#!/usr/bin/env python3
"""p95 de recuperación híbrida IN-PROCESS con 10^4 engramas (§5.7).

Compila benchmarks/bench_recovery_inprocess.c enlazado con el runtime
(sin coste de proceso: mismo objeto Vm, consulta repetida; la primera
corrida de calentamiento dispara el backfill de índices fuera de la
medición) y ejecuta 31 consultas selectivas. Complementa a
bench_recovery.py (proceso completo).

Uso:  python3 benchmarks/bench_recovery_inprocess.py
"""
import re
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = 31


def main():
    with tempfile.TemporaryDirectory(prefix="soma_rec_ip_") as tmp:
        tmp = Path(tmp)
        db = str(tmp / "rec.db")
        con = sqlite3.connect(db)
        con.execute("CREATE TABLE engrams(id INTEGER PRIMARY KEY,"
                    " text TEXT NOT NULL, score REAL NOT NULL)")
        con.executemany(
            "INSERT INTO engrams(text, score) VALUES(?, 0.5)",
            [(f"documento{i} zxq{i}word relleno comun",)
             for i in range(10000)])
        con.commit()
        con.close()
        binary = str(tmp / "bench_rec")
        srcs = [str(ROOT / "benchmarks" / "bench_recovery_inprocess.c")] + [
            str(ROOT / "src/runtime" / f)
            for f in ("neuron.c", "synapse.c", "sim.c", "vm.c", "lexicon.c")]
        cmd = (["cc", "-O2", "-std=c11", "-I", str(ROOT / "src/runtime")]
               + srcs + ["-o", binary, "-lm", "-l:libsqlite3.so.0"])
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print("compilación fallida:\n", r.stderr[-1500:])
            return 1
        r = subprocess.run([binary, db, "zxq37word", str(RUNS)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            print("bench falló:\n", r.stderr[-1500:])
            return 1
        m = re.search(r"p50_ms=([\d.]+) p95_ms=([\d.]+)", r.stderr)
        if not m:
            print("sin salida p50/p95:\n", r.stderr)
            return 1
        print(f"in-process 10^4 engramas, {RUNS} corridas: "
              f"p50={m.group(1)} ms p95={m.group(2)} ms "
              "(objetivo §5.7: p95 < 50 ms)")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
