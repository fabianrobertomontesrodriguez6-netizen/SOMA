#!/usr/bin/env python3
"""Latencia de recuperación híbrida indexada con 10^4 engramas.

Crea una BD sintética (10^4 engramas con un token raro cada uno), la
abre una vez con soma_sim (backfill de vectores/FTS5/dims) y mide 15
corrida de MEM_RECALL_HYBRID con consulta selectiva. Los tiempos son
de proceso completo (arranque + apertura + consulta); la operación en
sí es menor. Objetivo §5.7: p95 < 50 ms a 10^4 engramas.

Uso:  make && python3 benchmarks/bench_recovery.py
"""
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "build" / "soma_sim"
N = 10000
RUNS = 15


def main():
    if not BIN.exists():
        print("falta build/soma_sim (make primero)")
        return 1
    with tempfile.TemporaryDirectory(prefix="soma_rec_") as tmp:
        db = str(Path(tmp) / "rec.db")
        con = sqlite3.connect(db)
        con.execute("CREATE TABLE engrams(id INTEGER PRIMARY KEY,"
                    " text TEXT NOT NULL, score REAL NOT NULL)")
        con.executemany(
            "INSERT INTO engrams(text, score) VALUES(?, 0.5)",
            [(f"documento{i} zxq{i}word relleno comun",)
             for i in range(N)])
        con.commit()
        con.close()
        prog = Path(tmp) / "prog.txt"
        prog.write_text('MEM_RECALL_HYBRID "zxq37word" 5\nPRINT\nHALT\n')

        t0 = time.perf_counter()
        r = subprocess.run([str(BIN), "vm", str(prog), db],
                           capture_output=True, text=True)
        first = time.perf_counter() - t0
        if r.returncode != 0:
            print("primera corrida falló:", r.stderr[:400])
            return 1
        times = []
        for _ in range(RUNS):
            t0 = time.perf_counter()
            r = subprocess.run([str(BIN), "vm", str(prog), db],
                               capture_output=True, text=True)
            times.append((time.perf_counter() - t0) * 1000.0)
        times.sort()
        p95 = times[min(RUNS - 1, int(0.95 * RUNS))]
        print(f"N={N} primera corrida (backfill): {first:.2f} s")
        print(f"corrida completa (proceso): min={times[0]:.1f} ms "
              f"p50={statistics.median(times):.1f} ms "
              f"p95={p95:.1f} ms max={times[-1]:.1f} ms")
        print("salida:", r.stdout.strip().splitlines())
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
