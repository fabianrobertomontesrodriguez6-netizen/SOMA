#!/usr/bin/env bash
# Graba con tu voz las frases de benchmarks/frases_voz.txt, una a una, igual
# que las oye escuchar() (empieza cuando hablas y corta tras 0.8 s de
# silencio). Despues: python3 benchmarks/bench_voz.py
#   bash benchmarks/grabar_voz.sh            # todas
#   bash benchmarks/grabar_voz.sh 7          # repetir solo la 7
set -u
cd "$(dirname "$0")/.."
SIM=./build/soma_sim
[ -x "$SIM" ] || { echo "falta $SIM: make"; exit 1; }
DIR=grabaciones
mkdir -p "$DIR"
mapfile -t FRASES < <(grep -v '^#' benchmarks/frases_voz.txt | grep -v '^[[:space:]]*$')
total=${#FRASES[@]}
for i in $(seq 1 "$total"); do
  [ -n "${1:-}" ] && [ "$1" != "$i" ] && continue
  frase=${FRASES[$((i - 1))]%% | *}
  wav=$(printf '%s/%02d.wav' "$DIR" "$i")
  while true; do
    echo
    echo "[$i/$total] Di con naturalidad:  $frase"
    sleep 0.5
    echo "  (escuchando...)"
    if "$SIM" grabar "$wav"; then break; fi
    echo "  No te oí; otra vez."
  done
done
echo
echo "Listo: $total grabaciones en $DIR/. Ahora: python3 benchmarks/bench_voz.py"
