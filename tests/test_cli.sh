#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="$ROOT/build/soma_sim"
OUT_DIR="$ROOT/build/tmp"
mkdir -p "$OUT_DIR"
# DBs de VM/scripts: borrar al inicio para que el script sea idempotente
# (sin esto, vm_hybrid.db acumula engramas y la hibrida devuelve
# duplicados empatados en la segunda corrida).
rm -f "$OUT_DIR/vm_hybrid.db" "$OUT_DIR/vm.db" "$OUT_DIR/soma.db"
cd "$ROOT"

alive="$("$BIN" alive)"
[ "$alive" = "Soma alive" ]

# LIF con 250 pA debe disparar
"$BIN" lif --i-ext 250 --duration 100 --dt 0.1 --out run.csv >/dev/null
spikes=$(awk -F, 'NR>1 && $3==1 {n++} END {print n+0}' run.csv)
[ "$spikes" -gt 0 ]

# LIF con 0 pA no debe disparar
"$BIN" lif --i-ext 0 --duration 100 --dt 0.1 --out "$OUT_DIR/lif_silent.csv" >/dev/null
silent=$(awk -F, 'NR>1 && $3==1 {n++} END {print n+0}' "$OUT_DIR/lif_silent.csv")
[ "$silent" -eq 0 ]

# Izhikevich con I=10 debe disparar
"$BIN" izh --i-ext 10 --duration 200 --dt 0.1 --out "$OUT_DIR/izh.csv" >/dev/null
izh_spikes=$(awk -F, 'NR>1 && $3==1 {n++} END {print n+0}' "$OUT_DIR/izh.csv")
[ "$izh_spikes" -gt 0 ]

# Izhikevich con I=0 no debe disparar
"$BIN" izh --i-ext 0 --duration 200 --dt 0.1 --out "$OUT_DIR/izh_silent.csv" >/dev/null
izh_silent=$(awk -F, 'NR>1 && $3==1 {n++} END {print n+0}' "$OUT_DIR/izh_silent.csv")
[ "$izh_silent" -eq 0 ]

# Par de neuronas con sinapsis quimica (AMPA)
"$BIN" two --kind chemical --delay 5 --duration 100 --dt 0.1 --out "$OUT_DIR/two_chem.csv" >/dev/null
chem_pre=$(awk -F, 'NR>1 && $5==1 {print $1; exit}' "$OUT_DIR/two_chem.csv")
chem_post=$(awk -F, 'NR>1 && $6==1 {print $1; exit}' "$OUT_DIR/two_chem.csv")
[ -n "$chem_pre" ]
[ -n "$chem_post" ]
# Chemical synapse: el retardo manda igual que en basic
awk -v pre="$chem_pre" -v post="$chem_post" 'BEGIN { exit !(post - pre >= 4.999) }'
awk -F, 'NR>1 && $4+0 > 0 {found=1} END {exit !found}' "$OUT_DIR/two_chem.csv"

# Par de neuronas con sinapsis basica
"$BIN" two --kind basic --delay 5 --duration 100 --dt 0.1 --out "$OUT_DIR/two_basic.csv" >/dev/null
basic_pre=$(awk -F, 'NR>1 && $5==1 {print $1; exit}' "$OUT_DIR/two_basic.csv")
basic_post=$(awk -F, 'NR>1 && $6==1 {print $1; exit}' "$OUT_DIR/two_basic.csv")
[ -n "$basic_pre" ]
[ -n "$basic_post" ]
awk -v pre="$basic_pre" -v post="$basic_post" 'BEGIN { exit !(post - pre >= 4.999) }'

# Modo --spikes: solo una fila por spike (time_ms), sin traza de voltaje
"$BIN" lif --i-ext 250 --duration 100 --dt 0.1 --spikes --out "$OUT_DIR/lif_spikes.csv" >/dev/null
[ "$(head -1 "$OUT_DIR/lif_spikes.csv")" = "time_ms" ]
lif_spike_rows=$(awk 'NR>1 {n++} END {print n+0}' "$OUT_DIR/lif_spikes.csv")
[ "$lif_spike_rows" -eq "$spikes" ]

"$BIN" two --kind basic --delay 5 --duration 100 --dt 0.1 --spikes --out "$OUT_DIR/two_basic_spikes.csv" >/dev/null
sp_pre=$(awk -F, 'NR>1 && $2==1 {print $1; exit}' "$OUT_DIR/two_basic_spikes.csv")
sp_post=$(awk -F, 'NR>1 && $3==1 {print $1; exit}' "$OUT_DIR/two_basic_spikes.csv")
[ -n "$sp_pre" ] && [ -n "$sp_post" ]
awk -v pre="$sp_pre" -v post="$sp_post" 'BEGIN { exit !(post - pre >= 4.999) }'

# --spikes: silencios solo dejan la cabecera; activos, una fila por spike
"$BIN" lif --i-ext 0 --duration 100 --dt 0.1 --spikes --out "$OUT_DIR/lif_silent_spikes.csv" >/dev/null
[ "$(wc -l < "$OUT_DIR/lif_silent_spikes.csv")" -eq 1 ]
"$BIN" izh --i-ext 10 --duration 200 --dt 0.1 --spikes --out "$OUT_DIR/izh_spikes.csv" >/dev/null
izh_spike_rows=$(awk 'NR>1 {n++} END {print n+0}' "$OUT_DIR/izh_spikes.csv")
[ "$izh_spike_rows" -eq "$izh_spikes" ]

# Equivalencia exacta: tiempos --spikes == tiempos spike=1 del CSV completo
diff <(awk -F, 'NR>1 && $3==1 {print $1}' run.csv) \
     <(tail -n +2 "$OUT_DIR/lif_spikes.csv") >/dev/null

# Par chemical en modo spikes: sumas por columna = spikes pre/post conocidos
"$BIN" two --kind chemical --delay 5 --duration 100 --dt 0.1 --spikes --out "$OUT_DIR/two_chem_spikes.csv" >/dev/null
chem_sp=$(awk -F, 'NR>1 {pre+=$2; post+=$3} END {print pre","post}' "$OUT_DIR/two_chem_spikes.csv")
[ "$chem_sp" = "4,20" ]

# --out - manda los spikes a stdout y el resumen a stderr
[ "$("$BIN" lif --i-ext 250 --duration 100 --dt 0.1 --spikes --out - 2>/dev/null | head -1)" = "time_ms" ]

# Red: eventos time_ms,neuron; conteo de sinapsis determinista por semilla
net_out=$("$BIN" network --n 100 --duration 100 --dt 0.1 --p 0.1 --seed 1 --out "$OUT_DIR/network.csv")
echo "$net_out" | grep -q "100 neuronas, 1026 sinapsis"
[ "$(head -1 "$OUT_DIR/network.csv")" = "time_ms,neuron" ]
awk -F, 'NR>1 { if ($2 < 0 || $2 >= 100) exit 1; if ($1 < prev) exit 1; prev=$1; n++ } END { exit !(n > 0) }' "$OUT_DIR/network.csv"
# Par inhibidor (reversal -80): el post nunca dispara
"$BIN" two --kind chemical --reversal -80 --duration 100 --dt 0.1 --out "$OUT_DIR/two_inh.csv" >/dev/null
inh_post=$(awk -F, 'NR>1 && $6==1 {n++} END {print n+0}' "$OUT_DIR/two_inh.csv")
[ "$inh_post" -eq 0 ]

# Par NMDA: el pico post llega mucho despues del pre (taus lentos)
"$BIN" two --kind nmda --duration 100 --dt 0.1 --out "$OUT_DIR/two_nmda.csv" >/dev/null
nmda_pre=$(awk -F, 'NR>1 && $5==1 {print $1; exit}' "$OUT_DIR/two_nmda.csv")
nmda_post=$(awk -F, 'NR>1 && $6==1 {print $1; exit}' "$OUT_DIR/two_nmda.csv")
[ -n "$nmda_post" ]
awk -v pre="$nmda_pre" -v post="$nmda_post" 'BEGIN { exit !(post - pre > 20) }'
# Par GABA-A: el preset inhibidor deja al post en 0 spikes
"$BIN" two --kind gabaa --duration 100 --dt 0.1 --out "$OUT_DIR/two_gabaa.csv" >/dev/null
gabaa_post=$(awk -F, 'NR>1 && $6==1 {n++} END {print n+0}' "$OUT_DIR/two_gabaa.csv")
[ "$gabaa_post" -eq 0 ]
# Par electrica (gap, g=5): carga al pre (3 spikes, no 4) y post no alcanza
"$BIN" two --kind electrical --conductance 5 --duration 100 --dt 0.1 --out "$OUT_DIR/two_gap.csv" >/dev/null
gap_pre=$(awk -F, 'NR>1 && $5==1 {n++} END {print n+0}' "$OUT_DIR/two_gap.csv")
gap_post=$(awk -F, 'NR>1 && $6==1 {n++} END {print n+0}' "$OUT_DIR/two_gap.csv")
[ "$gap_pre" -eq 3 ] && [ "$gap_post" -eq 0 ]

# Topologias: spatial y scalefree corren y escriben eventos
"$BIN" network --n 50 --duration 50 --topology spatial --out "$OUT_DIR/net_spatial.csv" >/dev/null
[ "$(head -1 "$OUT_DIR/net_spatial.csv")" = "time_ms,neuron" ]
awk -F, 'NR>1 {n++} END {exit !(n>0)}' "$OUT_DIR/net_spatial.csv"
"$BIN" network --n 50 --duration 50 --topology scalefree --out "$OUT_DIR/net_sf.csv" >/dev/null
awk -F, 'NR>1 {n++} END {exit !(n>0)}' "$OUT_DIR/net_sf.csv"

# Opciones invalidas de red -> error
if "$BIN" network --n 10 --p 1.5 --out "$OUT_DIR/bad.csv" 2>/dev/null; then exit 1; fi
if "$BIN" network --bogus 2>/dev/null; then exit 1; fi

# VM de pila + memoria SQLite: demo imprime spikes y score recuperado
vm_out=$("$BIN" vm examples/vm_demo.txt "$OUT_DIR/vm.db")
[ "$(echo "$vm_out" | sed -n 1p)" = "4" ]
[ "$(echo "$vm_out" | sed -n 2p)" = "0.9" ]

# Memoria hibrida indexada (FTS primero): unico candidato "gato negro",
# score alto por coseno+hit y conteo 1
hyb_out=$("$BIN" vm examples/vm_hybrid_demo.txt "$OUT_DIR/vm_hybrid.db")
echo "$hyb_out" | awk 'NR==1{first=$1} NR==2{count=$1} END { exit !(first > 0.7 && count == 1) }'

# Colecciones/globales de la VM (§4.7): vector, SET_INDEX, LEN, dict, LT
coll_out=$("$BIN" vm examples/vm_collections_demo.txt)
[ "$(echo "$coll_out" | sed -n 1p)" = "30" ]
[ "$(echo "$coll_out" | sed -n 2p)" = "99" ]
[ "$(echo "$coll_out" | sed -n 3p)" = "4" ]
[ "$(echo "$coll_out" | sed -n 4p)" = "200" ]
[ "$(echo "$coll_out" | sed -n 5p)" = "1" ]

# Control §4.7: NATIVE_CALL sqrt y LOOP (contador 3 imprime 42 tres veces)
ctrl_out=$("$BIN" vm examples/vm_control_demo.txt)
[ "$(echo "$ctrl_out" | sed -n 1p)" = "3" ]
[ "$(echo "$ctrl_out" | sed -n 2p)" = "42" ]
[ "$(echo "$ctrl_out" | sed -n 3p)" = "42" ]
[ "$(echo "$ctrl_out" | sed -n 4p)" = "42" ]
# INPUT lee un numero por linea de stdin; EOF sin datos es error
printf 'PUSH_CONST 41\nINPUT\nADD\nPRINT\nHALT\n' > "$OUT_DIR/input_prog.txt"
[ "$(printf '1\n' | "$BIN" vm "$OUT_DIR/input_prog.txt")" = "42" ]
if "$BIN" vm "$OUT_DIR/input_prog.txt" </dev/null 2>/dev/null; then exit 1; fi
if printf 'abc\n' | "$BIN" vm "$OUT_DIR/input_prog.txt" 2>/dev/null; then exit 1; fi

# Monitor record de red: traza time_ms,v_mv de la neurona 1 (no eventos)
"$BIN" network --n 10 --duration 10 --record 1 --out "$OUT_DIR/net_record.csv" >/dev/null
[ "$(head -1 "$OUT_DIR/net_record.csv")" = "time_ms,v_mv" ]
[ "$(wc -l < "$OUT_DIR/net_record.csv")" -eq 101 ]
if "$BIN" network --n 10 --record 99 --out "$OUT_DIR/net_record_bad.csv" 2>/dev/null; then exit 1; fi

# Ruido correlado: corre con fraccion valida y rechaza fuera de [0,1]
"$BIN" network --n 50 --duration 50 --noise-sigma 150 --corr-noise-frac 0.5 --out "$OUT_DIR/net_corr.csv" >/dev/null
[ "$(head -1 "$OUT_DIR/net_corr.csv")" = "time_ms,neuron" ]
if "$BIN" network --n 50 --corr-noise-frac 1.5 --out "$OUT_DIR/net_corr_bad.csv" 2>/dev/null; then exit 1; fi

# Solver por CLI: rk4 en par y midpoint en red corren; nombre invalido no
"$BIN" two --solver rk4 --duration 100 --dt 0.1 --out "$OUT_DIR/two_rk4.csv" >/dev/null
"$BIN" network --n 50 --duration 50 --solver midpoint --out "$OUT_DIR/net_mid.csv" >/dev/null
[ "$(head -1 "$OUT_DIR/net_mid.csv")" = "time_ms,neuron" ]
if "$BIN" network --solver bogus --out "$OUT_DIR/net_solver_bad.csv" 2>/dev/null; then exit 1; fi

# Kernel de eventos: corre en quimica esparsa; basic se rechaza explicito
"$BIN" network --n 100 --duration 200 --conductance 2 --driven-frac 0.05 --inhibitory-conductance 2 --event --out "$OUT_DIR/net_event.csv" >/dev/null
[ "$(head -1 "$OUT_DIR/net_event.csv")" = "time_ms,neuron" ]
if "$BIN" network --n 50 --kind basic --event --out "$OUT_DIR/net_event_bad.csv" 2>/dev/null; then exit 1; fi

# Scripts recuperados de la BD en sandbox (hijo con BD solo lectura)
"$BIN" script-save "$OUT_DIR/soma.db" demo2 examples/vm_synapse_demo.txt >/dev/null
info1=$("$BIN" script-info "$OUT_DIR/soma.db" demo2)
[ "$(echo "$info1" | sed -n 1p)" = "version=1" ]
[ "$(echo "$info1" | sed -n 4p)" = "author=unknown" ]
hash1=$(echo "$info1" | sed -n 2p | cut -d= -f2)
"$BIN" script-save "$OUT_DIR/soma.db" demo2 examples/vm_synapse_demo.txt alice >/dev/null
info2=$("$BIN" script-info "$OUT_DIR/soma.db" demo2)
[ "$(echo "$info2" | sed -n 1p)" = "version=2" ]
[ "$(echo "$info2" | sed -n 3p)" = "parent_hash=$hash1" ]
[ "$(echo "$info2" | sed -n 4p)" = "author=alice" ]
[ "$("$BIN" script-run "$OUT_DIR/soma.db" demo2)" = "20" ]
printf 'JUMP 0\n' > "$OUT_DIR/loop.txt"
"$BIN" script-save "$OUT_DIR/soma.db" bucle "$OUT_DIR/loop.txt" >/dev/null
if "$BIN" script-run "$OUT_DIR/soma.db" bucle 1 2>/dev/null; then exit 1; fi
# Salida larga (>64 KB): antes el padre dejaba de leer, el hijo se
# bloqueaba al escribir y se informaba timeout. Ahora termina bien y la
# salida se recorta con aviso.
printf 'PUSH_CONST 20000\nPUSH_CONST 123456789\nPRINT\nLOOP 1\nHALT\n' > "$OUT_DIR/largo.txt"
"$BIN" script-save "$OUT_DIR/soma.db" largo "$OUT_DIR/largo.txt" >/dev/null
largo_out=$("$BIN" script-run "$OUT_DIR/soma.db" largo 3)
[ "$(printf '%s\n' "$largo_out" | tail -1)" = "[salida recortada]" ]
[ "$(printf '%s\n' "$largo_out" | head -1)" = "1.23457e+08" ]
# Un script del sandbox no puede ejecutar procesos (proceso, nativa 51).
printf 'PUSH_TEXT "echo"\nBUILD_VECTOR 0\nPUSH_TEXT "libre"\nPUSH_CONST 1\nNATIVE_CALL 51 4\nHALT\n' > "$OUT_DIR/herr.txt"
"$BIN" script-save "$OUT_DIR/soma.db" herr "$OUT_DIR/herr.txt" >/dev/null
if "$BIN" script-run "$OUT_DIR/soma.db" herr 3 2>"$OUT_DIR/herr.err"; then exit 1; fi
grep -q "sandbox no puede ejecutar procesos" "$OUT_DIR/herr.err"

echo "CLI OK: LIF 250pA=$spikes spikes, LIF 0pA=0, Izh I=10 $izh_spikes spikes, Izh I=0 0"
echo "CLI OK: two chemical pre=$chem_pre post=$chem_post; basic pre=$basic_pre post=$basic_post"
