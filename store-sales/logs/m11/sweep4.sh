#!/bin/bash
# M11 big: training-data range and recency share. Base = h_500k_bs (A 0.38780 / T1 0.37779).
cd "$(dirname "$0")/../.."
S=0,1,2,3,4,5,6,7
B="--head hurdle --n 500000 --steps 8000 --bs 320 --lr 3e-3"
run() { name=$1; shift; for w in A T1; do .venv/bin/python -I src/models/m11.py $w --seeds $S --name $name $B "$@" > logs/m11/${name}_$w.log 2>&1; done; }
run b_lo500 --lo_min 500 --span 1300 &
run b_rf30 --recent_frac 0.30 &
run b_rf65 --recent_frac 0.65 &
wait
echo M11 SWEEP4 DONE
