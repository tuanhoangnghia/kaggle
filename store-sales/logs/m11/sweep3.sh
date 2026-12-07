#!/bin/bash
cd "$(dirname "$0")/../.."
S=0,1,2,3,4,5,6,7
run() { name=$1; shift; for w in A T1; do .venv/bin/python -I src/models/m11.py $w --seeds $S --name $name "$@" > logs/m11/${name}_$w.log 2>&1; done; }
run h_1m_bs640 --head hurdle --n 1000000 --steps 8000 --bs 640 --lr 4e-3 &
run p_500k_bs --head plain --n 500000 --steps 8000 --bs 320 --lr 3e-3 &
run h_500k_bs_d96 --head hurdle --n 500000 --steps 8000 --bs 320 --lr 3e-3 --d 96 &
wait
echo M11 SWEEP3 DONE
