#!/bin/bash
cd "$(dirname "$0")/../.."
S=0,1,2,3,4,5,6,7
run() { name=$1; shift; for w in A T1; do .venv/bin/python -I src/models/m11.py $w --seeds $S --name $name "$@" > logs/m11/${name}_$w.log 2>&1; done; }
run h_500k --head hurdle --n 500000 --steps 16000 &
run h_500k_bs --head hurdle --n 500000 --steps 8000 --bs 320 --lr 3e-3 &
run h_200k_d96 --head hurdle --n 200000 --steps 8000 --d 96 &
run p_200k_d96 --head plain --n 200000 --steps 8000 --d 96 &
wait
echo M11 SWEEP2 DONE
