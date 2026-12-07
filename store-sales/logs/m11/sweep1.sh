#!/bin/bash
cd "$(dirname "$0")/../.."
S=0,1,2,3,4,5,6,7
run() { name=$1; shift; for w in A T1; do .venv/bin/python -I src/models/m11.py $w --seeds $S --name $name "$@" > logs/m11/${name}_$w.log 2>&1; done; }
run h_big --head hurdle --n 200000 --steps 8000 &
run h_recent --head hurdle --recent_frac 0.75 &
run h_span --head hurdle --span 1500 &
run p_d96 --head plain --d 96 &
wait
echo M11 SWEEP1 DONE
