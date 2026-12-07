#!/bin/bash
# M10 sweep 1 on A and T1 (2 seeds each to reduce noise)
cd "$(dirname "$0")/../.."
run() { name=$1; shift; for w in A T1; do .venv/bin/python -I src/models/m10.py $w --seeds 0,1 --name $name "$@" > logs/m10/${name}_$w.log 2>&1; done; }
( run t_base ; run t_step2 --step 2 ; run t_tau --tau 365 ; run t_hurdle --hurdle ) &
( run t_d128 --d 128 --drop 0.1 ; run t_st3k --steps 3000 ; run t_st12k --steps 12000 ; run t_nb4 --nblocks 4 ) &
wait
echo M10 SWEEP1 DONE
