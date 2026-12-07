#!/bin/bash
# Train the 8 M10 variants (2 seeds each) on the full history for the test window.
cd "$(dirname "$0")/../.."
run() { name=$1; shift; .venv/bin/python -I src/models/m10.py test --seeds 0,1 --name $name "$@" > logs/m10/${name}_test.log 2>&1; }
( run t_base ; run t_step2 --step 2 ; run t_tau --tau 365 ; run t_hurdle --hurdle ) &
( run t_d128 --d 128 --drop 0.1 ; run t_st3k --steps 3000 ; run t_st12k --steps 12000 ; run t_nb4 --nblocks 4 ) &
wait
echo COMMITTEE TEST DONE
