#!/bin/bash
# M9 sweep 1: shorter training / stronger regularisation. Each config on A and T1.
cd "$(dirname "$0")/../.."
run() { name=$1; shift; for w in A T1; do .venv/bin/python -I src/models/m9.py $w --name $name "$@" > logs/m9/${name}_$w.log 2>&1; done; }
run s1_st3k      --steps 3000 &
run s1_st3k_d3   --steps 3000 --drop 0.3 --wd 0.01 &
run s1_st3k_tau  --steps 3000 --tau 365 &
wait
run s1_st3k_L64  --steps 3000 --L 64 &
run s1_st3k_sm   --steps 3000 --hid 192 --ch 32 &
run s1_st1500    --steps 1500 &
wait
echo SWEEP1 DONE
