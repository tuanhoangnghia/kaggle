#!/bin/bash
# usage: proc.sh <model> <log_no> <desc>
cd /home/hoanghia@aims.internal/kaggle/store-sales
m=$1; PY=".venv/bin/python -I"
$PY src/candidate.py $m --write > logs/night/cand_$m.out 2>&1 || { echo "cand failed $m"; exit 1; }
$PY -c "
import pandas as pd; d=pd.read_csv('submissions/cand_$m.csv'); assert len(d)==28512 and d.sales.notna().all() and (d.sales>=0).all(); print('valid', d.sales.mean())"
L=$($PY experiments/night_eval.py -0.3 cand_$m.csv 2>&1 | tail -1); echo "$L"
d=$(echo "$L" | sed -E 's/.*d032 ([0-9.]+) dmin ([0-9.]+).*/d032 \1, dmin \2/')
e=$(echo "$L" | sed -E 's/.*LB est ([0-9.]+) \/ ([0-9.]+) \/ ([0-9.]+).*/\2 (\1-\3)/')
g=$(echo "$L" | sed -E 's/.*joint gain (.*) \(w.*/\1/')
$PY logs/night/addrow.py "$2" "cand_$m.csv" "$3; $d; est via q=c/d^2 calib (experiments/night_eval.py); joint gain est $g" "$e"
tail -1 logs/submissions.csv | cut -c1-200
