#!/bin/bash
# usage: lane.sh <head> <seeds> <windows...>
cd /home/hoanghia@aims.internal/kaggle/store-sales
H=$1; S=$2; shift 2
for W in "$@"; do
  .venv/bin/python -I src/models/m20.py $W --head $H --name m20_${H} --n 500000 --steps 8000 --bs 320 --lr 3e-3 --seeds $S > logs/m20/${H}_${W}_full.log 2>&1
done
