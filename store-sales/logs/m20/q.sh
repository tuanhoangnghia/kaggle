#!/bin/bash
cd /home/hoanghia@aims.internal/kaggle/store-sales
H=$1
for W in A T2; do
  .venv/bin/python -I src/models/m20.py $W --head $H --name m20_${H} --n 500000 --steps 8000 --bs 320 --lr 3e-3 --seeds 0,1 > logs/m20/${H}_$W.log 2>&1
done
