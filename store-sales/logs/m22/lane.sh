#!/bin/bash
cd /home/hoanghia@aims.internal/kaggle/store-sales
H=$1; shift
S8=0,1,2,3,4,5,6,7; S16=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
for W in "$@"; do
  S=$S8; [ "$W" = test ] && S=$S16
  .venv/bin/python -I src/models/m22.py $W --head $H --name m22_${H} --seeds $S > logs/m22/${H}_${W}.log 2>&1
done
