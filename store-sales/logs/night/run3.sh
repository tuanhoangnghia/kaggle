#!/bin/bash
cd /home/hoanghia@aims.internal/kaggle/store-sales
S8=0,1,2,3,4,5,6,7; S16=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15; PY=".venv/bin/python -I"
$PY src/models/m22.py test --head bins --name m22_bins --seeds $S8 > logs/night/m22_bins.log 2>&1 &
$PY src/models/m22.py test --head poisson --lo_min 1461 --name m22_poisson17 --seeds $S8 > logs/night/m22_poisson17.log 2>&1 &
$PY src/models/m20.py test --head poisson --lo_min 1461 --name m20_poisson17 --n 500000 --steps 8000 --bs 320 --lr 3e-3 --seeds $S16 > logs/night/m20_poisson17.log 2>&1 &
wait; echo ALLDONE3
