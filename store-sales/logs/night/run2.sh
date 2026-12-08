#!/bin/bash
cd /home/hoanghia@aims.internal/kaggle/store-sales
S16=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15; S8=0,1,2,3,4,5,6,7
PY=".venv/bin/python -I"
waitpid() { while kill -0 $1 2>/dev/null; do sleep 30; done; }
lane1() { waitpid 1184802
  $PY src/models/m22.py test --head nb --name m22_nb --seeds $S8 > logs/night/m22_nb.log 2>&1
  $PY src/models/m22.py test --head poisson --name m22_poisson --seeds $S8 > logs/night/m22_poisson.log 2>&1
  $PY src/models/m22.py test --head zinb --width 256 --name m22_zinb_w256 --seeds $S8 > logs/night/m22_zinb_w256.log 2>&1; }
lane2() { waitpid 1185476
  $PY src/models/m20.py test --head nb --name m20_nb --n 500000 --steps 8000 --bs 320 --lr 3e-3 --seeds $S16 > logs/night/m20_nb.log 2>&1
  $PY src/models/m20.py test --head poisson --name m20_poisson --n 500000 --steps 8000 --bs 320 --lr 3e-3 --seeds $S16 > logs/night/m20_poisson.log 2>&1
  $PY src/models/m20.py test --head zinb --extra --name m20_zinb_x --n 500000 --steps 8000 --bs 320 --lr 3e-3 --seeds $S8 > logs/night/m20_zinb_x.log 2>&1; }
lane1 & lane2 & wait
echo ALLDONE2
