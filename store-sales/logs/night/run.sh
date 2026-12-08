#!/bin/bash
cd /home/hoanghia@aims.internal/kaggle/store-sales
S16=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
PY=".venv/bin/python -I"
waitpid() { while kill -0 $1 2>/dev/null; do sleep 30; done; }
lane1() { waitpid $1
  $PY src/models/m22.py test --head nb --name m22_nb --seeds $S16 > logs/night/m22_nb.log 2>&1
  $PY src/models/m22.py test --head poisson --name m22_poisson --seeds $S16 > logs/night/m22_poisson.log 2>&1
  $PY src/models/m22.py test --head zinb --width 256 --name m22_zinb_w256 --seeds $S16 > logs/night/m22_zinb_w256.log 2>&1; }
lane2() { waitpid $1
  $PY src/models/m20.py test --head nb --name m20_nb --n 500000 --steps 8000 --bs 320 --lr 3e-3 --seeds $S16 > logs/night/m20_nb.log 2>&1
  $PY src/models/m20.py test --head poisson --name m20_poisson --n 500000 --steps 8000 --bs 320 --lr 3e-3 --seeds $S16 > logs/night/m20_poisson.log 2>&1
  $PY src/models/m20.py test --head zinb --extra --name m20_zinb_x --n 500000 --steps 8000 --bs 320 --lr 3e-3 --seeds $S16 > logs/night/m20_zinb_x.log 2>&1; }
lane3() {
  $PY src/models/m25.py test --head zinb --name m25_zinb --seeds $S16 > logs/night/m25_zinb.log 2>&1
  $PY src/models/m25.py test --head zinb --lo_min 1461 --name m25_zinb17 --seeds $S16 > logs/night/m25_zinb17.log 2>&1
  $PY src/models/m25.py test --head nb --name m25_nb --seeds $S16 > logs/night/m25_nb.log 2>&1; }
lane1 $1 & lane2 $2 & lane3 & wait
echo ALLDONE
