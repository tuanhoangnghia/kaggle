#!/bin/bash
cd /home/hoanghia@aims.internal/kaggle/store-sales
PY=".venv/bin/python -I"
$PY src/models/m23.py test --obj poisson --name m23_poisson --seeds 3 --threads 10 > logs/night/m23_poisson.log 2>&1
$PY src/models/m23.py test --power 1.5 --name m23_tw15 --seeds 3 --threads 10 > logs/night/m23_tw15.log 2>&1
$PY src/models/m23.py test --first_date 2016-06-01 --name m23_tw_recent --seeds 3 --threads 10 > logs/night/m23_tw_recent.log 2>&1
echo CPUDONE
