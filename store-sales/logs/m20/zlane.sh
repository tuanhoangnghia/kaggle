#!/bin/bash
cd /home/hoanghia@aims.internal/kaggle/store-sales
.venv/bin/python -I src/models/m20.py test --head zinb --name $1 --n 500000 --steps 8000 --bs 320 --lr 3e-3 --seeds $2 > logs/m20/$1_test.log 2>&1
