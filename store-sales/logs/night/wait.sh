#!/bin/bash
cd /home/hoanghia@aims.internal/kaggle/store-sales
while true; do for m in m22_zinb17 m20_zinb17 m22_nb m22_poisson m22_zinb_w256 m20_nb m20_poisson m20_zinb_x m25_zinb m25_zinb17 m25_nb m23_poisson m23_tw15 m23_tw_recent m25_zinb_L56 m22_bins m22_poisson17 m20_poisson17; do if [ -f preds/$m/test.npy ] && ! grep -qx "DONE $m" logs/night/_seen; then echo "DONE $m" >> logs/night/_seen; echo "DONE $m"; exit 0; fi; done; for f in logs/night/*.log logs/m22/zinb17_test.log logs/m20/zinb17_test.log; do if grep -qE "Traceback|Killed|out of memory" "$f" && ! grep -qx "ERR $f" logs/night/_seen; then echo "ERR $f" >> logs/night/_seen; echo "ERR $f"; tail -3 $f; exit 0; fi; done
if grep -q ALLDONE3 logs/night/run3.out && grep -q CPUDONE logs/night/cpu.out && ! pgrep -f "m25.py|m22.py|m20.py" >/dev/null; then echo "ALL QUEUES FINISHED"; exit 0; fi
sleep 30; done
