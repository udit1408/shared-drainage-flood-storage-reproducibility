#!/bin/bash
# X-GUR design storm on case c4 (lock amendments A2, A3): 0/A/W/AB/P x free/bankfull = 10 runs, after X-GUR-OBS.
# Replaces the c3 X-GUR queue (claude_gurugram_design_20261103, stopped; its finished benign 0 is kept as a c3-vs-c4 check).
N=$PROJECT/projects/claude_gurugram_design_c4_20261103; E=$PROJECT/projects/gurugram_dss_v5/engine_5edbc09/src
DONE=$PROJECT/projects/claude_gurugram_obs_20261103/OBS_QUEUE_DONE
until [ -e $DONE ]; do sleep 60; done
if grep -q STOPPED $DONE; then echo "X-GUR-OBS stopped on c4; not starting the design runs" > $N/QUEUE_NOT_STARTED; exit 1; fi
# wait for any of our python workers (anchored: stale shell wait-loops elsewhere mention run_case.py)
while pgrep -f "^[^ ]*python[^ ]* (-u )?[^ ]*(irs_worker|obs_worker|run_case)\.py" >/dev/null; do sleep 60; done
for spec in "benign 0" "benign A" "benign W" "benign AB" "benign P" "adverse 0" "adverse A" "adverse W" "adverse AB" "adverse P"; do
  set -- $spec
  if [ -e $N/runs/gurugram_B_R1.9_IRS_$1_$2_FULL_liberty/summary.json ]; then echo "skip $1 $2: full output exists"; continue; fi
  cd $N && env FLOODASTRA_SRC=$E PYTHONPATH=$E FLOODASTRA_METAL_SOIL_RECOVERY=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout --signal=TERM --kill-after=30s 18000s $PROJECT/projects/gurugram_dss_v5/.venv/bin/python -u $N/irs_worker.py $1 $2 > $N/irs_$1_$2.log 2>&1
done
date -u +%FT%TZ > $N/QUEUE_DONE
