#!/bin/zsh
# Surat IRS design: adverse 0, A, AB then benign 0, A, AB on the Mac, one job at a time (W reuses existing runs).
# Each controller waits for a free ~/GPU_SLOTS (after the Surat B/AB controller releases it), then gates and runs its arms.
W=$PROJECT
export FLOODASTRA_SRC=$W/bridge/runtime_snapshots/engine_5edbc09/src FLOODASTRA_CASE_SRC=$W/irs_surat-codex-paper-policy/case
export PYTHONPATH=$FLOODASTRA_SRC:$FLOODASTRA_CASE_SRC VIRTUAL_ENV=$W/.venv
D=$W/bridge/research_execution_20261103_irs_design
cd $D && $W/.venv/bin/python -u dispatch_irs.py --backend mlx --arms 0 A AB --mac-lock >> controller_adverse.log 2>&1
cd $D/benign && $W/.venv/bin/python -u dispatch_irs.py --backend mlx --arms 0 A AB --mac-lock >> controller_benign.log 2>&1
