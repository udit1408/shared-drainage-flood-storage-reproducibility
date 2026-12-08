#!/bin/zsh
# Lock A8 (rule v3): Surat IRS design adverse arms A and AB on the Mac, one job, held arms do not stop the queue.
export FLOODASTRA_SRC=$PROJECT/bridge/runtime_snapshots/engine_5edbc09/src FLOODASTRA_CASE_SRC=$PROJECT/irs_surat-codex-paper-policy/case
export PYTHONPATH=$FLOODASTRA_SRC:$FLOODASTRA_CASE_SRC VIRTUAL_ENV=$PROJECT/.venv
cd $PROJECT/bridge/research_execution_20261103_irs_design && $PROJECT/.venv/bin/python -u dispatch_irs_v3.py --backend mlx --arms A AB --mac-lock >> controller_adverse_v3.log 2>&1
