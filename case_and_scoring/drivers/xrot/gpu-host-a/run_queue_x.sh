#!/bin/bash
# X-JKT / X-ROT queue (locks A21, A22). Reads queue_x.txt line by line each time (so lines can be moved to another
# host), skips any run whose test300 or full folder exists (never overwrites), gates each run on 300 steps, then
# runs the full event. Usage (GPU host A, via gflow): gpu --bg --project floodastra --name xrot-xjkt --time 72:00:00 bash run_queue_x.sh gpu-host-a
HOST=${1:-gpu-host-a}
P=$PROJECT/projects/claude_xrot_xjkt_20261107; C=$P/irs_global
E=$PROJECT/projects/codex_metal_soil_5edbc09/engine/src
PY=$PROJECT/projects/gurugram_dss_v5/.venv/bin/python
COMMON="B --release R1.9 --host $HOST --backend cupy --max-dt 10 --cfl 0.65 --order 2 --infiltration lulc --soil-init 0 --diag --line-snapshot-s 900 --series-s 900"
declare -A CITY_ARGS=(
  [rotterdam]="--init-level-npy derived/rotterdam/init_level.npy --zone-lines derived/rotterdam/zone_lines_xrot.npz --level-groups derived/rotterdam/level_groups_xrot.npz"
  [jakarta_pluit]="--init-level-npy derived/jakarta_pluit/init_level.npy --zone-lines derived/jakarta_pluit/zone_lines_xjkt.npz --level-groups derived/jakarta_pluit/level_groups_xjkt.npz"
)
mkdir -p $P/status $P/logs
st() { printf '{"run": "%s", "state": "%s", "utc": "%s", "note": "%s"}\n' "$1" "$2" "$(date -u +%FT%TZ)" "$3" > $P/status/$1.json; }
cd $C || exit 1
while true; do
  line=""
  while IFS='|' read -r id city ev pumps tag extra; do
    id=$(echo $id); [[ -z $id || $id == \#* ]] && continue
    city=$(echo $city); ev=$(echo $ev); pumps=$(echo $pumps); tag=$(echo $tag); extra=$(echo $extra)
    D=derived/$city/runs; T=$D/${city}_B_R1.9_${ev}_${id}-t300_$HOST; F=$D/${city}_B_R1.9_${ev}_${id}-full_$HOST
    [ -e "$T" ] || [ -e "$F" ] || [ -e $P/status/$id.json ] && continue
    line=1; break
  done < $P/queue_x.txt
  [ -z "$line" ] && break
  ST=""; static=derived/$city/static.npz
  if [ "$tag" != "-" ]; then ST="--static-tag $tag"; static=derived/$city/static$tag.npz; fi
  [ "$extra" == "-" ] && extra=""
  ARGS="$city $COMMON ${CITY_ARGS[$city]} --event $ev --pumps $pumps $ST $extra"
  st $id TEST300_RUNNING ""
  timeout --signal=TERM --kill-after=30s 3600s env FLOODASTRA_SRC=$E PYTHONPATH=$E OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    $PY -u case/run_city.py $ARGS --tag _${id}-t300 --max-steps 300 > $P/logs/$id.test300.log 2>&1
  rc=$?; if [ $rc -ne 0 ]; then st $id TEST300_FAILED "rc=$rc"; continue; fi
  if ! $PY -I $P/gate_x.py $T $pumps $static > $P/logs/$id.gate.json 2>&1; then st $id GATE_FAILED "see logs/$id.gate.json"; continue; fi
  st $id FULL_RUNNING "gate pass"
  timeout --signal=TERM --kill-after=30s 86400s env FLOODASTRA_SRC=$E PYTHONPATH=$E OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    $PY -u case/run_city.py $ARGS --tag _${id}-full > $P/logs/$id.full.log 2>&1
  rc=$?; if [ $rc -eq 0 ]; then st $id FULL_COMPLETE ""; else st $id FULL_FAILED "rc=$rc"; fi
done
printf '{"run": "all", "state": "QUEUE_DONE", "host": "%s", "utc": "%s"}\n' "$HOST" "$(date -u +%FT%TZ)" > $P/status/QUEUE_DONE_$HOST.json
