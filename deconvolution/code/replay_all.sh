#!/bin/bash
# Re-run Victor's Track C replays to recover the per-step roll-rate traces (gitignored).
cd ${FLY_BRAIN:-$HOME/fly-brain}/fly_brain
PY=${PY:-python}
export OMP_NUM_THREADS=3
for run in "$@"; do
  D=results/rungs/conf_$run/v4.5_s211
  out=${DECONV_WORK:-$HOME/deconv-work}/replays/$run; mkdir -p $out
  [ -f $out/trace.json ] && continue
  cmd=$(cat $D/trackc/trace_command.txt | sed 's#^[^ ]* -m runs.ride#-m runs.ride#; s#/home/s/st/stevejobs/flybrain/fly_brain/##g' | sed -E 's# --probe-rows [^ ]+##; s# --probe-counts-out [^ ]+##; s# --device [^ ]+# --device cpu#' | sed -E "s# --counts-out [^ ]+# --counts-out $out/counts10.npz#; s# --trace [^ ]+# --trace $out/trace.json#")
  brain=$(echo "$cmd" | grep -oE -- '--brain [^ ]+' | cut -d' ' -f2)
  if [ ! -f "$brain" ]; then
    rung=$(basename $brain .npz | cut -d_ -f1); seed=$(basename $brain .npz | cut -d_ -f2 | tr -d s)
    $PY -m brain.variants $rung --seed $seed > $out/variant.log 2>&1
  fi
  echo "[$(date +%T)] $run start" ; $PY $cmd > $out/ride.log 2>&1
  $PY -c "
import numpy as np,sys
a=np.load('$out/counts10.npz')['counts'];b=np.load('$D/trackc/counts10.npz')['counts']
print('$run', a.shape, 'MATCH' if a.shape==b.shape and (a==b).all() else 'MISMATCH')" ; echo "[$(date +%T)] $run done"
done
