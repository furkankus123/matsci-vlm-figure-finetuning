#!/usr/bin/env bash
# R2-8k (size-matched to R1) and R2-shuffled (deranged images) controls, 3 seeds each; seed comparisons after each run.
cd /c/Users/Furkan/PycharmProjects/matsci-vlm
PY=.venv/Scripts/python
cmp() {  # cmp <out> <title> <run> <base> [extra args]
  local out=$1 title=$2 run=$3 base=$4; shift 4
  [ -f $run/rot3/summary.md ] && [ -f $base/rot3/summary.md ] || return 0
  echo "== $title" >> $out
  $PY scripts/compare_runs.py $run --base $base --subset "" --rotations 0 1 2 3 "$@" >> $out 2>&1
}
analyze() {
  for mode in circular mean; do
    a=""; [ $mode = circular ] && a="--circular"
    f=results/controls_$mode.txt; : > $f
    for p in "42 results/r1_cephalo results/r2_20k" "43 results/r1_cephalo_s43 results/r2_matscifig_20k_s43" "44 results/r1_cephalo_s44 results/r2_matscifig_20k_s44"; do
      set -- $p; s=$1; r1=$2; r2=$3; suf=""; [ $s != 42 ] && suf="_s$s"
      k=results/r2_matscifig_8k$suf; z=results/r2shuf_matscifig_20k$suf
      cmp $f "R2-8k s$s vs R1 s$s ($mode rot0-3)" $k $r1 $a
      cmp $f "R2-8k s$s vs R2 s$s ($mode rot0-3)" $k $r2 $a
      cmp $f "R2shuf s$s vs R2 s$s ($mode rot0-3)" $z $r2 $a
      cmp $f "R2shuf s$s vs R1 s$s ($mode rot0-3)" $z $r1 $a
      cmp $f "R2shuf s$s vs base ($mode rot0-3)" $z results/rot_3b $a
    done
  done
  echo "[$(date +%H:%M)] analysis written"
}
nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,power.limit,clocks.sm,utilization.gpu,memory.used --format=csv,noheader -l 10 >> results/gpu_telemetry.csv 2>&1 & TP=$!
for name in r2_matscifig_8k r2_matscifig_8k_s43 r2_matscifig_8k_s44 r2shuf_matscifig_20k r2shuf_matscifig_20k_s43 r2shuf_matscifig_20k_s44; do
  bash scripts/run_seeds.sh $name || { kill $TP; echo "[$(date +%H:%M)] $name failed, queue stopped"; exit 1; }
  analyze
done
kill $TP
echo "[$(date +%H:%M)] queue done"
