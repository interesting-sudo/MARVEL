#!/bin/bash
set -e
cd /home/dingzhili2026/research_ws/MARVEL
export PATH=/home/dingzhili2026/miniconda3/bin:$PATH

run() {
  tag=$1; mode=$2; mapdir=$3; rad=${4:-18}
  MARVEL_INIT_SENSOR_SCALE=1.15 MARVEL_MAP_DIR=$mapdir \
  MARVEL_COORD_OVERLAP_WEIGHT=40 MARVEL_COORD_MAX_DETOUR_RATIO=1.1 \
  MARVEL_COORD_TABU_WAYPOINT_STEPS=2 MARVEL_COORD_SEPARATION_WEIGHT=200 \
  MARVEL_COORD_SEPARATION_RADIUS=$rad MARVEL_COORD_SEPARATION_REDUCE=min \
  OMP_NUM_THREADS=1 conda run -n marvel_repro python run_overlap_experiment.py \
    --mode $mode --episodes 100 --workers 10 --n-agents 16 --fov 120 --sensor-range 10 \
    --seed 20261127 --output results/overlap_coord/n16/$tag.jsonl
  echo "done $tag"
}

run n16_off90 off maps_test
run n16_full90 full maps_test 18
run n16_off127 off maps_127
run n16_full127 full maps_127 18
