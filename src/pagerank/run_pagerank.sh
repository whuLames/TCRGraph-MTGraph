#!/bin/bash
# Run multi-GPU PageRank
#
# Usage:
#   ./run_pagerank.sh <graph_path> <num_gpus> [num_iters] [damping] [partition]
#
# Examples:
#   ./run_pagerank.sh /data/lj 4 20 0.85 ebp
#   ./run_pagerank.sh /data/lj 4 20 0.85 file    # reads lj.part.4

set -e

GRAPH_PATH=${1:?"Usage: $0 <graph_path> <num_gpus> [num_iters] [damping] [partition]"}
NUM_GPUS=${2:?"Usage: $0 <graph_path> <num_gpus> [num_iters] [damping] [partition]"}
NUM_ITERS=${3:-20}
DAMPING=${4:-0.85}
PARTITION=${5:-ebp}

BIN="./pagerank_multigpu"

if [ ! -f "$BIN" ]; then
    echo "Binary not found, building..."
    make
fi

echo "========================================"
echo "Graph     : $GRAPH_PATH"
echo "GPUs      : $NUM_GPUS"
echo "Iterations: $NUM_ITERS"
echo "Damping   : $DAMPING"
echo "Partition : $PARTITION"
echo "========================================"

mpirun --allow-run-as-root -n "$NUM_GPUS" "$BIN" \
    "$GRAPH_PATH" "$NUM_ITERS" "$DAMPING" "--partition=$PARTITION"
