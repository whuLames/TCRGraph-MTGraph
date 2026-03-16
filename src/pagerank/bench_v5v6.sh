#!/bin/bash
# Benchmark V4 vs V5 vs V6 on all datasets with 2/4/8 GPUs
export PATH=/usr/local/cuda-11.7/bin:$PATH

DATA_DIR="/root/Project/GraphData/csrdata"
BIN_DIR="/root/Project/MTGraph/src/pagerank"
ITERS=100

DATASETS=("cit-Patents" "soc-sinaweibo" "soc-twitter" "uk-2005" "webbase-2001")
GPUS=(2 4 8)
VERSIONS=("v4:pagerank_multigpu_v4" "v5:pagerank_multigpu_v5" "v6:pagerank_multigpu_v6")

echo "dataset,version,gpus,total_ms,avg_ms_per_iter"

for ds in "${DATASETS[@]}"; do
    graph_path="$DATA_DIR/$ds"
    if [ ! -f "$graph_path/csr_vlist.bin" ]; then
        echo "# SKIP: $ds not found"
        continue
    fi
    for ngpu in "${GPUS[@]}"; do
        for ver_bin in "${VERSIONS[@]}"; do
            ver="${ver_bin%%:*}"
            bin="${ver_bin##*:}"
            bin_path="$BIN_DIR/$bin"
            if [ ! -f "$bin_path" ]; then
                echo "# SKIP: $bin not found"
                continue
            fi

            # Run and extract timing
            output=$(mpirun --allow-run-as-root -np $ngpu "$bin_path" "$graph_path" $ITERS 2>&1)

            # Extract total and avg from "Wall-clock total" line
            total_ms=$(echo "$output" | grep "Wall-clock total" | sed 's/.*: *\([0-9.]*\) ms.*/\1/')
            avg_ms=$(echo "$output" | grep "Wall-clock total" | sed 's/.*avg *\([0-9.]*\) ms.*/\1/')

            if [ -z "$total_ms" ]; then
                echo "$ds,$ver,$ngpu,ERROR,ERROR"
                echo "# ERROR output: $(echo "$output" | tail -5)" >&2
            else
                echo "$ds,$ver,$ngpu,$total_ms,$avg_ms"
            fi
        done
    done
done
