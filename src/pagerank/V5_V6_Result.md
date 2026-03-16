# V5 & V6 Performance Benchmark Results

## Environment

- **GPUs**: 8x Tesla V100-SXM2-32GB (NVLink)
- **CUDA**: 12.8, Driver 570.195.03
- **Architecture**: sm_70
- **Iterations**: 100
- **Damping**: 0.85
- **Partition**: Edge-Balanced Partition (EBP)
- **Baseline**: V4 (CUDA IPC + cudaMemcpyPeerAsync, sequential comm/comp)

## Datasets

| Dataset | Vertices | Edges | Type |
|---------|----------|-------|------|
| cit-Patents | 3.77M | 16.5M | Citation network |
| soc-sinaweibo | 58.7M | 522M | Social network (power-law) |
| soc-twitter | 21.4M | 530M | Social network |
| uk-2005 | 39.5M | 1.57B | Web graph |
| webbase-2001 | 118M | 1.71B | Web graph |

## Results (Wall-clock total, 100 iterations, ms)

### Raw Data

| Dataset | GPUs | V4 (ms) | V5 (ms) | V6 (ms) | V5 Speedup | V6 Speedup |
|---------|------|---------|---------|---------|------------|------------|
| cit-Patents | 2 | 173.78 | 97.52 | 98.77 | 1.78x | 1.76x |
| cit-Patents | 4 | 117.36 | 106.35 | 87.77 | 1.10x | 1.34x |
| cit-Patents | 8 | 324.43 | 312.72 | 315.17 | 1.04x | 1.03x |
| soc-sinaweibo | 2 | 4239.49 | 4058.16 | 4073.34 | 1.04x | 1.04x |
| soc-sinaweibo | 4 | 2205.40 | 2176.67 | 2862.23 | 1.01x | 0.77x |
| soc-sinaweibo | 8 | 4166.32 | 4475.55 | 5521.21 | 0.93x | 0.75x |
| soc-twitter | 2 | 2111.06 | 1489.39 | 1560.60 | 1.42x | 1.35x |
| soc-twitter | 4 | 1460.12 | 1134.79 | 922.63 | 1.29x | 1.58x |
| soc-twitter | 8 | 1375.33 | 1048.89 | 782.26 | 1.31x | 1.76x |
| uk-2005 | 2 | 998.56 | 946.28 | 952.13 | 1.06x | 1.05x |
| uk-2005 | 4 | 545.05 | 507.45 | 517.13 | 1.07x | 1.05x |
| uk-2005 | 8 | 475.39 | 389.24 | 395.69 | 1.22x | 1.20x |
| webbase-2001 | 2 | 1465.25 | 1406.55 | 1412.43 | 1.04x | 1.04x |
| webbase-2001 | 4 | 841.58 | 779.21 | 785.22 | 1.08x | 1.07x |
| webbase-2001 | 8 | 1180.55 | 978.12 | 947.51 | 1.21x | 1.25x |

### Average ms/iter

| Dataset | GPUs | V4 | V5 | V6 |
|---------|------|------|------|------|
| cit-Patents | 2 | 1.738 | 0.975 | 0.988 |
| cit-Patents | 4 | 1.174 | 1.063 | 0.878 |
| cit-Patents | 8 | 3.244 | 3.127 | 3.152 |
| soc-sinaweibo | 2 | 42.395 | 40.582 | 40.733 |
| soc-sinaweibo | 4 | 22.054 | 21.767 | 28.622 |
| soc-sinaweibo | 8 | 41.663 | 44.756 | 55.212 |
| soc-twitter | 2 | 21.111 | 14.894 | 15.606 |
| soc-twitter | 4 | 14.601 | 11.348 | 9.226 |
| soc-twitter | 8 | 13.753 | 10.489 | 7.823 |
| uk-2005 | 2 | 9.986 | 9.463 | 9.521 |
| uk-2005 | 4 | 5.450 | 5.075 | 5.171 |
| uk-2005 | 8 | 4.754 | 3.892 | 3.957 |
| webbase-2001 | 2 | 14.653 | 14.066 | 14.124 |
| webbase-2001 | 4 | 8.416 | 7.792 | 7.852 |
| webbase-2001 | 8 | 11.806 | 9.781 | 9.475 |

## Analysis

### V5 (Local/Remote Edge Separation)

- **12/15 scenarios show improvement** over V4.
- Best case: cit-Patents 2GPU **1.78x speedup**. The small graph has high communication-to-computation ratio, so overlapping local edges with communication yields large benefit.
- Consistent gains on soc-twitter (1.31x-1.42x), uk-2005 (1.06x-1.22x), webbase-2001 (1.04x-1.21x).
- Gains increase with GPU count on uk-2005 and webbase-2001 (more cross-partition communication to overlap).
- **Only regression**: soc-sinaweibo 8GPU (0.93x) -- the power-law degree distribution concentrates most edges locally, leaving little communication to overlap; the extra atomicAdd overhead and kernel launch overhead dominate.

### V6 (Chunked Pipeline by Source Rank)

- **Polarized results**: excellent on some graphs, poor on others.
- **Best performance**: soc-twitter 8GPU achieves **1.76x speedup** (the highest across all tests), and V6 outperforms V5 at 4GPU (1.58x vs 1.29x) and 8GPU (1.76x vs 1.31x).
- **Worst performance**: soc-sinaweibo 4GPU (0.77x) and 8GPU (0.75x), significantly worse than both V4 and V5.

### soc-sinaweibo Regression Analysis

soc-sinaweibo is a Sina Weibo social network graph (58.7M vertices, 522M edges) with highly skewed power-law degree distribution. V6's per-rank CSR decomposition introduces:

1. **Kernel launch overhead**: 2 * nranks extra launches per iteration (16 for 8 GPUs). Each per-rank CSR is sparse, making launches overhead-dominated.
2. **atomicAdd contention**: High-degree hub nodes receive atomicAdd from up to nranks separate kernels, increasing contention on L2-cached addresses.
3. **Diminished pipeline benefit**: With power-law skew, most edges are local; the per-source-rank pipeline offers little overlap for the few remote edges.
4. **Memory overhead**: 8 separate row_ptr arrays + 8 sets of warp_map/warp_start increase cache pressure.

### Version Selection Guide

| Scenario | Best Version | Reason |
|----------|-------------|--------|
| 2 GPUs, any graph | **V5** | Stable improvement, low overhead |
| 4-8 GPUs, balanced graph (soc-twitter, webbase-2001) | **V6** | Pipeline overlap scales with GPU count |
| 4-8 GPUs, power-law skewed graph (soc-sinaweibo) | **V4 or V5** | V6 overhead exceeds pipeline benefit |
| Small graph, few GPUs (cit-Patents, 2GPU) | **V5** | Communication-dominated, simple overlap suffices |
| Large web graph (uk-2005) | **V5** | Consistent gains; V6 marginally worse due to extra overhead |

### Key Takeaways

1. **V5 is the safest upgrade from V4**: positive in 12/15 scenarios, never more than 7% slower in the worst case.
2. **V6 excels when cross-partition traffic is balanced and substantial** (soc-twitter): the per-source-rank pipeline enables fine-grained overlap that compounds with more GPUs.
3. **V6 should be avoided on power-law graphs with many GPUs**: the nranks-proportional overhead (kernel launches, atomicAdd, memory) outweighs the pipeline benefit when edges are concentrated locally.
4. **8-GPU scaling remains challenging**: even V5/V6 show diminishing returns or regression on 8 GPUs for small/skewed graphs (cit-Patents, soc-sinaweibo), indicating that communication volume dominates at high GPU counts for these workloads.
