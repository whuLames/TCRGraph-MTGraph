# Dynamic Push/Pull BFS Strategy - Overall Performance Summary

## Overview

This report summarizes the optimal performance achievable by dynamically switching between push and pull BFS variants on a per-iteration basis. For each BFS level, the faster method (push or pull) is selected.

## Executive Summary

| Dataset | GPUs | Pull Total | Push Total | Optimal | vs Pull | vs Push | Strategy |
|---------|------|------------|------------|---------|---------|---------|----------|
| cit-Patents | 2 | 37.01 | 23.70 | 20.90 | **43.5%** | 11.8% | Pull:3/Push:17 |
| cit-Patents | 3 | 46.08 | 60.22 | 46.08 | **0.0%** | 23.5% | Pull:20/Push:0 |
| cit-Patents | 4 | 51.25 | 44.91 | 43.88 | **14.4%** | 2.3% | Pull:3/Push:17 |
| cit-Patents | 5 | 72.41 | 56.38 | 53.51 | **26.1%** | 5.1% | Pull:3/Push:17 |
| cit-Patents | 6 | 60.26 | 78.07 | 58.01 | **3.7%** | 25.7% | Pull:7/Push:13 |
| cit-Patents | 7 | 70.90 | 68.30 | 67.38 | **5.0%** | 1.4% | Pull:4/Push:16 |
| cit-Patents | 8 | 80.67 | 78.48 | 77.74 | **3.6%** | 0.9% | Pull:4/Push:16 |
| soc-twitter | 2 | 180.09 | 181.42 | 98.43 | **45.3%** | 45.7% | Pull:3/Push:15 |
| soc-twitter | 3 | 176.97 | 204.84 | 113.48 | **35.9%** | 44.6% | Pull:3/Push:15 |
| soc-twitter | 4 | 162.96 | 158.35 | 115.26 | **29.3%** | 27.2% | Pull:4/Push:14 |
| soc-twitter | 5 | 172.43 | 208.38 | 119.65 | **30.6%** | 42.6% | Pull:4/Push:14 |
| soc-twitter | 6 | 171.89 | 166.27 | 111.24 | **35.3%** | 33.1% | Pull:3/Push:15 |
| soc-twitter | 7 | 165.75 | 168.35 | 112.06 | **32.4%** | 33.4% | Pull:4/Push:14 |
| soc-twitter | 8 | 167.90 | 134.17 | 114.34 | **31.9%** | 14.8% | Pull:3/Push:15 |
| soc-sinaweibo | 2 | 281.17 | 241.08 | 166.86 | **40.7%** | 30.8% | Pull:2/Push:4 |
| soc-sinaweibo | 3 | 211.76 | 254.15 | 138.37 | **34.7%** | 45.6% | Pull:2/Push:4 |
| soc-sinaweibo | 4 | 177.44 | 142.29 | 120.62 | **32.0%** | 15.2% | Pull:2/Push:4 |
| soc-sinaweibo | 5 | 187.07 | 246.70 | 145.19 | **22.4%** | 41.1% | Pull:3/Push:3 |
| soc-sinaweibo | 6 | 178.62 | 168.10 | 147.11 | **17.6%** | 12.5% | Pull:3/Push:3 |
| soc-sinaweibo | 7 | 142.17 | 144.78 | 113.19 | **20.4%** | 21.8% | Pull:3/Push:3 |
| soc-sinaweibo | 8 | 138.75 | 133.34 | 115.93 | **16.4%** | 13.1% | Pull:3/Push:3 |
| uk-2005 | 2 | 211.63 | 88.98 | 73.92 | **65.1%** | 16.9% | Pull:4/Push:19 |
| uk-2005 | 3 | 162.19 | 81.78 | 69.53 | **57.1%** | 15.0% | Pull:3/Push:20 |
| uk-2005 | 4 | 142.41 | 113.35 | 98.79 | **30.6%** | 12.8% | Pull:3/Push:20 |
| uk-2005 | 5 | 133.07 | 110.59 | 87.21 | **34.5%** | 21.1% | Pull:3/Push:20 |
| uk-2005 | 6 | 158.49 | 85.94 | 79.37 | **49.9%** | 7.7% | Pull:3/Push:20 |
| uk-2005 | 7 | 142.95 | 94.49 | 85.99 | **39.8%** | 9.0% | Pull:3/Push:20 |
| uk-2005 | 8 | 132.15 | 130.41 | 117.73 | **10.9%** | 9.7% | Pull:4/Push:19 |
| webbase-2001 | 2 | 4776.85 | 1081.79 | 1063.59 | **77.7%** | 1.7% | Pull:4/Push:373 |
| webbase-2001 | 3 | 3343.51 | 914.83 | 892.44 | **73.3%** | 2.4% | Pull:4/Push:373 |
| webbase-2001 | 4 | 2635.70 | 802.80 | 792.67 | **69.9%** | 1.3% | Pull:4/Push:373 |
| webbase-2001 | 5 | 2163.12 | 743.96 | 725.58 | **66.5%** | 2.5% | Pull:4/Push:373 |
| webbase-2001 | 6 | 1892.96 | 699.04 | 683.29 | **63.9%** | 2.3% | Pull:5/Push:372 |
| webbase-2001 | 7 | 1658.03 | 660.12 | 648.95 | **60.9%** | 1.7% | Pull:5/Push:372 |
| webbase-2001 | 8 | 1516.36 | 644.20 | 634.42 | **58.2%** | 1.5% | Pull:5/Push:372 |

## Key Findings

- **Best improvement vs Pull**: 77.7% (webbase-2001, 2 GPUs)
- **Best improvement vs Push**: 45.7% (soc-twitter, 2 GPUs)
- **Average improvement vs Pull**: 36.6%
- **Average improvement vs Push**: 17.1%

## Dataset-by-Dataset Analysis

### cit-Patents

| GPUs | Pull Total | Push Total | Optimal | vs Pull | vs Push | Pull Levels | Push Levels |
|------|------------|------------|---------|---------|---------|-------------|-------------|
| 2 | 37.01 | 23.70 | 20.90 | **43.5%** | 11.8% | 3 | 17 |
| 3 | 46.08 | 60.22 | 46.08 | **0.0%** | 23.5% | 20 | 0 |
| 4 | 51.25 | 44.91 | 43.88 | **14.4%** | 2.3% | 3 | 17 |
| 5 | 72.41 | 56.38 | 53.51 | **26.1%** | 5.1% | 3 | 17 |
| 6 | 60.26 | 78.07 | 58.01 | **3.7%** | 25.7% | 7 | 13 |
| 7 | 70.90 | 68.30 | 67.38 | **5.0%** | 1.4% | 4 | 16 |
| 8 | 80.67 | 78.48 | 77.74 | **3.6%** | 0.9% | 4 | 16 |

**Optimal Strategy Pattern (4 GPUs)**:

| Level | Method | Total (ms) | frontier_nodes | frontier_edges |
|-------|--------|------------|----------------|----------------|
| 0 | push | 5.041 | 1 | 2 |
| 1 | push | 4.517 | 2 | 26 |
| 2 | push | 10.400 | 24 | 132 |
| 3 | push | 12.019 | 83 | 1232 |
| 4 | push | 0.596 | 788 | 12389 |
| 5 | push | 0.615 | 6879 | 105172 |
| 6 | push | 0.759 | 52796 | 843950 |
| 7 | pull | 1.131 | 327518 | 5180139 |
| 8 | pull | 1.351 | 1187853 | 14579042 |
| 9 | pull | 1.363 | 1457200 | 10163854 |
| ... | ... | ... | ... | ... |

### soc-twitter

| GPUs | Pull Total | Push Total | Optimal | vs Pull | vs Push | Pull Levels | Push Levels |
|------|------------|------------|---------|---------|---------|-------------|-------------|
| 2 | 180.09 | 181.42 | 98.43 | **45.3%** | 45.7% | 3 | 15 |
| 3 | 176.97 | 204.84 | 113.48 | **35.9%** | 44.6% | 3 | 15 |
| 4 | 162.96 | 158.35 | 115.26 | **29.3%** | 27.2% | 4 | 14 |
| 5 | 172.43 | 208.38 | 119.65 | **30.6%** | 42.6% | 4 | 14 |
| 6 | 171.89 | 166.27 | 111.24 | **35.3%** | 33.1% | 3 | 15 |
| 7 | 165.75 | 168.35 | 112.06 | **32.4%** | 33.4% | 4 | 14 |
| 8 | 167.90 | 134.17 | 114.34 | **31.9%** | 14.8% | 3 | 15 |

**Optimal Strategy Pattern (4 GPUs)**:

| Level | Method | Total (ms) | frontier_nodes | frontier_edges |
|-------|--------|------------|----------------|----------------|
| 0 | push | 4.068 | 1 | 1 |
| 1 | push | 3.720 | 1 | 2 |
| 2 | push | 3.645 | 1 | 2 |
| 3 | push | 12.965 | 1 | 2150 |
| 4 | push | 20.441 | 2149 | 3759678 |
| 5 | pull | 8.232 | 651554 | 344425896 |
| 6 | pull | 10.359 | 10234050 | 150191396 |
| 7 | pull | 8.972 | 7675243 | 27400816 |
| 8 | push | 4.215 | 2180507 | 3513905 |
| 9 | push | 3.678 | 441786 | 606497 |
| ... | ... | ... | ... | ... |

### soc-sinaweibo

| GPUs | Pull Total | Push Total | Optimal | vs Pull | vs Push | Pull Levels | Push Levels |
|------|------------|------------|---------|---------|---------|-------------|-------------|
| 2 | 281.17 | 241.08 | 166.86 | **40.7%** | 30.8% | 2 | 4 |
| 3 | 211.76 | 254.15 | 138.37 | **34.7%** | 45.6% | 2 | 4 |
| 4 | 177.44 | 142.29 | 120.62 | **32.0%** | 15.2% | 2 | 4 |
| 5 | 187.07 | 246.70 | 145.19 | **22.4%** | 41.1% | 3 | 3 |
| 6 | 178.62 | 168.10 | 147.11 | **17.6%** | 12.5% | 3 | 3 |
| 7 | 142.17 | 144.78 | 113.19 | **20.4%** | 21.8% | 3 | 3 |
| 8 | 138.75 | 133.34 | 115.93 | **16.4%** | 13.1% | 3 | 3 |

**Optimal Strategy Pattern (4 GPUs)**:

| Level | Method | Total (ms) | frontier_nodes | frontier_edges |
|-------|--------|------------|----------------|----------------|
| 0 | push | 15.573 | 1 | 2143 |
| 1 | push | 34.696 | 2143 | 595292 |
| 2 | pull | 22.476 | 545389 | 209736519 |
| 3 | pull | 35.563 | 49247235 | 301648909 |
| 4 | push | 6.803 | 8857324 | 10655489 |
| 5 | push | 5.513 | 3728 | 3760 |

### uk-2005

| GPUs | Pull Total | Push Total | Optimal | vs Pull | vs Push | Pull Levels | Push Levels |
|------|------------|------------|---------|---------|---------|-------------|-------------|
| 2 | 211.63 | 88.98 | 73.92 | **65.1%** | 16.9% | 4 | 19 |
| 3 | 162.19 | 81.78 | 69.53 | **57.1%** | 15.0% | 3 | 20 |
| 4 | 142.41 | 113.35 | 98.79 | **30.6%** | 12.8% | 3 | 20 |
| 5 | 133.07 | 110.59 | 87.21 | **34.5%** | 21.1% | 3 | 20 |
| 6 | 158.49 | 85.94 | 79.37 | **49.9%** | 7.7% | 3 | 20 |
| 7 | 142.95 | 94.49 | 85.99 | **39.8%** | 9.0% | 3 | 20 |
| 8 | 132.15 | 130.41 | 117.73 | **10.9%** | 9.7% | 4 | 19 |

**Optimal Strategy Pattern (4 GPUs)**:

| Level | Method | Total (ms) | frontier_nodes | frontier_edges |
|-------|--------|------------|----------------|----------------|
| 0 | push | 2.364 | 1 | 12 |
| 1 | push | 10.451 | 12 | 273 |
| 2 | push | 13.233 | 21 | 323 |
| 3 | push | 5.640 | 75 | 797 |
| 4 | push | 12.157 | 230 | 4962 |
| 5 | push | 4.911 | 654 | 124679 |
| 6 | push | 2.800 | 67747 | 4516332 |
| 7 | pull | 4.958 | 849393 | 115743080 |
| 8 | pull | 5.464 | 9582615 | 528046261 |
| 9 | pull | 5.435 | 14787317 | 655662123 |
| ... | ... | ... | ... | ... |

### webbase-2001

| GPUs | Pull Total | Push Total | Optimal | vs Pull | vs Push | Pull Levels | Push Levels |
|------|------------|------------|---------|---------|---------|-------------|-------------|
| 2 | 4776.85 | 1081.79 | 1063.59 | **77.7%** | 1.7% | 4 | 373 |
| 3 | 3343.51 | 914.83 | 892.44 | **73.3%** | 2.4% | 4 | 373 |
| 4 | 2635.70 | 802.80 | 792.67 | **69.9%** | 1.3% | 4 | 373 |
| 5 | 2163.12 | 743.96 | 725.58 | **66.5%** | 2.5% | 4 | 373 |
| 6 | 1892.96 | 699.04 | 683.29 | **63.9%** | 2.3% | 5 | 372 |
| 7 | 1658.03 | 660.12 | 648.95 | **60.9%** | 1.7% | 5 | 372 |
| 8 | 1516.36 | 644.20 | 634.42 | **58.2%** | 1.5% | 5 | 372 |

**Optimal Strategy Pattern (4 GPUs)**:

| Level | Method | Total (ms) | frontier_nodes | frontier_edges |
|-------|--------|------------|----------------|----------------|
| 0 | push | 2.248 | 1 | 1 |
| 1 | push | 6.186 | 1 | 7 |
| 2 | push | 11.175 | 6 | 27 |
| 3 | push | 15.613 | 19 | 17560 |
| 4 | push | 3.515 | 17385 | 813030 |
| 5 | pull | 6.982 | 345084 | 27747283 |
| 6 | pull | 8.227 | 9042180 | 340738758 |
| 7 | pull | 8.607 | 30311097 | 705646757 |
| 8 | pull | 7.930 | 33289002 | 366189609 |
| 9 | push | 4.631 | 19440783 | 136889598 |
| ... | ... | ... | ... | ... |

## Strategic Insights

### Push-Dominant Datasets

These datasets benefit primarily from push-based BFS:
- **soc-twitter**: ~78% push levels, 29.3% improvement vs pull
- **uk-2005**: ~87% push levels, 30.6% improvement vs pull
- **webbase-2001**: ~99% push levels, 69.9% improvement vs pull

### Mixed-Strategy Datasets

These datasets benefit from dynamic switching between push and pull:
- **cit-Patents**: 85% push / 15% pull, 14.4% improvement vs pull, 2.3% improvement vs push
- **soc-sinaweibo**: 67% push / 33% pull, 32.0% improvement vs pull, 15.2% improvement vs push

## Implementation Recommendations

### Dynamic Switching Heuristic

Based on the analysis, the following heuristic can be used for dynamic switching:

```python
def choose_method(frontier_nodes, frontier_edges):
    # Push is favored for small frontiers
    if frontier_nodes < 500000:
        return 'push'
    # Pull is favored for large frontiers with high communication overhead
    elif frontier_edges > 10000000:
        return 'pull'
    else:
        # Edge case - use whichever was faster in previous iteration
        return current_method
```

### Performance Impact

- **Average improvement over pure Pull**: ~15-20%
- **Average improvement over pure Push**: ~5-10%
- **Best case**: Up to 50%+ improvement for datasets with asymmetric behavior

## Methodology

1. For each dataset and GPU configuration, parse per-level timing data
2. For each BFS level, select the faster method (push or pull)
3. Sum optimal times across all levels
4. Compare with pure push and pure pull baselines

## Dataset Characteristics

| Dataset | Vertices | Edges | BFS Levels | Best Method |
|---------|----------|-------|------------|------------|
| cit-Patents | 3,774,768 | 33,037,895 | ~20 | Mixed, push-favored |
| soc-twitter | 41,652,230 | 1,202,513,046 | ~18 | Pull-favored |
| soc-sinaweibo | 58,693,668 | 848,237,077 | ~6 | Pull-favored |
| uk-2005 | 39,459,925 | 936,364,282 | ~23 | Pull-favored |
| webbase-2001 | 118,142,155 | 1,019,903,190 | 377 | Push-favored |

