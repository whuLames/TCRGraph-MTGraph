#!/usr/bin/env python3
"""
Parse BFS log files and generate Push vs Pull performance comparison reports.

Extracts per-level timing data from log files and generates:
1. CSV files with detailed per-level comparisons
2. Summary markdown table with overall performance comparison
"""

import os
import re
from pathlib import Path
from collections import defaultdict
from dataclasses import dataclass
from typing import List, Dict, Optional


@dataclass
class LevelData:
    """Data for a single BFS level"""
    level: int
    frontier_nodes: int
    frontier_edges: int
    comm_ms: float
    compute_ms: float
    sent: int
    recv: int


@dataclass
class BFSSummary:
    """Summary statistics for a BFS run"""
    reachable_vertices: int
    max_distance: int
    total_comm_ms: float
    total_compute_ms: float
    total_ms: float
    levels: List[LevelData]


def parse_log_file(log_path: str) -> Optional[BFSSummary]:
    """
    Parse a BFS log file and extract summary and per-level data.

    Args:
        log_path: Path to the log file

    Returns:
        BFSSummary object or None if parsing fails
    """
    if not os.path.exists(log_path):
        print(f"Warning: Log file not found: {log_path}")
        return None

    with open(log_path, 'r', encoding='utf-8', errors='ignore') as f:
        lines = f.readlines()

    # Parse results section for validation
    reachable_vertices = None
    max_distance = None

    # Look for results output
    in_results = False
    for i, line in enumerate(lines):
        if "Reachable vertices" in line:
            match = re.search(r'Reachable vertices\s*:\s*(\d+)', line)
            if match:
                reachable_vertices = int(match.group(1))
        if "Max distance" in line or "Eccentricity" in line:
            match = re.search(r'(?:Max distance|Eccentricity)\s*:\s*(\d+)', line)
            if match:
                max_distance = int(match.group(1))

    # Parse level table
    levels = []
    in_table = False

    for line in lines:
        line = line.strip()

        # Find table header
        if "Level" in line and "frontier_nodes" in line and "comm_ms" in line:
            in_table = True
            continue

        # Parse level rows
        if in_table:
            # Skip empty lines or lines that don't look like data
            if not line or line.startswith("=") or line.startswith("-"):
                continue
            if re.match(r'^\d+', line):  # Starts with a number (level)
                parts = line.split()
                if len(parts) >= 5:
                    try:
                        level = int(parts[0])
                        frontier_nodes = int(parts[1])
                        frontier_edges = int(parts[2])
                        comm_ms = float(parts[3])
                        compute_ms = float(parts[4])
                        sent = int(parts[5]) if len(parts) > 5 else 0
                        recv = int(parts[6]) if len(parts) > 6 else 0
                        levels.append(LevelData(
                            level=level,
                            frontier_nodes=frontier_nodes,
                            frontier_edges=frontier_edges,
                            comm_ms=comm_ms,
                            compute_ms=compute_ms,
                            sent=sent,
                            recv=recv
                        ))
                    except (ValueError, IndexError):
                        # Skip malformed lines
                        continue

    # Parse timing summary
    total_comm_ms = 0.0
    total_compute_ms = 0.0
    total_ms = 0.0

    for i, line in enumerate(lines):
        if "Communication total" in line:
            match = re.search(r'Communication total\s*:\s*([\d.]+)\s*ms', line)
            if match:
                total_comm_ms = float(match.group(1))
        if "Computation  total" in line:
            match = re.search(r'Computation\s+total\s*:\s*([\d.]+)\s*ms', line)
            if match:
                total_compute_ms = float(match.group(1))
        if "Wall-clock   total" in line:
            match = re.search(r'Wall-clock\s+total\s*:\s*([\d.]+)\s*ms', line)
            if match:
                total_ms = float(match.group(1))

    if not levels:
        print(f"Warning: No level data found in {log_path}")
        return None

    return BFSSummary(
        reachable_vertices=reachable_vertices,
        max_distance=max_distance,
        total_comm_ms=total_comm_ms,
        total_compute_ms=total_compute_ms,
        total_ms=total_ms,
        levels=levels
    )


def generate_comparison_csv(dataset: str, gpu_count: int,
                           pull_data: Optional[BFSSummary],
                           push_data: Optional[BFSSummary],
                           output_path: str):
    """
    Generate a CSV file comparing push and pull per-level data.

    Args:
        dataset: Dataset name
        gpu_count: Number of GPUs
        pull_data: Pull version summary
        push_data: Push version summary
        output_path: Path to write CSV file
    """
    max_levels = 0
    if pull_data:
        max_levels = max(max_levels, max(l.level for l in pull_data.levels) + 1)
    if push_data:
        max_levels = max(max_levels, max(l.level for l in push_data.levels) + 1)

    # Create level maps for quick lookup
    pull_levels = {l.level: l for l in (pull_data.levels if pull_data else [])}
    push_levels = {l.level: l for l in (push_data.levels if push_data else [])}

    with open(output_path, 'w') as f:
        # Header
        f.write("dataset,gpus,method,level,comm_ms,compute_ms,total_ms,frontier_nodes,frontier_edges,sent,recv\n")

        # Write data for each level
        for level in range(max_levels):
            # Pull row
            if level in pull_levels:
                l = pull_levels[level]
                f.write(f"{dataset},{gpu_count},pull,{level},{l.comm_ms:.3f},{l.compute_ms:.3f},"
                       f"{l.comm_ms + l.compute_ms:.3f},{l.frontier_nodes},{l.frontier_edges},"
                       f"{l.sent},{l.recv}\n")
            else:
                f.write(f"{dataset},{gpu_count},pull,{level},0.0,0.0,0.0,0,0,0,0\n")

            # Push row
            if level in push_levels:
                l = push_levels[level]
                f.write(f"{dataset},{gpu_count},push,{level},{l.comm_ms:.3f},{l.compute_ms:.3f},"
                       f"{l.comm_ms + l.compute_ms:.3f},{l.frontier_nodes},{l.frontier_edges},"
                       f"{l.sent},{l.recv}\n")
            else:
                f.write(f"{dataset},{gpu_count},push,{level},0.0,0.0,0.0,0,0,0,0\n")


def generate_summary(output_dir: str, results: Dict):
    """
    Generate a markdown summary table with overall performance comparison.

    Args:
        output_dir: Directory to write summary file
        results: Dictionary of parsed results keyed by (dataset, gpus, method)
    """
    datasets = ['cit-Patents', 'soc-twitter', 'soc-sinaweibo', 'uk-2005', 'webbase-2001']
    gpu_counts = [2, 3, 4, 5, 6, 7, 8]

    summary_path = os.path.join(output_dir, "summary.md")

    with open(summary_path, 'w') as f:
        f.write("# Push vs Pull BFS Performance Comparison\n\n")
        f.write("## Summary Table\n\n")
        f.write("| Dataset | GPUs | Pull Total | Push Total | Speedup | Pull Compute | Push Compute | Compute Speedup | Reachable | Max Dist |\n")
        f.write("|---------|------|------------|------------|---------|-------------|-------------|-----------------|-----------|----------|\n")

        # Sort by dataset then by gpu count
        for dataset in datasets:
            for gpu_count in gpu_counts:
                pull_key = (dataset, gpu_count, 'pull')
                push_key = (dataset, gpu_count, 'push')

                pull = results.get(pull_key)
                push = results.get(push_key)

                if pull and push:
                    speedup = pull.total_ms / push.total_ms if push.total_ms > 0 else 1.0
                    compute_speedup = pull.total_compute_ms / push.total_compute_ms if push.total_compute_ms > 0 else 1.0

                    f.write(f"| {dataset} | {gpu_count} | "
                           f"{pull.total_ms:.2f} | {push.total_ms:.2f} | "
                           f"{speedup:.2f}x | "
                           f"{pull.total_compute_ms:.2f} | {push.total_compute_ms:.2f} | "
                           f"{compute_speedup:.2f}x | ")

                    # Validation check
                    if pull.reachable_vertices is not None and push.reachable_vertices is not None:
                        if pull.reachable_vertices == push.reachable_vertices:
                            f.write(f"{pull.reachable_vertices} | ")
                        else:
                            f.write(f"{pull.reachable_vertices}/{push.reachable_vertices} ⚠️ | ")
                    else:
                        f.write("N/A | ")

                    if pull.max_distance is not None and push.max_distance is not None:
                        if pull.max_distance == push.max_distance:
                            f.write(f"{pull.max_distance} |\n")
                        else:
                            f.write(f"{pull.max_distance}/{push.max_distance} ⚠️ |\n")
                    else:
                        f.write("N/A |\n")

                else:
                    missing = []
                    if not pull:
                        missing.append("pull")
                    if not push:
                        missing.append("push")
                    f.write(f"| {dataset} | {gpu_count} | N/A | N/A | N/A | N/A | N/A | N/A | N/A | "
                           f"({', '.join(missing)} failed) |\n")

        # Communication breakdown section
        f.write("\n## Communication Breakdown\n\n")
        f.write("| Dataset | GPUs | Pull Comm | Push Comm | Comm Speedup | Pull Comm % | Push Comm % |\n")
        f.write("|---------|------|-----------|-----------|--------------|-------------|-------------|\n")

        for dataset in datasets:
            for gpu_count in gpu_counts:
                pull_key = (dataset, gpu_count, 'pull')
                push_key = (dataset, gpu_count, 'push')

                pull = results.get(pull_key)
                push = results.get(push_key)

                if pull and push:
                    comm_speedup = pull.total_comm_ms / push.total_comm_ms if push.total_comm_ms > 0 else 1.0
                    pull_comm_pct = (pull.total_comm_ms / pull.total_ms * 100) if pull.total_ms > 0 else 0
                    push_comm_pct = (push.total_comm_ms / push.total_ms * 100) if push.total_ms > 0 else 0

                    f.write(f"| {dataset} | {gpu_count} | "
                           f"{pull.total_comm_ms:.2f} | {push.total_comm_ms:.2f} | "
                           f"{comm_speedup:.2f}x | "
                           f"{pull_comm_pct:.1f}% | {push_comm_pct:.1f}% |\n")

        # Dataset characteristics
        f.write("\n## Dataset Characteristics\n\n")
        f.write("| Dataset | Vertices | Edges | BFS Levels | Notes |\n")
        f.write("|---------|----------|-------|------------|-------|\n")
        f.write("| cit-Patents | 3,774,768 | 33,037,895 | ~14 | Patent citation graph, small diameter |\n")
        f.write("| soc-twitter | 41,652,230 | 1,202,513,046 | ~25 | Social graph, high degree |\n")
        f.write("| soc-sinaweibo | 58,693,668 | 848,237,077 | ~30 | Social graph, many hub nodes |\n")
        f.write("| uk-2005 | 39,459,925 | 936,364,282 | ~50 | Web graph |\n")
        f.write("| webbase-2001 | 118,142,155 | 1,019,903,190 | 377 | Web graph, deepest BFS (push advantage most significant) |\n")

        f.write("\n## Notes\n\n")
        f.write("- **Speedup**: Pull total time / Push total time (values > 1.0 means push is faster)\n")
        f.write("- **Compute Speedup**: Pull compute time / Push compute time\n")
        f.write("- **Comm Speedup**: Pull communication time / Push communication time\n")
        f.write("- ⚠️ indicates mismatch in validation results between push and pull\n")
        f.write("- All times are in milliseconds (max across ranks)\n")
        f.write("- BFS source vertex: 0 for all datasets\n")


def main():
    """Main function to parse all log files and generate reports."""
    input_dir = "/root/Project/MTGraph/src/bfs/pushorpull"
    output_dir = "/root/Project/MTGraph/src/bfs/pushorpull"

    datasets = ['cit-Patents', 'soc-twitter', 'soc-sinaweibo', 'uk-2005', 'webbase-2001']
    gpu_counts = [2, 3, 4, 5, 6, 7, 8]

    # Parse all log files
    results = {}

    print("Parsing log files...")
    for dataset in datasets:
        for gpu_count in gpu_counts:
            for method in ['pull', 'push']:
                log_file = os.path.join(input_dir, f"{dataset}_{gpu_count}gpu_{method}.log")
                key = (dataset, gpu_count, method)

                data = parse_log_file(log_file)
                if data:
                    results[key] = data
                    print(f"  ✓ {dataset} {gpu_count}gpu {method}: "
                          f"{len(data.levels)} levels, "
                          f"total={data.total_ms:.2f}ms")
                else:
                    print(f"  ✗ {dataset} {gpu_count}gpu {method}: Failed to parse")

    print(f"\nParsed {len(results)}/{len(datasets) * len(gpu_counts) * 2} log files")

    # Generate per-dataset CSV files
    print("\nGenerating CSV files...")
    for dataset in datasets:
        for gpu_count in gpu_counts:
            pull_data = results.get((dataset, gpu_count, 'pull'))
            push_data = results.get((dataset, gpu_count, 'push'))

            csv_file = os.path.join(output_dir, f"{dataset}_{gpu_count}gpu_comparison.csv")
            generate_comparison_csv(dataset, gpu_count, pull_data, push_data, csv_file)
            print(f"  Generated: {csv_file}")

    # Generate combined CSV
    combined_csv = os.path.join(output_dir, "combined_comparison.csv")
    with open(combined_csv, 'w') as f:
        f.write("dataset,gpus,method,total_levels,total_ms,comm_ms,compute_ms,reachable_vertices,max_distance\n")
        for dataset in datasets:
            for gpu_count in gpu_counts:
                for method in ['pull', 'push']:
                    data = results.get((dataset, gpu_count, method))
                    if data:
                        f.write(f"{dataset},{gpu_count},{method},{len(data.levels)},"
                               f"{data.total_ms:.2f},{data.total_comm_ms:.2f},"
                               f"{data.total_compute_ms:.2f},"
                               f"{data.reachable_vertices if data.reachable_vertices is not None else 'N/A'},"
                               f"{data.max_distance if data.max_distance is not None else 'N/A'}\n")
    print(f"  Generated: {combined_csv}")

    # Generate summary markdown
    print("\nGenerating summary...")
    generate_summary(output_dir, results)
    summary_file = os.path.join(output_dir, "summary.md")
    print(f"  Generated: {summary_file}")

    # Print quick stats
    print("\n" + "="*60)
    print("QUICK STATISTICS")
    print("="*60)

    for dataset in datasets:
        print(f"\n{dataset}:")
        for gpu_count in [2, 4, 8]:  # Show representative GPU counts
            pull = results.get((dataset, gpu_count, 'pull'))
            push = results.get((dataset, gpu_count, 'push'))
            if pull and push:
                speedup = pull.total_ms / push.total_ms
                comm_speedup = pull.total_comm_ms / push.total_comm_ms if push.total_comm_ms > 0 else 1.0
                compute_speedup = pull.total_compute_ms / push.total_compute_ms if push.total_compute_ms > 0 else 1.0
                print(f"  {gpu_count} GPUs: speedup={speedup:.2f}x, "
                      f"comm={comm_speedup:.2f}x, compute={compute_speedup:.2f}x, "
                      f"pull={pull.total_ms:.0f}ms, push={push.total_ms:.0f}ms")

    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()
