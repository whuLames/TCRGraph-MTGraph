#!/usr/bin/env python3
"""
解析基准测试日志文件，提取性能数据并生成CSV报告
"""

import re
import csv
import sys
from pathlib import Path

def parse_benchmark_log(log_file_path, output_csv_path):
    """
    解析基准测试日志文件
    
    Args:
        log_file_path: 日志文件路径
        output_csv_path: 输出CSV文件路径
    """
    results = []
    
    with open(log_file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 查找所有测试结果块
    # 模式：Testing with X GPU(s) ... 基准测试结果 ... ========================================
    pattern = r'Testing with (\d+) GPU\(s\)(.*?)========================================\s*基准测试结果（50 次迭代的平均值）\s*========================================\s*步骤1 - 通讯时间:\s*([\d.]+)\s*ms\s*步骤2 - 计算时间（总计）:\s*([\d.]+)\s*ms\s*├─ 更新接收数据 \(index_scatter\):\s*([\d.]+)\s*ms\s*└─ 聚合计算 \(opt_segment_sum\):\s*([\d.]+)\s*ms\s*步骤3 - 分配聚合结果时间:\s*([\d.]+)\s*ms\s*总时间:\s*([\d.]+)\s*ms\s*通讯带宽:\s*([\d.]+)\s*GB/s'
    
    # 更精确的模式：先找到每个测试块
    test_blocks = re.split(r'Testing with (\d+) GPU\(s\)', content)
    
    current_num_gpus = None
    current_graph = None
    
    lines = content.split('\n')
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        
        # 检测 "Testing with X GPU(s)"
        match = re.match(r'Testing with (\d+) GPU\(s\)', line)
        if match:
            current_num_gpus = int(match.group(1))
            i += 1
            continue
        
        # 检测 "Testing graph:"
        match = re.match(r'Testing graph: (.+)', line)
        if match:
            current_graph = match.group(1)
            i += 1
            continue
        
        # 检测 "基准测试结果"
        if '基准测试结果（50 次迭代的平均值）' in line:
            # 解析接下来的结果行
            result = {
                'Graph': current_graph,
                'Num_GPUs': current_num_gpus,
                'Comm_Time_ms': None,
                'Compute_Time_ms': None,
                'Update_Vertex_Data_ms': None,
                'Aggregation_ms': None,
                'Update_Result_ms': None,
                'Total_Time_ms': None,
                'Bandwidth_GBs': None
            }
            
            # 读取接下来的结果行
            i += 1
            while i < len(lines) and '========================================' not in lines[i]:
                line = lines[i].strip()
                
                # 解析各个时间指标
                if '步骤1 - 通讯时间:' in line:
                    match = re.search(r'([\d.]+)\s*ms', line)
                    if match:
                        result['Comm_Time_ms'] = float(match.group(1))
                
                elif '步骤2 - 计算时间（总计）:' in line:
                    match = re.search(r'([\d.]+)\s*ms', line)
                    if match:
                        result['Compute_Time_ms'] = float(match.group(1))
                
                elif '更新接收数据 (index_scatter):' in line:
                    match = re.search(r'([\d.]+)\s*ms', line)
                    if match:
                        result['Update_Vertex_Data_ms'] = float(match.group(1))
                
                elif '聚合计算 (opt_segment_sum):' in line:
                    match = re.search(r'([\d.]+)\s*ms', line)
                    if match:
                        result['Aggregation_ms'] = float(match.group(1))
                
                elif '步骤3 - 分配聚合结果时间:' in line:
                    match = re.search(r'([\d.]+)\s*ms', line)
                    if match:
                        result['Update_Result_ms'] = float(match.group(1))
                
                elif line.startswith('总时间:') and 'ms' in line:
                    match = re.search(r'([\d.]+)\s*ms', line)
                    if match:
                        result['Total_Time_ms'] = float(match.group(1))
                
                elif '通讯带宽:' in line:
                    match = re.search(r'([\d.]+)\s*GB/s', line)
                    if match:
                        result['Bandwidth_GBs'] = float(match.group(1))
                
                i += 1
            
            # 如果所有关键字段都已解析，添加到结果列表
            if result['Comm_Time_ms'] is not None and result['Graph'] is not None:
                results.append(result)
            
            continue
        
        i += 1
    
    # 写入CSV文件
    if results:
        fieldnames = ['Graph', 'Num_GPUs', 'Comm_Time_ms', 'Compute_Time_ms', 
                     'Update_Vertex_Data_ms', 'Aggregation_ms', 'Update_Result_ms', 
                     'Total_Time_ms', 'Bandwidth_GBs']
        
        with open(output_csv_path, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)
        
        print(f"成功解析 {len(results)} 条记录")
        print(f"结果已保存到: {output_csv_path}")
    else:
        print("警告: 未找到任何结果数据")
    
    return results

def main():
    if len(sys.argv) < 2:
        print("Usage: python3 parse_benchmark_log.py <log_file> [output_csv]")
        print("Example: python3 parse_benchmark_log.py benchmark_log_20260115_124420.txt")
        sys.exit(1)
    
    log_file = sys.argv[1]
    
    if len(sys.argv) >= 3:
        output_csv = sys.argv[2]
    else:
        # 自动生成输出文件名
        log_path = Path(log_file)
        output_csv = log_path.parent / f"{log_path.stem}_parsed.csv"
    
    if not Path(log_file).exists():
        print(f"错误: 日志文件不存在: {log_file}")
        sys.exit(1)
    
    print(f"正在解析日志文件: {log_file}")
    results = parse_benchmark_log(log_file, output_csv)
    
    # 打印统计信息
    if results:
        graphs = set(r['Graph'] for r in results)
        gpus = sorted(set(r['Num_GPUs'] for r in results))
        print(f"\n统计信息:")
        print(f"  图数据集数量: {len(graphs)}")
        print(f"  GPU数量范围: {min(gpus)} - {max(gpus)}")
        print(f"  总测试用例: {len(results)}")

if __name__ == '__main__':
    main()



