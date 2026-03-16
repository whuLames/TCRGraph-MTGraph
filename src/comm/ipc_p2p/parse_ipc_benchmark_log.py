#!/usr/bin/env python3
"""
解析IPC P2P基准测试日志文件，提取性能数据并生成CSV报告
"""

import re
import csv
import sys
from pathlib import Path

def parse_benchmark_log(log_file_path, output_csv_path):
    """
    解析IPC P2P基准测试日志文件
    
    Args:
        log_file_path: 日志文件路径
        output_csv_path: 输出CSV文件路径
    """
    results = []
    
    with open(log_file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    current_num_gpus = None
    current_graph = None
    
    i = 0
    while i < len(lines):
        line = lines[i].rstrip('\n\r')
        line_stripped = line.strip()
        
        # 检测 "Testing with X GPU(s)"
        match = re.search(r'Testing with (\d+) GPU\(s\)', line_stripped)
        if match:
            current_num_gpus = int(match.group(1))
            i += 1
            continue
        
        # 检测 "Testing graph:"
        match = re.search(r'Testing graph:\s*(.+)', line_stripped)
        if match:
            current_graph = match.group(1).strip()
            i += 1
            continue
        
        # 检测 "基准测试结果"
        if '基准测试结果' in line_stripped and '50 次迭代的平均值' in line_stripped:
            # 初始化结果字典
            result = {
                'Num_GPUs': current_num_gpus,
                'Dataset': current_graph,
                'Comm_Time_ms': None,
                'Update_Vertex_Data_ms': None,
                'Aggregation_ms': None,
                'Compute_Time_ms': None,  # 更新接收数据 + 聚合计算
                'Update_Result_ms': None,
                'Total_Time_ms': None,
                'Bandwidth_GBs': None
            }
            
            # 读取接下来的结果行
            # 跳过"基准测试结果"行和紧随的分隔行
            i += 1
            # 跳过第一个分隔行（如果存在）
            if i < len(lines) and '========================================' in lines[i].strip():
                i += 1
            
            # 解析数据行，直到遇到下一个分隔行
            while i < len(lines):
                line_stripped = lines[i].strip()
                # 如果遇到分隔行，说明结果部分结束
                if line_stripped == '========================================':
                    break
                
                # 解析各个时间指标
                if '步骤1 - 通讯时间:' in line_stripped:
                    match = re.search(r'([\d.]+)\s*ms', line_stripped)
                    if match:
                        result['Comm_Time_ms'] = float(match.group(1))
                
                elif '步骤2 - 计算时间（总计）:' in line_stripped:
                    match = re.search(r'([\d.]+)\s*ms', line_stripped)
                    if match:
                        # 这个字段我们不需要，因为我们要分别计算更新和聚合
                        pass
                
                elif '更新接收数据 (index_scatter):' in line_stripped:
                    match = re.search(r'([\d.]+)\s*ms', line_stripped)
                    if match:
                        result['Update_Vertex_Data_ms'] = float(match.group(1))
                
                elif '聚合计算 (opt_segment_sum):' in line_stripped:
                    match = re.search(r'([\d.]+)\s*ms', line_stripped)
                    if match:
                        result['Aggregation_ms'] = float(match.group(1))
                
                elif '步骤3 - 分配聚合结果时间:' in line_stripped:
                    match = re.search(r'([\d.]+)\s*ms', line_stripped)
                    if match:
                        result['Update_Result_ms'] = float(match.group(1))
                
                elif line_stripped.startswith('总时间:') and 'ms' in line_stripped:
                    match = re.search(r'([\d.]+)\s*ms', line_stripped)
                    if match:
                        result['Total_Time_ms'] = float(match.group(1))
                
                elif '通讯带宽:' in line_stripped:
                    match = re.search(r'([\d.]+)\s*GB/s', line_stripped)
                    if match:
                        result['Bandwidth_GBs'] = float(match.group(1))
                
                i += 1
            
            # 计算总计算时间（更新接收数据 + 聚合计算）
            if result['Update_Vertex_Data_ms'] is not None and result['Aggregation_ms'] is not None:
                result['Compute_Time_ms'] = result['Update_Vertex_Data_ms'] + result['Aggregation_ms']
            
            # 如果关键字段都已解析，添加到结果列表
            if result['Comm_Time_ms'] is not None and result['Dataset'] is not None:
                results.append(result)
            
            continue
        
        i += 1
    
    # 写入CSV文件
    if results:
        # 按照用户要求的顺序：GPU数目、数据集名称、通讯时间、计算时间、分配聚合结果时间
        fieldnames = [
            'Num_GPUs',           # GPU数目
            'Dataset',            # 数据集名称
            'Comm_Time_ms',       # 通讯时间
            'Update_Vertex_Data_ms',  # 更新接收数据时间
            'Aggregation_ms',     # 聚合计算时间
            'Compute_Time_ms',    # 计算时间（更新接收数据 + 聚合计算）
            'Update_Result_ms',   # 分配聚合结果时间
            'Total_Time_ms',      # 总时间
            'Bandwidth_GBs'      # 通讯带宽
        ]
        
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
        print("Usage: python3 parse_ipc_benchmark_log.py <log_file> [output_csv]")
        print("Example: python3 parse_ipc_benchmark_log.py ipc_benchmark_log_20260121_101746.txt")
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
        graphs = set(r['Dataset'] for r in results)
        gpus = sorted(set(r['Num_GPUs'] for r in results))
        print(f"\n统计信息:")
        print(f"  图数据集数量: {len(graphs)}")
        print(f"  GPU数量范围: {min(gpus)} - {max(gpus)}")
        print(f"  总测试用例: {len(results)}")
        print(f"\n数据集列表: {', '.join(sorted(graphs))}")

if __name__ == '__main__':
    main()

