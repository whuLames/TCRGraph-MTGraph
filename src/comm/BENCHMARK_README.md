# NCCL AllReduce 性能测试脚本使用说明

本目录包含用于统计不同 rank 和数据规模下 NCCL 通信代价的测试脚本。

## 文件说明

1. **allreduce_benchmark.py** - 单次运行测试多个数据规模
   - 在指定的 world_size 下，测试多个不同的 tensor 长度
   - 通过 MPI 启动，需要指定 world_size

2. **run_benchmark_all.py** - 自动化测试多个 world_size
   - 自动测试多个不同的 world_size 配置
   - 会多次调用 mpirun 进行测试
   - 最终生成汇总表格和结果文件

3. **allreduce_torch.py** - 原始测试脚本（单个配置）

## 使用方法

### 方法1: 使用 allreduce_benchmark.py（单次测试一个 world_size）

测试单个 world_size，多个数据规模：

```bash
# 测试 world_size=4，使用默认的数据规模列表
mpirun -n 4 python allreduce_benchmark.py

# 测试 world_size=8，指定自定义的数据规模列表
mpirun -n 8 python allreduce_benchmark.py --lengths "1000,10000,100000,1000000,10000000,100000000"

# 保存结果到文件
mpirun -n 4 python allreduce_benchmark.py --output results_worldsize_4.json

# 指定迭代次数（默认10次）
mpirun -n 4 python allreduce_benchmark.py --iterations 20
```

**参数说明：**
- `--lengths`: 要测试的 Tensor 长度列表，用逗号分隔（默认: "1000,10000,100000,1000000,10000000"）
- `--iterations`: 每个规模的测试迭代次数（默认: 10）
- `--output`: 结果输出文件路径（JSON格式，可选）

### 方法2: 使用 run_benchmark_all.py（自动化测试多个 world_size）

自动测试多个 world_size，并生成汇总表格：

```bash
# 使用默认配置（world_size: 2,4,8）
python run_benchmark_all.py

# 指定要测试的 world_size 列表
python run_benchmark_all.py --world-sizes "2,4,8,16"

# 指定要测试的数据规模列表
python run_benchmark_all.py --lengths "1000,10000,100000,1000000,10000000"

# 指定输出目录和汇总文件
python run_benchmark_all.py --output-dir benchmark_results --aggregate-output benchmark_results/aggregated.json

# 完整示例
python run_benchmark_all.py \
    --world-sizes "2,4,8" \
    --lengths "1000,10000,100000,1000000,10000000" \
    --iterations 10 \
    --output-dir benchmark_results \
    --aggregate-output benchmark_results/aggregated.json
```

**参数说明：**
- `--world-sizes`: 要测试的 World Size 列表，用逗号分隔（默认: "2,4,8"）
- `--lengths`: 要测试的 Tensor 长度列表，用逗号分隔（默认: "1000,10000,100000,1000000,10000000"）
- `--iterations`: 每个规模的测试迭代次数（默认: 10）
- `--script`: 测试脚本路径（默认: allreduce_benchmark.py）
- `--output-dir`: 结果输出目录（默认: benchmark_results）
- `--aggregate-output`: 汇总结果输出文件（JSON格式，可选）

## 输出说明

### 控制台输出

测试过程中会在控制台输出：
- 实时测试进度
- 每个配置的测试结果表格（包括 Tensor 长度、数据大小、通信时间、带宽等）
- 最终汇总表格（如果使用 run_benchmark_all.py）

### JSON 输出格式

结果文件包含以下字段：
- `world_size`: 进程数
- `tensor_len`: Tensor 长度（元素个数）
- `data_size_bytes`: 数据大小（字节）
- `data_size_mb`: 数据大小（MB）
- `avg_time_s`: 平均通信时间（秒）
- `avg_time_ms`: 平均通信时间（毫秒）
- `bandwidth_gbs`: 带宽（GB/s）
- `num_iterations`: 迭代次数

示例：
```json
[
  {
    "world_size": 4,
    "tensor_len": 1000,
    "data_size_bytes": 4000,
    "data_size_mb": 0.003814697265625,
    "avg_time_s": 0.000123,
    "avg_time_ms": 0.123000,
    "bandwidth_gbs": 0.032456,
    "num_iterations": 10
  }
]
```

## 示例工作流

### 快速测试（2个 world_size，3个数据规模）

```bash
python run_benchmark_all.py \
    --world-sizes "2,4" \
    --lengths "1000,100000,1000000" \
    --iterations 5
```

### 完整测试（多个 world_size 和多个数据规模）

```bash
python run_benchmark_all.py \
    --world-sizes "2,4,8,16" \
    --lengths "1000,10000,100000,1000000,10000000,100000000" \
    --iterations 10 \
    --output-dir full_benchmark_results \
    --aggregate-output full_benchmark_results/complete_results.json
```

## 注意事项

1. **GPU 要求**: 确保有足够的 GPU 设备，每个进程需要至少一个 GPU
2. **MPI 环境**: 需要正确配置 MPI 环境（OpenMPI 或 Intel MPI）
3. **PyTorch NCCL**: 确保 PyTorch 支持 NCCL 后端
4. **端口冲突**: 如果同时运行多个测试，可能需要使用不同的 MASTER_PORT 环境变量
5. **测试时间**: 较大的数据规模和 world_size 会显著增加测试时间

## 结果分析

测试结果可以帮助您：
- 了解不同进程数下 NCCL AllReduce 的性能
- 分析数据规模对通信时间的影响
- 计算实际通信带宽
- 为分布式训练选择合适的配置












