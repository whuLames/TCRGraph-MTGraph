# NCCL P2P 传输效率测试

本工具用于测试任意两个GPU之间进行NCCL点对点传输的性能。

## 编译

```bash
cd /root/Project/MTGraph/src/comm/p2p_test
make
```

## 使用方法

### 基本用法

```bash
# 测试GPU 0和GPU 1之间的传输
mpirun --allow-run-as-root -np 2 ./nccl_p2p_benchmark 0 1

# 指定数据大小（MB）和迭代次数
mpirun --allow-run-as-root -np 2 ./nccl_p2p_benchmark 0 1 500 200
```

### 参数说明

- `gpu0`: Rank 0 使用的GPU ID
- `gpu1`: Rank 1 使用的GPU ID
- `data_size_MB`: 传输的数据大小（MB），默认100MB
- `iterations`: 测试迭代次数，默认100次

### 示例

```bash
# 测试GPU 0和GPU 2之间的传输，使用500MB数据，200次迭代
mpirun --allow-run-as-root -np 2 ./nccl_p2p_benchmark 0 2 500 200

# 测试GPU 1和GPU 3之间的传输，使用默认参数
mpirun --allow-run-as-root -np 2 ./nccl_p2p_benchmark 1 3
```

## 输出说明

程序会输出：
- GPU拓扑信息（是否支持P2P访问）
- 平均传输时间
- 最小/最大传输时间
- 标准差
- 平均带宽（GB/s）

## 注意事项

1. 需要确保两个GPU都可用
2. 如果GPU之间有NVLink连接，传输速度会更快
3. 如果没有NVLink，会通过PCIe或主机内存进行传输
4. 测试结果会受到系统负载影响，建议在空闲时测试

## 检查GPU拓扑

在运行测试前，可以使用以下命令查看GPU拓扑：

```bash
nvidia-smi topo -m
```

这会显示GPU之间的连接方式（NVLink、PCIe等）。
