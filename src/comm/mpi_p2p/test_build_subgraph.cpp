/*
 * 测试 build_subgraph 函数实现的正确性
 * 对比 C++ 实现与 Python get_balancedMap 的逻辑
 */

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cassert>

// 模拟 Python get_balancedMap 的逻辑（CPU 版本，用于对比）
struct PythonResult {
    int thread_total_num;
    std::vector<int> thread_map;
    std::vector<int> thread_start;
};

PythonResult get_balancedMap_python_logic(const std::vector<int>& rowPtr, int vertexNumEachThread) {
    /*
     * 完全按照 Python operators.py 中 get_balancedMap 的逻辑实现
     * Python 代码：
     *   degrees = torch.diff(rowPtr)
     *   thread_num_each_node = torch.floor((degrees - 1) / vertexNumEachThread).to(torch.int32) + 1
     *   thread_total_num = torch.sum(thread_num_each_node).item()
     *   thread_map = torch.repeat_interleave(torch.arange(len(degrees), dtype=torch.int32, device=device), thread_num_each_node, dim=0)
     *   thread_ptr = torch.cat((torch.zeros(1, dtype=torch.int32, device=device), torch.cumsum(thread_num_each_node, dtype=torch.int32, dim=0)), 0)
     *   thread_start = torch.repeat_interleave(thread_ptr[:-1], thread_num_each_node, dim=0).to(torch.int32)
     */
    PythonResult result;
    
    int num_vertices = static_cast<int>(rowPtr.size()) - 1;
    
    // 1. degrees = torch.diff(rowPtr)
    std::vector<int> degrees(num_vertices);
    for (int i = 0; i < num_vertices; ++i) {
        degrees[i] = rowPtr[i + 1] - rowPtr[i];
    }
    
    // 2. thread_num_each_node = torch.floor((degrees - 1) / vertexNumEachThread).to(torch.int32) + 1
    std::vector<int> thread_num_each_node(num_vertices);
    int thread_total_num = 0;
    for (int i = 0; i < num_vertices; ++i) {
        int d = degrees[i];
        if (d <= 0) {
            thread_num_each_node[i] = 1;  // 处理度数为0的情况
        } else {
            // floor((d - 1) / vertexNumEachThread) + 1
            thread_num_each_node[i] = static_cast<int>((d - 1) / vertexNumEachThread) + 1;
        }
        thread_total_num += thread_num_each_node[i];
    }
    result.thread_total_num = thread_total_num;
    
    // 3. thread_map = torch.repeat_interleave(torch.arange(len(degrees)), thread_num_each_node, dim=0)
    result.thread_map.resize(thread_total_num);
    int offset = 0;
    for (int i = 0; i < num_vertices; ++i) {
        int cnt = thread_num_each_node[i];
        for (int k = 0; k < cnt; ++k) {
            result.thread_map[offset++] = i;
        }
    }
    
    // 4. thread_ptr = torch.cat((torch.zeros(1), torch.cumsum(thread_num_each_node)), 0)
    std::vector<int> thread_ptr(num_vertices + 1, 0);
    for (int i = 0; i < num_vertices; ++i) {
        thread_ptr[i + 1] = thread_ptr[i] + thread_num_each_node[i];
    }
    
    // 5. thread_start = torch.repeat_interleave(thread_ptr[:-1], thread_num_each_node, dim=0)
    result.thread_start.resize(thread_total_num);
    offset = 0;
    for (int i = 0; i < num_vertices; ++i) {
        int cnt = thread_num_each_node[i];
        int start_val = thread_ptr[i];
        for (int k = 0; k < cnt; ++k) {
            result.thread_start[offset++] = start_val;
        }
    }
    
    return result;
}

// 打印向量用于调试
void print_vector(const char* name, const std::vector<int>& vec, int max_print = 20) {
    printf("%s[%zu]: ", name, vec.size());
    int print_count = std::min(static_cast<int>(vec.size()), max_print);
    for (int i = 0; i < print_count; ++i) {
        printf("%d ", vec[i]);
    }
    if (static_cast<int>(vec.size()) > max_print) {
        printf("... (showing first %d)", max_print);
    }
    printf("\n");
}

void print_array(const char* name, const int* arr, int size, int max_print = 20) {
    printf("%s[%d]: ", name, size);
    int print_count = std::min(size, max_print);
    for (int i = 0; i < print_count; ++i) {
        printf("%d ", arr[i]);
    }
    if (size > max_print) {
        printf("... (showing first %d)", max_print);
    }
    printf("\n");
}

// 比较两个数组是否相等
bool compare_arrays(const char* name, const int* arr1, const int* arr2, int size) {
    bool match = true;
    int first_mismatch = -1;
    for (int i = 0; i < size; ++i) {
        if (arr1[i] != arr2[i]) {
            match = false;
            if (first_mismatch == -1) {
                first_mismatch = i;
            }
        }
    }
    
    if (match) {
        printf("✓ %s: 匹配 (长度=%d)\n", name, size);
        return true;
    } else {
        printf("✗ %s: 不匹配！第一个不匹配位置: %d\n", name, first_mismatch);
        printf("  期望值[%d]=%d, 实际值[%d]=%d\n", first_mismatch, arr1[first_mismatch], 
               first_mismatch, arr2[first_mismatch]);
        return false;
    }
}

// SubGraph 结构体定义
struct SubGraph {
    int* row_ptr;
    int* columns;
    float* vertex_data;
    int* vertices;
    int* threadMap;
    int* threadStart;
    int numThread;
    int vertexNumEachThread;
};

// build_subgraph 函数实现（从 p2p_graph_mpi.cu 复制）
SubGraph build_subgraph(const std::vector<int>& row_ptr,
                        const std::vector<int>& columns,
                        const std::vector<int>& partitioned_graph,
                        int subgraph_rank)
{
    SubGraph sg{};

    const int vertexNumEachThread = 16;
    sg.vertexNumEachThread = vertexNumEachThread;

    const int num_vertices = static_cast<int>(row_ptr.size()) - 1;

    // 1. 收集属于该子图的顶点列表
    std::vector<int> local_vertices;
    local_vertices.reserve(num_vertices);
    for (int v = 0; v < num_vertices; ++v) {
        if (partitioned_graph[v] == subgraph_rank) {
            local_vertices.push_back(v);
        }
    }

    const int local_n = static_cast<int>(local_vertices.size());

    // 2. 构建子图的 CSR 格式
    std::vector<int> subgraph_row_ptr(local_n + 1, 0);
    std::vector<int> subgraph_columns;
    subgraph_columns.reserve(num_vertices * 2);

    for (int i = 0; i < local_n; ++i) {
        int global_v = local_vertices[i];
        int start = row_ptr[global_v];
        int end = row_ptr[global_v + 1];
        
        for (int j = start; j < end; ++j) {
            subgraph_columns.push_back(columns[j]);
        }
        
        subgraph_row_ptr[i + 1] = static_cast<int>(subgraph_columns.size());
    }

    // 3. 计算度数
    std::vector<int> degrees(local_n, 0);
    for (int i = 0; i < local_n; ++i) {
        degrees[i] = subgraph_row_ptr[i + 1] - subgraph_row_ptr[i];
    }

    // 4. 计算 thread_num_each_node
    std::vector<int> thread_num_each_node(local_n, 0);
    long long thread_total_num = 0;
    for (int i = 0; i < local_n; ++i) {
        int d = degrees[i];
        if (d <= 0) {
            thread_num_each_node[i] = 1;
        } else {
            thread_num_each_node[i] =
                static_cast<int>((static_cast<long long>(d - 1) / vertexNumEachThread) + 1);
        }
        thread_total_num += thread_num_each_node[i];
    }

    sg.numThread = static_cast<int>(thread_total_num);

    // 5. 构建 threadMap
    std::vector<int> host_threadMap(sg.numThread, 0);
    int t_offset = 0;
    for (int i = 0; i < local_n; ++i) {
        int cnt = thread_num_each_node[i];
        for (int k = 0; k < cnt; ++k) {
            host_threadMap[t_offset++] = i;
        }
    }

    // 6. 构建 thread_ptr
    std::vector<int> thread_ptr(local_n + 1, 0);
    for (int i = 0; i < local_n; ++i) {
        thread_ptr[i + 1] = thread_ptr[i] + thread_num_each_node[i];
    }

    // 7. 构建 threadStart
    std::vector<int> host_threadStart(sg.numThread, 0);
    t_offset = 0;
    for (int i = 0; i < local_n; ++i) {
        int cnt = thread_num_each_node[i];
        int start_val = thread_ptr[i];
        for (int k = 0; k < cnt; ++k) {
            host_threadStart[t_offset++] = start_val;
        }
    }

    // 8. 分配内存
    int* host_row_ptr = nullptr;
    if (local_n >= 0) {
        host_row_ptr = new int[local_n + 1];
        std::copy(subgraph_row_ptr.begin(), subgraph_row_ptr.end(), host_row_ptr);
    }

    int* host_columns = nullptr;
    int subgraph_num_edges = static_cast<int>(subgraph_columns.size());
    if (subgraph_num_edges > 0) {
        host_columns = new int[subgraph_num_edges];
        std::copy(subgraph_columns.begin(), subgraph_columns.end(), host_columns);
    }

    int* host_vertices = nullptr;
    if (local_n > 0) {
        host_vertices = new int[local_n];
        std::copy(local_vertices.begin(), local_vertices.end(), host_vertices);
    }

    int* host_threadMap_ptr = nullptr;
    int* host_threadStart_ptr = nullptr;
    if (sg.numThread > 0) {
        host_threadMap_ptr = new int[sg.numThread];
        host_threadStart_ptr = new int[sg.numThread];
        std::copy(host_threadMap.begin(), host_threadMap.end(), host_threadMap_ptr);
        std::copy(host_threadStart.begin(), host_threadStart.end(), host_threadStart_ptr);
    }

    sg.row_ptr = host_row_ptr;
    sg.columns = host_columns;
    sg.vertex_data = nullptr;
    sg.vertices = host_vertices;
    sg.threadMap = host_threadMap_ptr;
    sg.threadStart = host_threadStart_ptr;

    return sg;
}

int main() {
    printf("========================================\n");
    printf("测试 build_subgraph 函数实现正确性\n");
    printf("========================================\n\n");
    
    // 创建测试图：一个简单的 CSR 格式图
    // 顶点 0: 连接到 [1, 2, 3] (度数=3)
    // 顶点 1: 连接到 [0, 2] (度数=2)
    // 顶点 2: 连接到 [0, 1, 3, 4] (度数=4)
    // 顶点 3: 连接到 [0, 2] (度数=2)
    // 顶点 4: 连接到 [2, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20] (度数=17)
    // 顶点 5: 连接到 [4] (度数=1)
    
    std::vector<int> row_ptr = {0, 3, 5, 9, 11, 28, 29};
    std::vector<int> columns = {
        1, 2, 3,           // 顶点 0 的邻居
        0, 2,              // 顶点 1 的邻居
        0, 1, 3, 4,        // 顶点 2 的邻居
        0, 2,              // 顶点 3 的邻居
        2, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,  // 顶点 4 的邻居（17个）
        4                  // 顶点 5 的邻居
    };
    
    // 创建分区：假设有 2 个子图
    // 子图 0: 顶点 [0, 1, 2]
    // 子图 1: 顶点 [3, 4, 5]
    std::vector<int> partitioned_graph = {0, 0, 0, 1, 1, 1};
    
    const int vertexNumEachThread = 16;
    
    printf("测试配置:\n");
    printf("  总顶点数: %zu\n", row_ptr.size() - 1);
    printf("  总边数: %zu\n", columns.size());
    printf("  vertexNumEachThread: %d\n", vertexNumEachThread);
    printf("\n");
    
    // 测试子图 0
    printf("----------------------------------------\n");
    printf("测试子图 0 (顶点 [0, 1, 2])\n");
    printf("----------------------------------------\n");
    
    SubGraph sg0 = build_subgraph(row_ptr, columns, partitioned_graph, 0);
    
    // 构建子图 0 的 row_ptr（应该只包含顶点 0, 1, 2）
    std::vector<int> subgraph0_row_ptr;
    subgraph0_row_ptr.push_back(0);
    int offset = 0;
    for (int v = 0; v < 3; ++v) {  // 顶点 0, 1, 2
        int degree = row_ptr[v + 1] - row_ptr[v];
        offset += degree;
        subgraph0_row_ptr.push_back(offset);
    }
    
    printf("\n子图 0 的 row_ptr:\n");
    print_vector("期望", subgraph0_row_ptr);
    print_array("实际", sg0.row_ptr, sg0.numThread > 0 ? 4 : 0);
    
    // 使用 Python 逻辑计算期望值
    PythonResult python_result0 = get_balancedMap_python_logic(subgraph0_row_ptr, vertexNumEachThread);
    
    printf("\nPython 逻辑计算结果:\n");
    printf("  thread_total_num: %d\n", python_result0.thread_total_num);
    print_vector("  thread_map", python_result0.thread_map);
    print_vector("  thread_start", python_result0.thread_start);
    
    printf("\nC++ build_subgraph 计算结果:\n");
    printf("  numThread: %d\n", sg0.numThread);
    print_array("  threadMap", sg0.threadMap, sg0.numThread);
    print_array("  threadStart", sg0.threadStart, sg0.numThread);
    
    // 对比结果
    printf("\n对比结果:\n");
    bool all_match = true;
    
    if (python_result0.thread_total_num != sg0.numThread) {
        printf("✗ numThread: 不匹配！期望=%d, 实际=%d\n", 
               python_result0.thread_total_num, sg0.numThread);
        all_match = false;
    } else {
        printf("✓ numThread: 匹配 (%d)\n", sg0.numThread);
    }
    
    if (sg0.numThread > 0) {
        std::vector<int> cpp_threadMap(sg0.threadMap, sg0.threadMap + sg0.numThread);
        std::vector<int> cpp_threadStart(sg0.threadStart, sg0.threadStart + sg0.numThread);
        
        if (!compare_arrays("threadMap", python_result0.thread_map.data(), 
                           sg0.threadMap, sg0.numThread)) {
            all_match = false;
        }
        
        if (!compare_arrays("threadStart", python_result0.thread_start.data(), 
                           sg0.threadStart, sg0.numThread)) {
            all_match = false;
        }
    }
    
    // 测试子图 1
    printf("\n----------------------------------------\n");
    printf("测试子图 1 (顶点 [3, 4, 5])\n");
    printf("----------------------------------------\n");
    
    SubGraph sg1 = build_subgraph(row_ptr, columns, partitioned_graph, 1);
    
    // 构建子图 1 的 row_ptr（应该只包含顶点 3, 4, 5）
    std::vector<int> subgraph1_row_ptr;
    subgraph1_row_ptr.push_back(0);
    offset = 0;
    for (int v = 3; v < 6; ++v) {  // 顶点 3, 4, 5
        int degree = row_ptr[v + 1] - row_ptr[v];
        offset += degree;
        subgraph1_row_ptr.push_back(offset);
    }
    
    printf("\n子图 1 的 row_ptr:\n");
    print_vector("期望", subgraph1_row_ptr);
    print_array("实际", sg1.row_ptr, sg1.numThread > 0 ? 4 : 0);
    
    // 使用 Python 逻辑计算期望值
    PythonResult python_result1 = get_balancedMap_python_logic(subgraph1_row_ptr, vertexNumEachThread);
    
    printf("\nPython 逻辑计算结果:\n");
    printf("  thread_total_num: %d\n", python_result1.thread_total_num);
    print_vector("  thread_map", python_result1.thread_map);
    print_vector("  thread_start", python_result1.thread_start);
    
    printf("\nC++ build_subgraph 计算结果:\n");
    printf("  numThread: %d\n", sg1.numThread);
    print_array("  threadMap", sg1.threadMap, sg1.numThread);
    print_array("  threadStart", sg1.threadStart, sg1.numThread);
    
    // 对比结果
    printf("\n对比结果:\n");
    
    if (python_result1.thread_total_num != sg1.numThread) {
        printf("✗ numThread: 不匹配！期望=%d, 实际=%d\n", 
               python_result1.thread_total_num, sg1.numThread);
        all_match = false;
    } else {
        printf("✓ numThread: 匹配 (%d)\n", sg1.numThread);
    }
    
    if (sg1.numThread > 0) {
        if (!compare_arrays("threadMap", python_result1.thread_map.data(), 
                           sg1.threadMap, sg1.numThread)) {
            all_match = false;
        }
        
        if (!compare_arrays("threadStart", python_result1.thread_start.data(), 
                           sg1.threadStart, sg1.numThread)) {
            all_match = false;
        }
    }
    
    // 清理资源
    if (sg0.row_ptr) delete[] sg0.row_ptr;
    if (sg0.columns) delete[] sg0.columns;
    if (sg0.vertices) delete[] sg0.vertices;
    if (sg0.threadMap) delete[] sg0.threadMap;
    if (sg0.threadStart) delete[] sg0.threadStart;
    
    if (sg1.row_ptr) delete[] sg1.row_ptr;
    if (sg1.columns) delete[] sg1.columns;
    if (sg1.vertices) delete[] sg1.vertices;
    if (sg1.threadMap) delete[] sg1.threadMap;
    if (sg1.threadStart) delete[] sg1.threadStart;
    
    printf("\n========================================\n");
    if (all_match) {
        printf("✓ 所有测试通过！\n");
        return 0;
    } else {
        printf("✗ 测试失败！\n");
        return 1;
    }
}

