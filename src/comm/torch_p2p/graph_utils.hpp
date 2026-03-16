#pragma once

#include <vector>
#include <string>

// 读取 CSR 格式的图
template<typename IndexType>
void read_graph(const std::string& path,
                std::vector<IndexType>& row_ptr,
                std::vector<int>& columns,
                size_t& num_vertices,
                size_t& num_edges);

// 边平衡图分区
template<typename IndexType>
void ebp(const std::vector<IndexType>& row_start,
         const std::vector<int>& edge_dst,
         int nnodes,
         int nedges,
         int nparts,
         std::vector<int>& partition_graph);

