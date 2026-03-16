#include "graph_utils.hpp"
#include <fstream>
#include <iostream>
#include <cstdlib>

template<typename IndexType>
void read_graph(const std::string& path,
                std::vector<IndexType>& row_ptr,
                std::vector<int>& columns,
                size_t& num_vertices,
                size_t& num_edges) {
    // 读取 row_ptr
    std::ifstream fin_row(path + "/csr_vlist.bin", std::ios::binary | std::ios::ate);
    if (!fin_row) {
        std::cerr << "Cannot open " << path << "/csr_vlist.bin" << std::endl;
        std::exit(1);
    }
    std::streamsize row_sz = fin_row.tellg();
    if (row_sz % sizeof(IndexType) != 0) {
        std::cerr << "csr_vlist.bin file size not aligned!" << std::endl;
        std::exit(1);
    }
    num_vertices = static_cast<size_t>(row_sz / sizeof(IndexType) - 1);
    fin_row.seekg(0, std::ios::beg);
    row_ptr.resize(num_vertices + 1);
    fin_row.read(reinterpret_cast<char*>(row_ptr.data()), row_sz);
    fin_row.close();

    // 读取 columns
    std::ifstream fin_col(path + "/csr_elist.bin", std::ios::binary | std::ios::ate);
    if (!fin_col) {
        std::cerr << "Cannot open " << path << "/csr_elist.bin" << std::endl;
        std::exit(1);
    }
    std::streamsize col_sz = fin_col.tellg();
    if (col_sz % sizeof(int) != 0) {
        std::cerr << "csr_elist.bin file size not aligned!" << std::endl;
        std::exit(1);
    }
    num_edges = static_cast<size_t>(col_sz / sizeof(int));
    fin_col.seekg(0, std::ios::beg);
    columns.resize(num_edges);
    fin_col.read(reinterpret_cast<char*>(columns.data()), col_sz);
    fin_col.close();
}

template<typename IndexType>
void ebp(const std::vector<IndexType>& row_start,
         const std::vector<int>& edge_dst,
         int nnodes,
         int nedges,
         int nparts,
         std::vector<int>& partition_graph) {
    std::vector<int> degrees(nnodes, 0);

    for(int i = 0; i < nnodes; ++i) {
        degrees[i] = row_start[i+1] - row_start[i];
    }
    
    int avg_edges_per_part = nedges / nparts;
    int extra_edges = nedges % nparts;

    int cur_part = 0;
    int cur_part_edges = 0;
    int part_limit = avg_edges_per_part + (extra_edges > 0 ? 1 : 0);
    int num = 0;
    
    partition_graph.reserve(nnodes);
    for(int i = 0; i < nnodes; ++i) {
        partition_graph[i] = cur_part;
        cur_part_edges += degrees[i];
        num++;
        if(cur_part_edges >= part_limit && cur_part < nparts-1) {
            ++cur_part;
            cur_part_edges = 0;
            --extra_edges;
            part_limit = avg_edges_per_part + (extra_edges > 0 ? 1 : 0);
            num = 0;
        }
    }
}

// 显式实例化
template void read_graph<int>(const std::string&, std::vector<int>&, 
                               std::vector<int>&, size_t&, size_t&);
template void ebp<int>(const std::vector<int>&, const std::vector<int>&,
                       int, int, int, std::vector<int>&);

