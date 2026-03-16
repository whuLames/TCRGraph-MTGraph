# Makefile for MPI-based graph P2P communication

CXX = mpic++
NVCC = nvcc
CXXFLAGS = -std=c++17 -O3 -Wall
NVCCFLAGS = -std=c++17 -O3 -lineinfo -Xcompiler -fPIC

# 由于代码主要是CPU代码，使用mpic++编译
TARGET = p2p_graph_mpi
SRC = p2p_graph_mpi.cu
UTILS_SRC = utils.cu

# 检测CUDA路径
CUDA_PATH ?= /usr/local/cuda
CUDA_INC = -I$(CUDA_PATH)/include
CUDA_LIB = -L$(CUDA_PATH)/lib64

# 检测NCCL路径（如果NCCL不在标准位置）
NCCL_PATH ?= /usr/local/nccl
NCCL_INC = -I$(NCCL_PATH)/include
NCCL_LIB = -L$(NCCL_PATH)/lib

# 获取 MPI 编译和链接选项（mpic++ 应该自动处理，但显式获取更可靠）
MPI_COMPILE_FLAGS = $(shell mpic++ --showme:compile 2>/dev/null || echo "")
MPI_LINK_FLAGS = $(shell mpic++ --showme:link 2>/dev/null || echo "")

# 如果 mpic++ --showme 不可用，尝试常见路径
ifeq ($(MPI_COMPILE_FLAGS),)
    # 尝试常见的 MPI 安装路径
    MPI_INC = $(shell find /usr/include -name mpi.h 2>/dev/null | head -1 | xargs dirname 2>/dev/null)
    ifneq ($(MPI_INC),)
        MPI_COMPILE_FLAGS = -I$(MPI_INC)
    endif
    MPI_LINK_FLAGS = -lmpi
endif

LDFLAGS = -lcudart -lnccl $(MPI_LINK_FLAGS)

all: $(TARGET)

$(TARGET): $(SRC) $(UTILS_SRC)
	$(NVCC) $(NVCCFLAGS) -ccbin $(CXX) $(MPI_COMPILE_FLAGS) $(CUDA_INC) $(NCCL_INC) -o $(TARGET) $(SRC) $(UTILS_SRC) $(CUDA_LIB) $(NCCL_LIB) $(LDFLAGS)

# 生成 clangd/ccls 可用的编译数据库（用于“代码跳转/补全/查找引用”）
# 用法：make compdb
compdb:
	@python3 - <<'PY'
		import json, os
		cwd = os.path.abspath(os.path.dirname(__file__))
		cuda_path = os.environ.get("CUDA_PATH", "/usr/local/cuda")
		nccl_path = os.environ.get("NCCL_PATH", "/usr/local/nccl")
		cmd = [
		  "nvcc",
		  "-std=c++17",
		  "-lineinfo",
		  "-ccbin", "mpic++",
		  f"-I{cuda_path}/include",
		  f"-I{nccl_path}/include",
		  "p2p_graph_mpi.cu",
		]
		db = [{
		  "directory": cwd,
		  "file": os.path.join(cwd, "p2p_graph_mpi.cu"),
		  "command": " ".join(cmd),
		}]
		with open(os.path.join(cwd, "compile_commands.json"), "w", encoding="utf-8") as f:
		  json.dump(db, f, indent=2)
		print("Wrote compile_commands.json")
	PY

# 测试程序
TEST_TARGET = test_build_subgraph
TEST_SRC = test_build_subgraph.cpp

test: $(TEST_TARGET)

$(TEST_TARGET): $(TEST_SRC)
	$(CXX) $(CXXFLAGS) -o $(TEST_TARGET) $(TEST_SRC)

clean:
	rm -f $(TARGET) $(TEST_TARGET)

.PHONY: all clean compdb test

