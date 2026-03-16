# Makefile for NCCL P2P Benchmark

CXX = mpic++
NVCC = nvcc
CXXFLAGS = -std=c++17 -O3 -Wall
NVCCFLAGS = -std=c++17 -O3 -lineinfo -Xcompiler -fPIC

TARGET = test_nccl_p2p_pair
SRC = test_nccl_p2p_pair.cu

# 检测CUDA路径
CUDA_PATH ?= /usr/local/cuda
CUDA_INC = -I$(CUDA_PATH)/include
CUDA_LIB = -L$(CUDA_PATH)/lib64

# 检测NCCL路径
NCCL_PATH ?= /usr/local/nccl
NCCL_INC = -I$(NCCL_PATH)/include
NCCL_LIB = -L$(NCCL_PATH)/lib

# 获取 MPI 编译和链接选项
MPI_COMPILE_FLAGS = $(shell mpic++ --showme:compile 2>/dev/null || echo "")
MPI_LINK_FLAGS = $(shell mpic++ --showme:link 2>/dev/null || echo "")

ifeq ($(MPI_COMPILE_FLAGS),)
    MPI_INC = $(shell find /usr/include -name mpi.h 2>/dev/null | head -1 | xargs dirname 2>/dev/null)
    ifneq ($(MPI_INC),)
        MPI_COMPILE_FLAGS = -I$(MPI_INC)
    endif
    MPI_LINK_FLAGS = -lmpi
endif

LDFLAGS = -lcudart -lnccl $(MPI_LINK_FLAGS)

all: $(TARGET)

$(TARGET): $(SRC)
	$(NVCC) $(NVCCFLAGS) -ccbin $(CXX) $(MPI_COMPILE_FLAGS) $(CUDA_INC) $(NCCL_INC) \
		-o $(TARGET) $(SRC) $(CUDA_LIB) $(NCCL_LIB) $(LDFLAGS)

clean:
	rm -f $(TARGET)

.PHONY: all clean
