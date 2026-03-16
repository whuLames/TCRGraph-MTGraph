# Makefile for multi-GPU PageRank (MPI + NCCL / IPC)

TARGET    = pagerank_multigpu
TARGET_V2 = pagerank_multigpu_v2
TARGET_V3 = pagerank_multigpu_v3
TARGET_V4 = pagerank_multigpu_v4
TARGET_V5 = pagerank_multigpu_v5
TARGET_V6 = pagerank_multigpu_v6
TARGET_V7 = pagerank_multigpu_v7
SRC       = pagerank_multigpu.cu
SRC_V2    = pagerank_multigpu_v2.cu
SRC_V3    = pagerank_multigpu_v3.cu
SRC_V4    = pagerank_multigpu_v4.cu
SRC_V5    = pagerank_multigpu_v5.cu
SRC_V6    = pagerank_multigpu_v6.cu
SRC_V7    = pagerank_multigpu_v7.cu

NVCC     = nvcc
CXX      = mpic++

NVCCFLAGS = -std=c++17 -O3 -lineinfo -Xcompiler -fPIC

CUDA_PATH ?= /usr/local/cuda
NCCL_PATH ?= /usr/local/nccl

CUDA_INC  = -I$(CUDA_PATH)/include
NCCL_INC  = -I$(NCCL_PATH)/include

CUDA_LIB  = -L$(CUDA_PATH)/lib64
NCCL_LIB  = -L$(NCCL_PATH)/lib

# Obtain MPI compile/link flags
MPI_COMPILE_FLAGS := $(shell mpic++ --showme:compile 2>/dev/null)
MPI_LINK_FLAGS    := $(shell mpic++ --showme:link    2>/dev/null)

ifeq ($(MPI_COMPILE_FLAGS),)
    MPI_INC := $(shell find /usr/include -name mpi.h 2>/dev/null | head -1 | xargs dirname 2>/dev/null)
    ifneq ($(MPI_INC),)
        MPI_COMPILE_FLAGS = -I$(MPI_INC)
    endif
    MPI_LINK_FLAGS = -lmpi
endif

LDFLAGS = -lcudart -lnccl $(MPI_LINK_FLAGS)

all: $(TARGET) $(TARGET_V2) $(TARGET_V3) $(TARGET_V4) $(TARGET_V5) $(TARGET_V6)

$(TARGET): $(SRC)
	$(NVCC) $(NVCCFLAGS) \
	    -ccbin $(CXX) \
	    $(MPI_COMPILE_FLAGS) \
	    $(CUDA_INC) $(NCCL_INC) \
	    -o $(TARGET) $(SRC) \
	    $(CUDA_LIB) $(NCCL_LIB) $(LDFLAGS)

$(TARGET_V2): $(SRC_V2)
	$(NVCC) $(NVCCFLAGS) \
	    -ccbin $(CXX) \
	    $(MPI_COMPILE_FLAGS) \
	    $(CUDA_INC) $(NCCL_INC) \
	    -o $(TARGET_V2) $(SRC_V2) \
	    $(CUDA_LIB) $(NCCL_LIB) $(LDFLAGS)

$(TARGET_V3): $(SRC_V3)
	$(NVCC) $(NVCCFLAGS) \
	    -ccbin $(CXX) \
	    $(MPI_COMPILE_FLAGS) \
	    $(CUDA_INC) $(NCCL_INC) \
	    -o $(TARGET_V3) $(SRC_V3) \
	    $(CUDA_LIB) $(NCCL_LIB) $(LDFLAGS)

# v4: no NCCL, uses CUDA IPC. Target sm_70 (V100) with V100-safe PTX fallbacks.
$(TARGET_V4): $(SRC_V4)
	$(NVCC) $(NVCCFLAGS) -arch=sm_70 -DDISABLE_AGGRESSIVE_PTX_INSTRS \
	    -ccbin $(CXX) \
	    $(MPI_COMPILE_FLAGS) \
	    $(CUDA_INC) \
	    -o $(TARGET_V4) $(SRC_V4) \
	    $(CUDA_LIB) -lcudart $(MPI_LINK_FLAGS)

# v5: Local/Remote overlap, no NCCL
$(TARGET_V5): $(SRC_V5)
	$(NVCC) $(NVCCFLAGS) -arch=sm_70 -DDISABLE_AGGRESSIVE_PTX_INSTRS \
	    -ccbin $(CXX) \
	    $(MPI_COMPILE_FLAGS) \
	    $(CUDA_INC) \
	    -o $(TARGET_V5) $(SRC_V5) \
	    $(CUDA_LIB) -lcudart $(MPI_LINK_FLAGS)

# v6: Chunked pipeline, no NCCL
$(TARGET_V6): $(SRC_V6)
	$(NVCC) $(NVCCFLAGS) -arch=sm_70 -DDISABLE_AGGRESSIVE_PTX_INSTRS \
	    -ccbin $(CXX) \
	    $(MPI_COMPILE_FLAGS) \
	    $(CUDA_INC) \
	    -o $(TARGET_V6) $(SRC_V6) \
	    $(CUDA_LIB) -lcudart $(MPI_LINK_FLAGS)

# v7: Scatter-free compact, no NCCL
$(TARGET_V7): $(SRC_V7)
	$(NVCC) $(NVCCFLAGS) -arch=sm_70 -DDISABLE_AGGRESSIVE_PTX_INSTRS \
	    -ccbin $(CXX) \
	    $(MPI_COMPILE_FLAGS) \
	    $(CUDA_INC) \
	    -o $(TARGET_V7) $(SRC_V7) \
	    $(CUDA_LIB) -lcudart $(MPI_LINK_FLAGS)

clean:
	rm -f $(TARGET) $(TARGET_V2) $(TARGET_V3) $(TARGET_V4) $(TARGET_V5) $(TARGET_V6) $(TARGET_V7)

.PHONY: all clean
