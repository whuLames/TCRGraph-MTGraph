# Makefile for multi-GPU BFS (MPI + NCCL)

TARGET   = bfs_multigpu
SRC      = bfs_multigpu.cu

TARGET2  = bfs_multigpu_push
SRC2     = bfs_multigpu_push.cu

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

all: $(TARGET) $(TARGET2)

$(TARGET): $(SRC)
	$(NVCC) $(NVCCFLAGS) \
	    -ccbin $(CXX) \
	    $(MPI_COMPILE_FLAGS) \
	    $(CUDA_INC) $(NCCL_INC) \
	    -o $(TARGET) $(SRC) \
	    $(CUDA_LIB) $(NCCL_LIB) $(LDFLAGS)

$(TARGET2): $(SRC2)
	$(NVCC) $(NVCCFLAGS) \
	    -ccbin $(CXX) \
	    $(MPI_COMPILE_FLAGS) \
	    $(CUDA_INC) $(NCCL_INC) \
	    -o $(TARGET2) $(SRC2) \
	    $(CUDA_LIB) $(NCCL_LIB) $(LDFLAGS)

clean:
	rm -f $(TARGET) $(TARGET2)

.PHONY: all clean
