# CMake 配置：用于构建不同版本的 segment_reduce CUDA 实现
# 用法：在 build 目录下执行 cmake .. && make
# 添加新版本：在 SEGMENT_REDUCE_VERSIONS 中增加版本名，并添加对应 segment_reduce_<版本名>.cu 源文件

cmake_minimum_required(VERSION 3.18)
project(segment_reduce_cuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)

# moderngpu 路径（v4 依赖）
set(MGPU_ROOT "/root/Project/moderngpu" CACHE PATH "moderngpu root directory")

# -----------------------------------------------------------------------------
# 版本列表：每个版本对应一个源文件 segment_reduce_<版本名>.cu
# 添加新版本时在此追加名称，并创建对应 .cu 文件
# -----------------------------------------------------------------------------
set(SEGMENT_REDUCE_VERSIONS
    all # put all different version in one file
    
    # optimized
    # v2
    CACHE STRING "Segment reduce 实现版本列表"
)

# -----------------------------------------------------------------------------
# CUDA 架构（可按机器修改，空则使用默认）
# -----------------------------------------------------------------------------
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "70;80;86" CACHE STRING "CUDA architectures")
endif()

# -----------------------------------------------------------------------------
# 构建类型：可执行文件 或 静态库（便于后续与 PyTorch 扩展等集成）
# -----------------------------------------------------------------------------
option(SEGMENT_REDUCE_BUILD_EXECUTABLES "构建可执行文件（否则构建静态库）" ON)

# -----------------------------------------------------------------------------
# 为每个版本创建目标
# -----------------------------------------------------------------------------
foreach(VER ${SEGMENT_REDUCE_VERSIONS})
    set(SRC_FILE "segment_reduce_${VER}.cu")
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${SRC_FILE}")
        if(SEGMENT_REDUCE_BUILD_EXECUTABLES)
            add_executable(segment_reduce_${VER} ${SRC_FILE})
            set_target_properties(segment_reduce_${VER} PROPERTIES
                CUDA_SEPARABLE_COMPILATION ON
                RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
            )
        else()
            add_library(segment_reduce_${VER} STATIC ${SRC_FILE})
            set_target_properties(segment_reduce_${VER} PROPERTIES
                CUDA_SEPARABLE_COMPILATION ON
                ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
            )
        endif()
        message(STATUS "Segment reduce: 已添加版本 ${VER} -> ${SRC_FILE}")

        # "all" 版本：v4 已自实现，无需链接 moderngpu

    else()
        message(STATUS "Segment reduce: 跳过 ${VER}（未找到 ${SRC_FILE}）")
    endif()
endforeach()

# -----------------------------------------------------------------------------
# 可选：若某版本需要链接库（如 thrust、cub），可在此按目标名单独配置
# 示例：
# target_link_libraries(segment_reduce_baseline PRIVATE ...)
# -----------------------------------------------------------------------------
