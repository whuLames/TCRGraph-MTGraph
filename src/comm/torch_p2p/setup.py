"""
Setup script for MTGraph Graph P2P Communication with torch.distributed
"""

import os
import subprocess
from pathlib import Path
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

# 获取当前文件所在目录
current_dir = Path(__file__).parent
comm_dir = current_dir.parent
src_dir = comm_dir.parent

def get_nccl_path():
    """尝试找到 NCCL 库路径"""
    # 检查常见路径
    common_paths = [
        "/usr/local/cuda",
        "/usr/local/nccl",
        os.environ.get("NCCL_HOME", ""),
        os.environ.get("NCCL_ROOT", ""),
    ]
    
    for base_path in common_paths:
        if not base_path:
            continue
        nccl_include = os.path.join(base_path, "include")
        nccl_lib = os.path.join(base_path, "lib")
        if os.path.exists(nccl_include) and os.path.exists(nccl_lib):
            return base_path
    
    # 如果找不到，返回 None，让编译器使用系统默认路径
    return None

if __name__ == '__main__':
    # 编译选项
    cxx_flags = ['-O3', '-std=c++17', 
                 '-Wno-deprecated-declarations', 
                 '-Wno-unused-variable']
    nvcc_flags = ['-O3', '-Xcompiler', '-O3', '--expt-relaxed-constexpr']
    
    # 源文件
    sources = [
        str(comm_dir / 'graph_p2p_torch_distributed.cpp'),
        str(comm_dir / 'graph_utils.cpp'),
    ]
    
    # 包含目录
    include_dirs = [
        str(src_dir),
        str(comm_dir),
    ]
    
    # 库目录和链接库
    library_dirs = []
    libraries = ['nccl', 'cudart']
    extra_link_args = []
    
    # 查找 NCCL
    nccl_path = get_nccl_path()
    if nccl_path:
        include_dirs.append(os.path.join(nccl_path, "include"))
        library_dirs.append(os.path.join(nccl_path, "lib"))
        print(f"找到 NCCL 路径: {nccl_path}")
    else:
        print("警告: 未找到 NCCL 路径，将使用系统默认路径")
    
    # 检查 CUDA
    cuda_home = os.environ.get("CUDA_HOME", os.environ.get("CUDA_PATH", "/usr/local/cuda"))
    if os.path.exists(cuda_home):
        include_dirs.append(os.path.join(cuda_home, "include"))
        library_dirs.append(os.path.join(cuda_home, "lib64"))
        print(f"使用 CUDA 路径: {cuda_home}")
    
    # 获取 git 版本信息（可选）
    try:
        cmd = ['git', 'rev-parse', '--short', 'HEAD']
        revision = '+' + subprocess.check_output(cmd, cwd=src_dir.parent).decode('ascii').rstrip()
    except Exception:
        revision = ''
    
    print('构建配置:')
    print(f'  源文件: {sources}')
    print(f'  包含目录: {include_dirs}')
    print(f'  库目录: {library_dirs}')
    print(f'  链接库: {libraries}')
    print()
    
    import setuptools
    setuptools.setup(
        name='mtgraph_p2p_cpp',
        version='0.1.0' + revision,
        ext_modules=[
            CUDAExtension(
                name='mtgraph_p2p_cpp',
                sources=sources,
                include_dirs=include_dirs,
                library_dirs=library_dirs,
                libraries=libraries,
                extra_compile_args={
                    'cxx': cxx_flags,
                    'nvcc': nvcc_flags,
                },
                extra_link_args=extra_link_args,
            )
        ],
        cmdclass={
            'build_ext': BuildExtension
        },
    )

