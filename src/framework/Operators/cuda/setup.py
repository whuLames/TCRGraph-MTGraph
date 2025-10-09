from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name='extension',
    ext_modules=[
        CUDAExtension('extension', [
            'extension.cu',
        ]),
    ],
    cmdclass={
        'build_ext': BuildExtension
    }
)