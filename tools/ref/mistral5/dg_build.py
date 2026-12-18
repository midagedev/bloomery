"""Build DeepGEMM's `_C_extension` in place, without its setup.py (that imports `wheel` and `packaging`, which the venv does not hold and we do
not install). The extension definition is `setup.py:99-109` of the pinned commit, flag for flag. Run from the DeepGEMM checkout."""
import os
import sys

import torch
from setuptools import setup
from torch.utils.cpp_extension import CUDA_HOME, BuildExtension, CUDAExtension

here = os.getcwd()
extra_inc = [d for d in os.environ.get('DG_EXTRA_INC', '').split(':') if d]  # elfutils headers extracted from the distro's -dev deb into a private dir
cxx_flags = ['-std=c++20', '-O3', '-fPIC', '-Wno-psabi', '-Wno-deprecated-declarations', '-DPy_LIMITED_API=0x030a0000',
             f'-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}', '-DDJ_DISABLE_GIL=1', '-DTORCH_TARGET_VERSION=0x020b000000000000', '-DUSE_CUDA']
ext = CUDAExtension(name='deep_gemm._C_extension', sources=['csrc/python_api.cpp'],
                    include_dirs=[f'{CUDA_HOME}/include', f'{CUDA_HOME}/include/cccl', 'deep_gemm/include', 'third-party/deep_jit/include', 'third-party/cutlass/include'] + extra_inc,
                    libraries=['cudart'], library_dirs=[f'{CUDA_HOME}/lib64'], extra_compile_args=cxx_flags, py_limited_api=True)
sys.argv = [sys.argv[0], 'build_ext', '--inplace']
setup(name='deep_gemm_build', ext_modules=[ext], cmdclass={'build_ext': BuildExtension.with_options(use_ninja=False)}, packages=[])
