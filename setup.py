from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

__version__ = "0.0.1"
sources = ["backend.cu"]

setup(
  name = "backend",
  version = __version__,
  author = "Dongwu Chen",
  author_email = "2300013064@stu.pku.edu.cn",
  description = "Final project for AI Programming",
  packages = find_packages(),
  zip_safe = False,
  python_requires = ">=3.8",
  license = "MIT",
  ext_modules = [
    CUDAExtension(
      name = "backend",
      sources = sources,
      extra_compile_args = ["-std=c++17", "-O3", "--extended-lambda"],
      extra_link_args = ["-lcudart", "-lcublas", "-lcurand"],
    ),
  ],
  cmdclass = { "build_ext": BuildExtension },
  classifiers = [ "License :: OSI Approved :: MIT License" ],
)