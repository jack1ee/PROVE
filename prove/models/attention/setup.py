# Copyright (c) 2020 SenseTime. Apache-2.0.

from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME


if CUDA_HOME is None:
    raise RuntimeError("A CUDA toolkit compatible with PyTorch is required to build this extension.")

source = Path(__file__).resolve().with_name("src")
sources = [*source.glob("*.cpp"), *source.glob("cpu/*.cpp"), *source.glob("cuda/*.cu")]
setup(
    name="MultiScaleDeformableAttention",
    version="1.0",
    ext_modules=[
        CUDAExtension(
            "MultiScaleDeformableAttention", sorted(map(str, sources)),
            include_dirs=[str(source)], define_macros=[("WITH_CUDA", None)],
            extra_compile_args={"cxx": [], "nvcc": [
                "-DCUDA_HAS_FP16=1", "-D__CUDA_NO_HALF_OPERATORS__", "-D__CUDA_NO_HALF_CONVERSIONS__",
                "-D__CUDA_NO_HALF2_OPERATORS__",
            ]},
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
)
