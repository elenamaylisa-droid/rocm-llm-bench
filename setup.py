from setuptools import setup, find_packages

setup(
    name="rocm-llm-bench",
    version="0.1.0",
    description="LLM Benchmark Suite for AMD Instinct MI300X",
    author="Elena Maylisa",
    author_email="elenamaylisa@u.nus.edu",
    url="https://github.com/elenamaylisa-droid/rocm-llm-bench",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.1.0",
        "vllm>=0.4.0",
        "transformers>=4.40.0",
        "peft>=0.10.0",
        "datasets>=2.18.0",
        "accelerate>=0.28.0",
        "pandas>=2.2.0",
        "matplotlib>=3.8.0",
        "pyyaml>=6.0",
        "tqdm>=4.66.0",
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: POSIX :: Linux",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
