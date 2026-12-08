# RankFuse environment: Python 3.11, vLLM 0.32.0 (with PyTorch 2.13 / CUDA 13 and Triton 3.7.1), this package.
#
#   docker build -t rankfuse .
#   docker run --gpus all --rm -it -v $HOME/.cache/huggingface:/root/.cache/huggingface rankfuse
#   # inside:  pytest -q tests/test_correctness.py && python examples/01_single_adapter_kernels.py
#
# Needs the NVIDIA Container Toolkit on the host and a driver that supports CUDA 13.
# The CUDA devel image provides nvcc, which JIT-builds B4 (S-LoRA's CUDA kernel) on first use.
# Our results were produced on PACE ICE without containers, from the same pinned versions
# (requirements-lock.txt); this file was written from those versions and is not what we ran.
ARG BASE=nvidia/cuda:13.0.1-devel-ubuntu22.04
FROM ${BASE}

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PYTHONNOUSERSITE=1 \
    VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
RUN apt-get update && apt-get install -y --no-install-recommends \
        git curl ca-certificates build-essential && rm -rf /var/lib/apt/lists/*

# Python 3.11 from Miniforge (the version the results were produced with).
RUN curl -fsSL https://github.com/conda-forge/miniforge/releases/download/24.11.3-0/Miniforge3-24.11.3-0-Linux-x86_64.sh -o /tmp/mf.sh \
    && bash /tmp/mf.sh -b -p /opt/conda && rm /tmp/mf.sh \
    && /opt/conda/bin/conda create -y -p /opt/env python=3.11 && /opt/conda/bin/conda clean -afy
ENV PATH=/opt/env/bin:/opt/conda/bin:$PATH

WORKDIR /workspace/rank-fuse
# vLLM first (it brings matching PyTorch and Triton), then this package and its extras.
RUN pip install vllm==0.32.0
COPY pyproject.toml requirements-lock.txt ./
COPY rankfuse ./rankfuse
RUN pip install -e ".[analysis,dev]" safetensors
COPY . .

# Caches inside the container (mount volumes over them to keep compiled kernels between runs).
ENV TRITON_CACHE_DIR=/workspace/cache/triton TORCH_EXTENSIONS_DIR=/workspace/cache/torch_extensions \
    VLLM_CACHE_ROOT=/workspace/cache/vllm RF_ADAPTERS=/workspace/adapters
CMD ["bash"]
