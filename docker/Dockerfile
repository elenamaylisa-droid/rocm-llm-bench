# ROCm 6.2 + PyTorch + vLLM environment for MI300X
FROM rocm/pytorch:rocm6.2_ubuntu22.04_py3.10_pytorch_2.4.0

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV ROCM_PATH=/opt/rocm

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    git wget curl vim build-essential && \
    rm -rf /var/lib/apt/lists/*

# Python deps
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /tmp/requirements.txt && \
    pip install --no-cache-dir vllm --no-build-isolation

# Flash Attention for ROCm
RUN pip install --no-cache-dir flash-attn --no-build-isolation || true

WORKDIR /workspace/rocm-llm-bench
COPY . .

# Verify ROCm
RUN rocm-smi && python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA available: {torch.cuda.is_available()}, Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}')"

CMD ["/bin/bash"]
