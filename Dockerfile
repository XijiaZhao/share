# AudioAction model server.
#   docker build -t audioaction:1.0 .
#   docker run --gpus all -p 8025:8025 audioaction:1.0
# Requires the NVIDIA Container Toolkit on the host (for --gpus). GPU build for RTX 4090 (sm_89).
FROM pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime

WORKDIR /app
RUN pip install --no-cache-dir soundfile pyyaml

COPY audioaction_a.bin audioaction_b.bin meta.json mel_filters.npz config.yml ./
COPY audio_frontend.py runtime.py serve.py ./

EXPOSE 8025
CMD ["python", "serve.py", "--config", "config.yml"]
