# Training environment used for the competition (Vast.ai image vastai/pytorch:cuda-13.0.3-auto, Python 3.12,
# packages pinned from `pip freeze` of the training machines: requirements.txt).
#   docker build -t wnn-train -f repro/Dockerfile .
#   docker run --gpus all --shm-size=96g -v /path/to/big/disk:/workspace wnn-train
# The code expects to live at /workspace/repo (cx/ is linked to /workspace/cx by train.sh).
FROM vastai/pytorch:cuda-13.0.3-auto
RUN apt-get update && apt-get install -y --no-install-recommends gcc curl unzip && rm -rf /var/lib/apt/lists/*
COPY repro/requirements.txt /tmp/requirements.txt
RUN /venv/main/bin/pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cu130 -r /tmp/requirements.txt
# the code is copied to /opt/repo; /workspace is meant to be a large volume (~250 GB: data arrays, checkpoints, teachers)
COPY . /opt/repo
WORKDIR /workspace
ENV PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
CMD ["bash", "-c", "[ -d /workspace/repo ] || cp -r /opt/repo /workspace/repo; bash /workspace/repo/repro/train.sh"]
