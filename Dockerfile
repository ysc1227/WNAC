FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime

COPY requirements.txt /requirements.txt

RUN apt update && apt install -y --no-install-recommends \
    build-essential \
    ffmpeg \
    git \
    libsndfile1 \
    libsox-fmt-all \
    pkg-config \
    sox \
    wget \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --upgrade -r /requirements.txt

COPY . /app
WORKDIR /app
