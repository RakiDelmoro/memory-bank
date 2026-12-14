FROM mcr.microsoft.com/devcontainers/base:noble

USER root

ARG BUN_VERSION=1.4.5

RUN set -eux; \
    apt-get update; \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates curl git libgomp1 zlib1g tar; \
    rm -rf /var/lib/apt/lists/*

RUN set -eux; \
    curl -fsSL https://bun.sh/install | bash -s -- "bun-v${BUN_VERSION}"; \
    ln -sf /root/.bun/bin/bun /usr/local/bin/bun; \
    bun --version

# llama-server is runtime/toolchain. GGUF model weights are data and are
# provisioned into the workspace by .devcontainer/setup-models.sh.
ARG LLAMA_REF=b12359
ARG CUDA_TAG=12.8

RUN set -eux; \
    mkdir -p /opt/llama.cpp; \
    curl -fL --http1.1 --retry 5 --retry-all-errors --retry-delay 2 -o /tmp/llama.tar.gz \
        "https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_REF}/llama-${LLAMA_REF}-bin-ubuntu-cuda-${CUDA_TAG}-x64.tar.gz"; \
    curl -fL --http1.1 --retry 5 --retry-all-errors --retry-delay 2 -o /tmp/cudart.tar.gz \
        "https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_REF}/cudart-llama-${LLAMA_REF}-bin-ubuntu-cuda-${CUDA_TAG}-x64.tar.gz"; \
    tar -xzf /tmp/llama.tar.gz -C /opt/llama.cpp; \
    tar -xzf /tmp/cudart.tar.gz -C /opt/llama.cpp; \
    LLAMA_DIR="$(find /opt/llama.cpp -maxdepth 1 -type d -name "llama-${LLAMA_REF}")"; \
    CUDART_DIR="$(find /opt/llama.cpp -maxdepth 1 -type d -name 'cudart-*')"; \
    printf '#!/bin/sh\nexport LD_LIBRARY_PATH="%s:%s${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"\nexec "%s/llama-server" "$@"\n' \
        "$LLAMA_DIR" "$CUDART_DIR" "$LLAMA_DIR" > /usr/local/bin/llama-server; \
    chmod +x /usr/local/bin/llama-server; \
    rm -f /tmp/llama.tar.gz /tmp/cudart.tar.gz

ENV REPARTEE_LLAMA_SERVER=/usr/local/bin/llama-server

# transcribe.cpp provides the ASR engine. It publishes no prebuilt binaries, so
# it is compiled here.
# fcdf11c includes the qwen3_asr family (Qwen3-ASR 0.6B/1.7B) and cohere_v2.
# Repartee runs qwen3_asr; the pin is the first revision carrying it.
ARG TRANSCRIBE_CPP_REF=fcdf11ce393741db1bf7a84c9d3b6d74c6684866

# nvcc, for the ASR build below. The llama.cpp layer ships CUDA *runtime* only,
# which is enough to run a prebuilt binary but not to compile one.
ARG CUDA_TAG=12.8
RUN set -eux; \
    curl -fsSL -o /tmp/cuda-keyring.deb \
        "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb"; \
    dpkg -i /tmp/cuda-keyring.deb; \
    rm -f /tmp/cuda-keyring.deb; \
    apt-get update; \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential cmake "cuda-nvcc-${CUDA_TAG//./-}" "cuda-cudart-dev-${CUDA_TAG//./-}"; \
    rm -rf /var/lib/apt/lists/*; \
    ln -sfn "/usr/local/cuda-${CUDA_TAG}" /opt/cuda; \
    /opt/cuda/bin/nvcc --version

# Raise BUILD_JOBS if the Docker VM has plenty of RAM.
ARG BUILD_JOBS=4

# libtranscribe is built once as a static library; native/asr-host/build.sh
# links the resident host against it. The host loads the model once and serves
# jobs over stdin, so a recording does not pay an 11 s model load each time.
#
# CUDA is on because REPARTEE_ASR_BACKEND defaults to cuda: the CPU path measured
# ~10x slower on encode+decode (17.6 s vs 0.8 s on a 60 s excerpt), which turns a
# one-minute transcription into twenty. A host built without CUDA fails with
# TRANSCRIBE_ERR_BACKEND when asked for it, so the image has to carry the CUDA
# tree. nvcc comes from the CUDA toolkit the llama.cpp layer already installs.
ARG TRANSCRIBE_CUDA=ON

RUN set -eux; \
    git clone https://github.com/handy-computer/transcribe.cpp /opt/transcribe.cpp; \
    cd /opt/transcribe.cpp; \
    git checkout "${TRANSCRIBE_CPP_REF}"; \
    cmake -S . -B build \
      -DCMAKE_BUILD_TYPE=Release \
      -DTRANSCRIBE_CUDA="${TRANSCRIBE_CUDA}" \
      -DTRANSCRIBE_BUILD_TESTS=OFF \
      -DTRANSCRIBE_BUILD_EXAMPLES=OFF \
      -DTRANSCRIBE_BUILD_TOOLS=OFF; \
    cmake --build build -j"${BUILD_JOBS}"

COPY native/asr-host /opt/asr-host-src
RUN set -eux; \
    bash /opt/asr-host-src/build.sh /opt/transcribe.cpp/build /opt/asr-host/repartee-asr-host

ENV REPARTEE_ASR_BINARY=/opt/asr-host/repartee-asr-host

# Bump to upgrade. Changing this ARG invalidates the omp layer and nothing above it.
ARG OMP_VERSION=v19.2.0

# The presigned CDN resets HTTP/2 streams on the 125 MB binary behind the
# devcontainer proxy (curl exit 92). Shim curl -> HTTP/1.1 + retries.
RUN set -eux; \
    mkdir -p /tmp/curl-shim; \
    printf '#!/bin/sh\nexec /usr/bin/curl --http1.1 --retry 5 --retry-all-errors --retry-delay 2 "$@"\n' \
        > /tmp/curl-shim/curl; \
    chmod +x /tmp/curl-shim/curl

# Official installer, pinned. PI_INSTALL_DIR puts omp in a directory already on
# PATH, so no rc edits and no "omp: command not found".
# bash -o pipefail matters: dash would report success even if the script
# download itself failed.
RUN set -eux; \
    PATH="/tmp/curl-shim:$PATH" \
    PI_INSTALL_DIR="/usr/local/bin" \
    OMP_VERSION="${OMP_VERSION}" \
    bash -o pipefail -c 'curl -fsSL https://omp.sh/install | sh -s -- --binary --ref "$OMP_VERSION"'; \
    omp --version; \
    rm -rf /tmp/curl-shim