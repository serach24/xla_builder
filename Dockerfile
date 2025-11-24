# ============================================================================
# Multi-stage Docker build for XLA tools with custom cuDNN
# Stage 1: Build environment (large, discarded after build)
# Stage 2: Runtime environment (small, only contains binaries)
# ============================================================================

# ============================================================================
# STAGE 1: BUILD
# ============================================================================
ARG BASE_IMAGE=ghcr.io/nvidia/jax:jax-2025-10-10
FROM ${BASE_IMAGE} AS builder

ARG CUDNN_PATH=tmp/cudnn

ENV PYTHONUNBUFFERED=1

# Install build dependencies
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt update && \
    apt install -y python3-pip git graphviz wget

# Install Bazel for building
RUN wget https://github.com/bazelbuild/bazelisk/releases/download/v1.25.0/bazelisk-linux-$(dpkg --print-architecture) -O /usr/bin/bazel && \
    chmod +x /usr/bin/bazel

# Add custom cuDNN to build environment
COPY ${CUDNN_PATH}/include /opt/nvidia/cudnn/include
COPY ${CUDNN_PATH}/lib64 /opt/nvidia/cudnn/lib64
RUN ln -sf lib64 /opt/nvidia/cudnn/lib && \
    echo /opt/nvidia/cudnn/lib/ | tee /etc/ld.so.conf.d/100_custom_cudnn.conf && \
    ldconfig

# Copy source code for building
ADD ./xla /opt/xla
ADD ./cudnn_frontend /opt/cudnn_frontend
ADD ./xla_tools /opt/xla_tools

WORKDIR /opt/xla

# Configure XLA with local CUDA and cuDNN
RUN python configure.py \
    --backend CUDA \
    --cuda_compute_capabilities 9.0,10.0 \
    --nccl \
    --local_cuda_path /usr/local/cuda \
    --local_cudnn_path /opt/nvidia/cudnn

# Install custom DKG tools
RUN echo "Installing custom DKG tools..." && \
    mkdir -p xla/tools/dkg && \
    cp /opt/xla_tools/*.cc xla/tools/dkg/ && \
    cp /opt/xla_tools/BUILD xla/tools/dkg/BUILD

# Build all required binaries with cache mount for fast incremental builds
# NOTE: Added run_hlo_module to the build targets
# Cache mount keeps Bazel cache on host (persists between builds)
# IMPORTANT: Copy binaries in SAME RUN command while mount is active
RUN --mount=type=cache,target=/root/.cache/bazel \
    bazel build \
    //xla/tools/dkg:all \
    //xla/tools/multihost_hlo_runner:hlo_runner_main \
    //xla/tools:run_hlo_module && \
    mkdir -p /opt/binaries && \
    cp bazel-bin/xla/tools/dkg/extract_fusions /opt/binaries/ && \
    cp bazel-bin/xla/tools/dkg/generate_inputs /opt/binaries/ && \
    cp bazel-bin/xla/tools/dkg/output_diff /opt/binaries/ && \
    cp bazel-bin/xla/tools/dkg/run_kernel /opt/binaries/ && \
    cp bazel-bin/xla/tools/multihost_hlo_runner/hlo_runner_main /opt/binaries/ && \
    cp bazel-bin/xla/tools/run_hlo_module /opt/binaries/ && \
    cp bazel-xla/external/cuda_nccl/lib/libnccl.so.2 /opt/binaries/

# Save XLA version info
RUN git show --oneline -s --no-color > /opt/xla_ver.txt

# ============================================================================
# STAGE 2: RUNTIME (MINIMAL)
# ============================================================================
FROM ${BASE_IMAGE} AS runtime

ARG CUDNN_PATH=tmp/cudnn

ENV PYTHONUNBUFFERED=1

# Install only runtime dependencies (no build tools)
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt update && \
    apt install -y --no-install-recommends \
        python3 \
        graphviz \
    && rm -rf /var/lib/apt/lists/*

# Copy custom cuDNN (runtime libraries only)
COPY ${CUDNN_PATH}/include /opt/nvidia/cudnn/include
COPY ${CUDNN_PATH}/lib64 /opt/nvidia/cudnn/lib64
RUN ln -sf lib64 /opt/nvidia/cudnn/lib && \
    echo /opt/nvidia/cudnn/lib/ | tee /etc/ld.so.conf.d/100_custom_cudnn.conf && \
    # Override system cuDNN with our custom version
    cp -f /opt/nvidia/cudnn/lib64/* /usr/local/cuda/lib64/ 2>/dev/null || true && \
    ldconfig

# Copy ONLY the built binaries from builder stage
COPY --from=builder /opt/binaries/* /usr/local/bin/
COPY --from=builder /opt/xla_ver.txt /opt/xla_ver.txt

# Remove system cuDNN libraries that conflict with our custom version
RUN rm -f /lib/x86_64-linux-gnu/libcudnn* /usr/lib/x86_64-linux-gnu/libcudnn*

# Ensure our custom cuDNN is found first at runtime
ENV LD_LIBRARY_PATH="/opt/nvidia/cudnn/lib64:/usr/local/cuda/lib64:/usr/lib/x86_64-linux-gnu/nvshmem/13:$LD_LIBRARY_PATH"

# Verify installation
RUN echo "=== Installed XLA Tools ===" && \
    ls -lh /usr/local/bin/ | grep -E 'extract_fusions|generate_inputs|output_diff|run_kernel|hlo_runner_main|run_hlo_module' && \
    echo "" && \
    echo "=== Custom cuDNN Version ===" && \
    cat /opt/nvidia/cudnn/include/cudnn_version.h 2>/dev/null | grep CUDNN_MAJOR -A 2 || echo "cuDNN version file not found" && \
    echo "" && \
    echo "=== XLA Version ===" && \
    cat /opt/xla_ver.txt

WORKDIR /workspace

# Add helpful labels
LABEL maintainer="XLA Tools Team"
LABEL description="XLA tools with custom cuDNN - optimized runtime image"
LABEL tools="run_hlo_module,hlo_runner_main,extract_fusions,generate_inputs,output_diff,run_kernel"
