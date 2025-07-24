FROM nvcr.io/nvidia/cuda:12.8.1-base-ubuntu24.04 AS base

LABEL org.opencontainers.image.authors="isergachev@nvidia.com"

ENV PYTHONUNBUFFERED=1

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    rm /etc/apt/sources.list.d/cuda.list && \
    apt update && \
    apt install -y wget && \
    wget -O /cuda.deb \
    http://cuda-repo/release-candidates/kitpicks/cuda-r12-8/12.8.1/012/local_installers/cuda-repo-ubuntu2404-12-8-local_12.8.1-570.124.06-1_amd64.deb && \
    dpkg -i /cuda.deb && \
    rm /cuda.deb && \
    cp /var/cuda-repo-ubuntu2404-12-8-local/cuda-*-keyring.gpg /usr/share/keyrings/ && \
    apt update && \
    apt install -y python3-pip git graphviz cuda-toolkit-12-8 && \
    apt purge -y cuda-repo-ubuntu2404-12-8-local

RUN ln -s /usr/local/cuda/targets/x86_64-linux/lib /usr/local/cuda/lib 

ADD ./tmp/cudnn /opt/nvidia/cudnn
RUN echo /opt/nvidia/cudnn/lib/ | tee -a /etc/ld.so.conf.d/989_cudnn.conf && \
    ldconfig

FROM base AS build

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt update && \
    apt install -y \
    lsb-release software-properties-common gnupg file zip && \
    wget -O /llvm.sh https://apt.llvm.org/llvm.sh && \
    bash /llvm.sh 18

RUN wget https://github.com/bazelbuild/bazelisk/releases/download/v1.25.0/bazelisk-linux-$(dpkg --print-architecture) -O /usr/bin/bazel && \
    chmod +x /usr/bin/bazel

ADD ./xla /opt/xla
ADD ./cudnn_frontend /opt/cudnn-frontend
ADD ./.bazelrc.user /opt/xla/

WORKDIR /opt/xla

RUN python3 configure.py --backend cuda --cuda_compiler clang --clang_path="$(which clang-18)" \
    --cuda_compute_capabilities=8.0,8.9,9.0,10.0 --nccl

RUN --mount=type=cache,target=/root/.cache/bazel \
    bazel build xla/tools/multihost_hlo_runner/hlo_runner_main && \
    cp bazel-bin/xla/tools/multihost_hlo_runner/hlo_runner_main / && \
    cp bazel-xla/external/cuda_nccl/lib/libnccl.so.2 /
RUN git show --oneline -s --no-color > /opt/xla_ver.txt


FROM base AS final

COPY --from=build /hlo_runner_main /usr/bin/
COPY --from=build /libnccl.so.2 /usr/local/cuda/lib64
COPY --from=build /opt/xla_ver.txt /opt/
RUN ldconfig

ADD ./benchmarks/hlo /opt/hlo
ADD ./xla /opt/xla
ADD ./benchmark_scripts /benchmark_scripts
ADD ./nsys_jax_xla /nsys_jax_xla

# Add benchmark scripts to Python path for direct module access
ENV PYTHONPATH="/benchmark_scripts"

RUN pip install --break-system-packages \
    git+https://github.com/NVIDIA/JAX-Toolbox.git#subdirectory=.github/container/nsys_jax \
    numpy pandas psutil pyarrow graphviz scour Jinja2 protobuf matplotlib rich scipy tabulate

# Install local nsys_jax_xla package
RUN pip install --break-system-packages -e /nsys_jax_xla

RUN nsys-jax-patch-nsys
RUN install-protoc /usr/local
