#!/bin/bash
set -eux

docker run --rm --name nsys_jax_xla_test -v $(dirname "$0")/profiled:/profiled:ro \
    gitlab-master.nvidia.com:5005/dl/dgx/jax:main-jax-test-amd64 \
    sh -c "pip install --upgrade git+https://github.com/NVIDIA/JAX-Toolbox.git#subdirectory=.github/container/nsys_jax \
           git+https://gitlab-master.nvidia.com/isergachev/nsys_jax_xla.git && \
           nsys-jax-e2e-time /profiled"
