#!/bin/bash
set -eux

docker run --rm --gpus 8 --name nsys_jax_xla_test -v $(dirname "$0")/hlo:/hlo:ro \
    gitlab-master.nvidia.com:5005/dl/dgx/jax:main-jax-test-amd64 \
    sh -c "pip install --upgrade \
           git+https://gitlab-master.nvidia.com/isergachev/nsys_jax_xla.git && \
           mpirun --allow-run-as-root -np 8 nsys-jax-profile-hlo -v -r /hlo/maxtext-ici181-llama2-7b"
