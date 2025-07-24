#!/bin/bash
set -eux

docker run --rm --gpus 1 --name nsys_jax_xla_test -v $(dirname "$0")/hlo:/hlo:ro \
    gitlab-master.nvidia.com:5005/dl/dgx/jax:main-jax-test-amd64 \
    sh -c "pip install --upgrade \
           git+https://gitlab-master.nvidia.com/isergachev/nsys_jax_xla.git && \
           nsys-jax-profile-hlo -v -r /hlo/maxtext-gpt3-52k"
