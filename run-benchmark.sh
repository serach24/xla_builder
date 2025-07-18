#!/bin/bash

set -eux

source .env

mkdir -p results
chmod a+w results

docker run --rm --gpus all --network none \
  -v ./results:/results \
  -v ./gemm_fusion_benchmarking_scripts:/opt/gemm_fusion_benchmarking_scripts \
  -v ./benchmark-command.sh:/opt/benchmark-command.sh \
  -e HOST_UID=$(id -u) \
  -e HOST_GID=$(id -g) \
  -e XLA_FLAGS="${XLA_FLAGS}" \
  --name ${CONTAINER_NAME} ${IMG_TAG} \
  bash /opt/benchmark-command.sh 