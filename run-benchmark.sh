#!/bin/bash
set -eux

# Load configuration. All settings are managed in .env
if [ ! -f ".env" ]; then
    echo "Error: .env file not found."
    echo "Please create it by copying the .env_template file:"
    echo "cp .env_template .env"
    exit 1
fi
source .env

mkdir -p results
chmod a+w results

docker run --rm --gpus all --network none \
  -v ./results:/results \
  -v ./benchmark_scripts:/benchmark_scripts \
  -v ./benchmark-command.sh:/opt/benchmark-command.sh \
  -e HOST_UID=$(id -u) \
  -e HOST_GID=$(id -g) \
  -e XLA_FLAGS="${XLA_FLAGS}" \
  --name "xla-benchmark-run" \
  ${IMG_TAG} \
  bash /opt/benchmark-command.sh 