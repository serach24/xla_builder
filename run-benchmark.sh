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

# Support for enabling profiling (default is enabled, set ENABLE_PROFILING=0 to disable)
PROFILING_ENV=""
if [ "${ENABLE_PROFILING:-1}" = "1" ]; then
    PROFILING_ENV="-e ENABLE_PROFILING=1"
    echo "Profiling enabled - execution times and nsys reports will be generated"
else
    echo "Profiling disabled - only compilation times will be measured"
fi

docker run --rm --gpus all --network none \
  -v ./results:/results \
  -v ./benchmark_scripts:/benchmark_scripts \
  -v ./benchmark-command.sh:/opt/benchmark-command.sh \
  -e HOST_UID=$(id -u) \
  -e HOST_GID=$(id -g) \
  -e XLA_FLAGS="${XLA_FLAGS}" \
  ${PROFILING_ENV} \
  --name "xla-benchmark-run" \
  ${IMG_TAG} \
  bash /opt/benchmark-command.sh 