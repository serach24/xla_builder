#!/bin/bash
set -eux

# This script is intended to be run inside the container.
# It assumes that necessary directories like /results are mounted.

echo "Running benchmark..."
# XLA_FLAGS are passed as environment variables.
env XLA_FLAGS="${XLA_FLAGS:-}" \
    xla_gemm_fusion_benchmark --auto_resume -o /results /opt/hlo

# When running in docker, the user is often root.
# The results directory is mounted from the host. We need to chown it back to the host user.
# The UID and GID of the host user can be passed as environment variables.
if [ -n "$HOST_UID" ] && [ -n "$HOST_GID" ]; then
    chown -R "$HOST_UID:$HOST_GID" /results
    echo "Changed ownership of /results to $HOST_UID:$HOST_GID"
fi 