#!/bin/bash
set -eux

echo "Running GEMM fusion benchmark..."

export PYTHONPATH="/benchmark_scripts:$PYTHONPATH"

python3 -c "
import sys
sys.argv = ['xla_gemm_fusion_benchmark', '-o', '/results', '--e2e', '/opt/hlo', '--dump_library_logs']
from xla_gemm_fusion_benchmark.run_benchmark import run_benchmark
run_benchmark()
"
# python3 -c "
# import sys
# sys.argv = ['xla_gemm_fusion_benchmark', '-o', '/results', '--e2e', '/opt/hlo']
# from xla_gemm_fusion_benchmark.run_benchmark import run_benchmark
# run_benchmark()
# "



# Change ownership of results to match host user
if [ -n "${HOST_UID:-}" ] && [ -n "${HOST_GID:-}" ]; then
    find /results -user root -exec chown ${HOST_UID}:${HOST_GID} {} \;
fi 