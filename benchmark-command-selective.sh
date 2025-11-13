#!/bin/bash
 set -eux
 
 # MODIFIED: Read from command-line arguments, not an environment variable
 SELECTED_MODEL_LIST="$@"
 
 echo "Running selective GEMM fusion benchmark..."
 echo "Selected models: ${SELECTED_MODEL_LIST:-ALL}"
 
 # Set up Python path for the benchmark scripts
 export PYTHONPATH="/benchmark_scripts:$PYTHONPATH"
 
 # MODIFIED: Check if arguments were passed, not if an env var is set
 if [ "$#" -gt 0 ]; then
     echo "~_~T Creating selective model directory..."
     mkdir -p /tmp/selected_hlo
 
     # Copy selected model directories to temporary directory
     for model in $SELECTED_MODEL_LIST; do
         echo "~_~S~K Processing model directory: $model"
 
         if [ -d "/opt/hlo/$model" ]; then
             # Copy entire model directory
             mkdir -p "/tmp/selected_hlo/$model"
             cp -r "/opt/hlo/$model"/* "/tmp/selected_hlo/$model/"
         else
             echo "~Z| ~O  Model directory not found: $model"
         fi
     done
 
     HLO_PATH="/tmp/selected_hlo"
 else
     HLO_PATH="/opt/hlo"
 fi
 
# Run the GEMM fusion benchmark (NO --auto_resume for fresh timestamped run)
python3 -c "
import sys
sys.argv = ['xla_gemm_fusion_benchmark', '-o', '/results']
if '${ENABLE_PROFILING:-1}' == '1':
    sys.argv.append('--e2e')  # Enable end-to-end profiling
sys.argv.append('$HLO_PATH')
from xla_gemm_fusion_benchmark.run_benchmark import run_benchmark
run_benchmark()
"

# Change ownership back to host user
#if [ -n "$HOST_UID" ] && [ -n "$HOST_GID" ]; then
#    chown -R "$HOST_UID:$HOST_GID" /results 2>/dev/null
#    echo "Changed ownership of /results to $HOST_UID:$HOST_GID"
#fi

