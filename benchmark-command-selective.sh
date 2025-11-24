#!/bin/bash
set -eux

echo "Running selective GEMM fusion benchmark..."

# Parse command line arguments
SELECTED_MODELS=()
while [[ $# -gt 0 ]]; do
    case $1 in
        --help|-h)
            echo "Usage: $0 [models...]"
            echo ""
            echo "Examples:"
            echo "  $0                                    # Run all models"
            echo "  $0 maxtext/default_gpt/1N1G           # Run single model"
            echo "  $0 t5x-training-1gpu vit-bs512-training-8gpu  # Run multiple models"
            echo "  $0 openxla                            # Run all OpenXLA models"
            echo "  $0 gemma2-gdm-oss                     # Run all Gemma2-GDM models"
            exit 0
            ;;
        *)
            SELECTED_MODELS+=("$1")
            shift
            ;;
    esac
done

# Set up Python path for the benchmark scripts
export PYTHONPATH="/benchmark_scripts:$PYTHONPATH"

# Debug: Check if benchmark_scripts directory exists and what's in it
echo "🔍 Debug: Checking benchmark_scripts directory..."
ls -la /benchmark_scripts/ || echo "❌ /benchmark_scripts/ not found"
ls -la /benchmark_scripts/xla_gemm_fusion_benchmark/ || echo "❌ xla_gemm_fusion_benchmark not found"
ls -la /benchmark_scripts/xla_gemm_fusion_benchmark/xla/ || echo "❌ xla subdirectory not found"

# Ensure results directory exists
mkdir -p /results

# Create a selective HLO directory if models are specified
if [ ${#SELECTED_MODELS[@]} -gt 0 ]; then
    echo "📋 Selected models:"
    for model in "${SELECTED_MODELS[@]}"; do
        echo "  - $model"
    done
    
    echo "🔧 Creating selective model directory..."
    mkdir -p /tmp/selected_hlo
    
    # Copy selected model directories to temporary directory
    for model in "${SELECTED_MODELS[@]}"; do
        echo "📋 Processing model directory: $model"
        
        if [ -d "/opt/hlo/$model" ]; then
            # Copy entire model directory
            mkdir -p "/tmp/selected_hlo/$model"
            cp -r "/opt/hlo/$model"/* "/tmp/selected_hlo/$model/"
        else
            echo "⚠️  Model directory not found: $model"
        fi
    done
    
    HLO_PATH="/tmp/selected_hlo"
else
    echo "📋 Running ALL available models"
    HLO_PATH="/opt/hlo"
fi

# Run the GEMM fusion benchmark (NO --auto_resume for fresh timestamped run)
python3 -c "
import sys
sys.argv = ['xla_gemm_fusion_benchmark', '-o', '/results', '--dump_library_logs']
if '${ENABLE_PROFILING:-1}' == '1':
    sys.argv.append('--e2e')  # Enable end-to-end profiling
sys.argv.append('${HLO_PATH}')
from xla_gemm_fusion_benchmark.run_benchmark import run_benchmark
run_benchmark()
"

#sys.argv = ['xla_gemm_fusion_benchmark', '-o', '/results']
# Change ownership back to host user
if [ -n "$HOST_UID" ] && [ -n "$HOST_GID" ]; then
    chown -R "$HOST_UID:$HOST_GID" /results
    echo "Changed ownership of /results to $HOST_UID:$HOST_GID"
fi 