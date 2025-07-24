#!/bin/bash
set -eux

# Enhanced benchmark script with model selection
# Usage: ./run-benchmark-selective.sh [models...]
# Example: ./run-benchmark-selective.sh maxtext/default_gpt/1N1G t5x-training-1gpu
# Example: ./run-benchmark-selective.sh openxla/gemma3_4b_flax_call
# No args = run all models

# Load configuration
if [ -f .env ]; then
    set -a
    source .env
    set +a
else
    echo "⚠️  No .env file found, using defaults"
    export XLA_FLAGS="--xla_gpu_triton_gemm_any=0 --xla_gpu_exhaustive_tiling_search=0"
    export ENABLE_PROFILING=1
fi

# Function to list all available models
list_models() {
    echo "📋 Available models:"
    echo ""
    echo "🔹 MaxText Models:"
    find benchmarks/hlo/maxtext -name "*.before_optimizations.*" | sed 's|benchmarks/hlo/||' | sed 's|/[^/]*$||' | sort | uniq | sed 's/^/  /'
    echo ""
    echo "🔹 T5X/ViT Models:"
    find benchmarks/hlo -maxdepth 2 -name "*.before_optimizations.*" | grep -v maxtext | sed 's|benchmarks/hlo/||' | sed 's|/[^/]*$||' | sort | uniq | sed 's/^/  /'
    echo ""
    echo "🔹 Other Model Directories (contain .hlo files):"
    find benchmarks/hlo -maxdepth 1 -type d -not -name "maxtext" -not -name "hlo" | sed 's|benchmarks/hlo/||' | grep -v '^$' | sort | sed 's/^/  /'
    echo ""
    echo "Note: OpenXLA and Gemma2-GDM directories contain individual .hlo files"
    echo "      Use the directory name (e.g., 'openxla' or 'gemma2-gdm-oss')"
}

# Parse arguments
SELECTED_MODELS=()
SHOW_HELP=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --help|-h)
            SHOW_HELP=true
            shift
            ;;
        --list|-l)
            list_models
            exit 0
            ;;
        *)
            SELECTED_MODELS+=("$1")
            shift
            ;;
    esac
done

if [ "$SHOW_HELP" = true ]; then
    echo "Usage: $0 [OPTIONS] [models...]"
    echo ""
    echo "Options:"
    echo "  --help, -h     Show this help"
    echo "  --list, -l     List all available models"
    echo ""
    echo "Examples:"
    echo "  $0                                    # Run all models"
    echo "  $0 maxtext/default_gpt/1N1G           # Run single MaxText model"
    echo "  $0 t5x-training-1gpu vit-bs512-training-8gpu  # Run multiple models"
    echo "  $0 openxla                            # Run all OpenXLA models"
    echo "  $0 gemma2-gdm-oss                     # Run all Gemma2-GDM models"
    echo ""
    echo "Model Types:"
    echo "  - MaxText: maxtext/MODEL_NAME/CONFIG (e.g., maxtext/llama3-8b/1N8G)"
    echo "  - T5X/ViT: DIRECT_NAME (e.g., t5x-training-1gpu)"
    echo "  - OpenXLA: openxla (directory containing .hlo files)" 
    echo "  - Gemma2: gemma2-gdm-oss (directory containing .hlo files)"
    echo ""
    list_models
    exit 0
fi

echo "🎯 HLO Benchmark with Model Selection"
echo "📊 Profile mode: ${ENABLE_PROFILING:-1}"
echo "🔧 XLA_FLAGS: $XLA_FLAGS"

# Create results directory
mkdir -p results
chmod a+w results

# Build model list for Docker container
MODEL_LIST_ARG=""
if [ ${#SELECTED_MODELS[@]} -gt 0 ]; then
    echo "📋 Selected models:"
    for model in "${SELECTED_MODELS[@]}"; do
        echo "  - $model"
        # Validate model exists (should be a directory)
        if [ ! -d "benchmarks/hlo/$model" ]; then
            echo "❌ Model directory not found: benchmarks/hlo/$model"
            echo "   Use --list to see available models"
            exit 1
        fi
    done
    MODEL_LIST_ARG="${SELECTED_MODELS[*]}"
else
    echo "📋 Running ALL available models"
fi

# Support for enabling profiling
PROFILING_ENV=""
if [ "${ENABLE_PROFILING:-1}" = "1" ]; then
    PROFILING_ENV="-e ENABLE_PROFILING=1"
    echo "✅ Profiling enabled - execution times and nsys reports will be generated"
else
    echo "⚡ Profiling disabled - only compilation times will be measured"
fi

# Create enhanced benchmark command
cat > benchmark-command-selective.sh << 'EOF'
#!/bin/bash
set -eux

echo "Running selective GEMM fusion benchmark..."
echo "Selected models: ${SELECTED_MODEL_LIST:-ALL}"

# Set up Python path for the benchmark scripts
export PYTHONPATH="/benchmark_scripts:$PYTHONPATH"

# Create a selective HLO directory if models are specified
if [ -n "${SELECTED_MODEL_LIST:-}" ]; then
    echo "🔧 Creating selective model directory..."
    mkdir -p /tmp/selected_hlo
    
    # Copy selected model directories to temporary directory
    for model in $SELECTED_MODEL_LIST; do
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
if [ -n "$HOST_UID" ] && [ -n "$HOST_GID" ]; then
    chown -R "$HOST_UID:$HOST_GID" /results
    echo "Changed ownership of /results to $HOST_UID:$HOST_GID"
fi
EOF

chmod +x benchmark-command-selective.sh

echo "🚀 Starting Docker container..."

docker run --rm --gpus all --network none \
  -v ./results:/results \
  -v ./benchmark_scripts:/benchmark_scripts \
  -v ./benchmark-command-selective.sh:/opt/benchmark-command.sh \
  -e HOST_UID=$(id -u) \
  -e HOST_GID=$(id -g) \
  -e XLA_FLAGS="${XLA_FLAGS}" \
  -e SELECTED_MODEL_LIST="$MODEL_LIST_ARG" \
  ${PROFILING_ENV} \
  --name "xla-benchmark-selective" \
  xla-custom-benchmark:latest \
  bash /opt/benchmark-command.sh

echo "✅ Selective benchmark completed!"
echo "📁 Results saved to: ./results/"

# Clean up
rm -f benchmark-command-selective.sh 