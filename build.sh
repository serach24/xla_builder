#!/bin/bash
set -euo pipefail

# XLA Builder with Custom cuDNN and cuDNN Frontend
# This script downloads cuDNN, clones XLA and cuDNN frontend, patches XLA, and builds a Docker image

# --- Load Configuration ---
if [ ! -f ".env" ]; then
    echo "Error: .env file not found."
    echo "Please create it by copying the .env_template file:"
    echo "  cp .env_template .env"
    exit 1
fi
source .env

# Set default cuDNN path if not specified
if [ -z "${CUDNN_LOCAL_PATH:-}" ]; then
    CUDNN_LOCAL_PATH="tmp/cudnn"
fi

# Convert to absolute path if relative
if [[ ! "$CUDNN_LOCAL_PATH" = /* ]]; then
    CUDNN_LOCAL_PATH="$(pwd)/${CUDNN_LOCAL_PATH}"
fi

echo "Using cuDNN path: ${CUDNN_LOCAL_PATH}"

# --- Helper Functions ---

setup_workspace() {
    echo "=========================================="
    echo "Setting up workspace"
    echo "=========================================="
    
    # Create directories
    mkdir -p dist
    mkdir -p "$(dirname "${CUDNN_LOCAL_PATH}")"
    
    # Check if custom-built cuDNN already exists
    if [ -d "${CUDNN_LOCAL_PATH}/include" ] && [ -d "${CUDNN_LOCAL_PATH}/lib64" ] && \
       [ -n "$(ls -A "${CUDNN_LOCAL_PATH}/include" 2>/dev/null)" ] && \
       [ -n "$(ls -A "${CUDNN_LOCAL_PATH}/lib64" 2>/dev/null)" ]; then
        echo "✓ Using existing cuDNN at: ${CUDNN_LOCAL_PATH}"
        echo "  (Custom-built or previously extracted)"
        # Verify it has the expected files
        if [ -f "${CUDNN_LOCAL_PATH}/include/cudnn_version.h" ]; then
            CUSTOM_VERSION=$(grep -E "CUDNN_MAJOR|CUDNN_MINOR|CUDNN_PATCHLEVEL" "${CUDNN_LOCAL_PATH}/include/cudnn_version.h" | head -3)
            echo "  Detected version info:"
            echo "${CUSTOM_VERSION}" | sed 's/^/    /'
        fi
    else
        # Download cuDNN from NVIDIA
        echo "Downloading cuDNN ${CUDNN} from NVIDIA..."
        echo "  Will extract to: ${CUDNN_LOCAL_PATH}"
    CUDNN_FILE="cudnn-linux-x86_64-${CUDNN}.tar.gz"
    if [ ! -f "dist/${CUDNN_FILE}" ]; then
            echo "  Downloading from artifactory..."
        wget -O "dist/${CUDNN_FILE}" \
            "https://urm.nvidia.com/artifactory/hw-cudnn-generic/CUDNN/${CUDNN_DIR}/${CUDNN}/${CUDNN_FILE}"
        else
            echo "  Using cached download: dist/${CUDNN_FILE}"
        fi
        
        # Extract cuDNN to the specified path
        echo "  Extracting cuDNN..."
        mkdir -p "${CUDNN_LOCAL_PATH}"
        tar xf "dist/${CUDNN_FILE}" -C "$(dirname "${CUDNN_LOCAL_PATH}")" cudnn/include cudnn/lib64
        # Move extracted cudnn directory to our target path
        if [ "$(basename "${CUDNN_LOCAL_PATH}")" != "cudnn" ]; then
            mv "$(dirname "${CUDNN_LOCAL_PATH}")/cudnn"/* "${CUDNN_LOCAL_PATH}/"
            rmdir "$(dirname "${CUDNN_LOCAL_PATH}")/cudnn"
        fi
    fi
    ln -sf lib64 "${CUDNN_LOCAL_PATH}/lib"

    # Clone cuDNN frontend (required for Docker build)
    if [ ! -d "cudnn_frontend" ]; then
        echo "Cloning cuDNN frontend (branch: ${CUDNN_FE_BRANCH})..."
        git clone --depth 1 -b "${CUDNN_FE_BRANCH}" "${CUDNN_FE_REPO}" cudnn_frontend
    else
        echo "cuDNN frontend repository already exists"
    fi
    
    # XLA is optional - if you have custom XLA, place it here
    # If not present, you can clone it manually or let it be mounted at runtime
    if [ ! -d "xla" ]; then
        echo ""
        echo "Note: XLA directory not found."
        echo "Options:"
        echo "  1. Place your custom XLA here: $(pwd)/xla"
        echo "  2. Clone from upstream: git clone -b ${XLA_BRANCH} ${XLA_REPO} xla"
        echo "  3. Skip for now - you'll build XLA inside the dev container"
        echo ""
    else
        echo "XLA repository found (will be available at /workspace/xla in container)"
    fi
    
    echo "Workspace setup complete"
}

patch_xla() {
    if [ ! -d "xla" ]; then
        echo "XLA directory not found, skipping patch"
        return 0
    fi
    
    echo "=========================================="
    echo "Patching XLA for local cuDNN frontend"
    echo "=========================================="
    
    pushd xla > /dev/null
    
    # Check if already using local path
    if grep -q 'path = "/opt/cudnn_frontend"' third_party/cudnn_frontend/workspace.bzl 2>/dev/null; then
        echo "Already configured to use /opt/cudnn_frontend"
    else
        echo "Warning: XLA not configured for local cuDNN frontend"
        echo "Check: xla/third_party/cudnn_frontend/workspace.bzl"
    fi
    
    popd > /dev/null
    echo "XLA patching complete"
}

build_docker() {
    echo "=========================================="
    echo "Building Docker image: ${IMG_TAG}"
    echo "=========================================="
    
    # Remove old image if it exists (keeps layer cache for faster rebuilds)
    if docker images -q "${IMG_TAG}" 2>/dev/null | grep -q .; then
        echo "Removing old image: ${IMG_TAG}"
        docker rmi "${IMG_TAG}" 2>/dev/null || echo "  (Image may be in use, will overwrite)"
        echo ""
    fi
    
    # Compute relative path for Docker build context
    # Docker build context is the current directory (.)
    BUILD_CONTEXT="$(pwd)"
    if [[ "$CUDNN_LOCAL_PATH" = "$BUILD_CONTEXT"* ]]; then
        # Path is inside build context, make it relative
        CUDNN_RELATIVE_PATH="${CUDNN_LOCAL_PATH#$BUILD_CONTEXT/}"
    else
        echo "Error: cuDNN path must be inside the repository directory"
        echo "  cuDNN path: ${CUDNN_LOCAL_PATH}"
        echo "  Repository: ${BUILD_CONTEXT}"
        echo ""
        echo "Please either:"
        echo "  1. Copy your cuDNN to tmp/cudnn (or another path inside the repo)"
        echo "  2. Create a symlink: ln -s /your/cudnn/path tmp/my-cudnn"
        exit 1
    fi
    
    echo "Using cuDNN at: ${CUDNN_RELATIVE_PATH} (relative to build context)"
    echo "Using base image: ${BASE_IMAGE}"
    
    docker build \
        --build-arg BASE_IMAGE="${BASE_IMAGE}" \
        --build-arg CUDNN_PATH="${CUDNN_RELATIVE_PATH}" \
        -t "${IMG_TAG}" \
        .
    
    echo ""
    echo "=========================================="
    echo "Build complete!"
    echo "Image: ${IMG_TAG}"
    echo "cuDNN from: ${CUDNN_LOCAL_PATH}"
    echo "=========================================="
}

dev_shell() {
    DEV_TYPE=${1:-"base"}
    
    if [ "$DEV_TYPE" == "base" ]; then
        CONTAINER_NAME=${BASE_DEV_CONTAINER_NAME}
        IMAGE_NAME=${BASE_IMAGE}
        echo "Starting BASE development shell (from ${IMAGE_NAME})"
    elif [ "$DEV_TYPE" == "local" ]; then
        CONTAINER_NAME=${LOCAL_DEV_CONTAINER_NAME}
        IMAGE_NAME=${IMG_TAG}
        echo "Starting LOCAL development shell (from ${IMAGE_NAME})"
        if [[ "$(docker images -q "${IMAGE_NAME}" 2> /dev/null)" == "" ]]; then
            echo "Error: Local image '${IMAGE_NAME}' not found."
            echo "Please run './build.sh' first to create it."
            exit 1
        fi
    else
        echo "Error: Invalid dev type '${DEV_TYPE}'. Use 'base' or 'local'."
        exit 1
    fi

    # Check if container exists and is running
    if [ ! "$(docker ps -q -f name="${CONTAINER_NAME}")" ]; then
        if [ "$(docker ps -aq -f status=exited -f name="${CONTAINER_NAME}")" ]; then
            echo "Restarting existing container..."
            docker start "${CONTAINER_NAME}"
        else
            echo "Creating new development container..."
            docker create --gpus all -it \
                --name "${CONTAINER_NAME}" \
                --net=host \
                --security-opt seccomp=unconfined \
                --cap-add SYS_PTRACE \
                -v "$(pwd)/xla":/opt/xla \
                -v "$(pwd)/cudnn_frontend":/opt/cudnn_frontend \
                -v "$(pwd)":/workspace \
                -w /opt/xla \
                "${IMAGE_NAME}"
            docker start "${CONTAINER_NAME}"
        fi
    else
        echo "Container is already running."
    fi

    echo "Attaching to container. To exit, type 'exit'."
    docker exec -it "${CONTAINER_NAME}" bash
}

cleanup() {
    echo "Cleaning up development containers..."
    
    # Stop and remove containers
    for CONTAINER in "${BASE_DEV_CONTAINER_NAME}" "${LOCAL_DEV_CONTAINER_NAME}"; do
        if [ "$(docker ps -q -f name="${CONTAINER}")" ]; then
            docker stop "${CONTAINER}"
        fi
        if [ "$(docker ps -aq -f name="${CONTAINER}")" ]; then
            docker rm "${CONTAINER}"
        fi
    done
    
    echo "Cleanup complete"
}

push_image() {
    echo "=========================================="
    echo "Pushing image to registry"
    echo "=========================================="
    echo "Local image:  ${IMG_TAG}"
    echo "Remote image: ${REMOTE_IMG_TAG}"
    echo ""
    
    # Check if local image exists
    if [[ "$(docker images -q "${IMG_TAG}" 2> /dev/null)" == "" ]]; then
        echo "Error: Local image '${IMG_TAG}' not found."
        echo "Please run './build.sh' first to build it."
        exit 1
    fi
    
    # Tag image
    echo "Tagging image..."
    docker tag "${IMG_TAG}" "${REMOTE_IMG_TAG}"

    # Login to registry
    echo "Logging in to registry..."
    REGISTRY=$(echo "${REMOTE_IMG_TAG}" | cut -d/ -f1)
    docker login "${REGISTRY}"

    # Push image
    echo "Pushing image..."
    docker push "${REMOTE_IMG_TAG}"

    echo ""
    echo "=========================================="
    echo "Push complete!"
    echo "Image: ${REMOTE_IMG_TAG}"
    echo "=========================================="
}

usage() {
    cat << EOF
Usage: $0 [COMMAND]

Commands:
  (no command)  Build development image with custom cuDNN (default)
  build         Same as default - build development environment
  dev [type]    Start development shell
                  base  - Use BASE_IMAGE from .env (default)
                  local - Use locally built development image
  push          Push image to remote registry (set in REMOTE_IMG_TAG)
  cleanup       Remove all development containers
  help          Show this help message

Workflow:
  1. Build development image:
     ./build.sh

  2. Start development container:
     ./build.sh dev local

  3. Inside container, build XLA:
     cd /opt/xla
     bazel build //xla/...

Note: 
  - XLA mounted at /opt/xla/ (changes on host immediately visible)
  - cuDNN frontend at /opt/cudnn_frontend/ (changes on host immediately visible)
  - Custom cuDNN at /opt/nvidia/cudnn/
  
Available tools:
  - hlo_runner_main - Run HLO files
  - extract_fusions - Extract fusion subgraphs from HLO
  - generate_inputs - Generate test inputs for fusions
  - output_diff - Compare outputs between runs
  - run_kernel - Run individual CUDA kernels

Examples:
  ./build.sh              # Build dev image
  ./build.sh dev local    # Start dev container
  ./build.sh push         # Push image to registry
  ./build.sh cleanup      # Remove dev containers

EOF
    exit 0
}

# --- Main ---

COMMAND=${1:-"build"}

case "$COMMAND" in
    build|"")
        setup_workspace
        patch_xla
        build_docker
        ;;
    dev)
        shift || true
        dev_shell "$@"
        ;;
    push)
        push_image
        ;;
    cleanup)
        cleanup
        ;;
    help|--help|-h)
        usage
        ;;
    *)
        echo "Error: Unknown command '$COMMAND'"
        echo "Run './build.sh help' for usage information"
        exit 1
        ;;
esac 
