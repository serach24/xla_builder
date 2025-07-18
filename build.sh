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


# --- Helper Functions ---

setup_workspace() {
    echo "--- Setting up workspace ---"
    # download cudnn
    mkdir -p dist tmp/cudnn
    CUDNN_TAR_FILE="cudnn-linux-x86_64-${CUDNN_VERSION}.tar.xz"
    if [ ! -f "dist/${CUDNN_TAR_FILE}" ]; then
        echo "Downloading cuDNN from https://urm.nvidia.com/artifactory/hw-cudnn-generic/CUDNN${CUDNN_DIR}/${CUDNN_TAR_FILE}"
        wget -O "dist/${CUDNN_TAR_FILE}" \
            "https://urm.nvidia.com/artifactory/hw-cudnn-generic/CUDNN${CUDNN_DIR}/${CUDNN_TAR_FILE}"
    fi
    if [ ! -d "tmp/cudnn/include" ]; then
        tar xf "dist/${CUDNN_TAR_FILE}" -C tmp cudnn/include cudnn/lib
    fi

    # clone source repositories
    [ ! -d "xla" ] && git clone --depth 1 -b ${XLA_BRANCH} ${XLA_REPO} xla
    [ ! -d "cudnn_frontend" ] && git clone --depth 1 -b ${CUDNN_FE_BRANCH} ${CUDNN_FE_REPO} cudnn_frontend
    [ ! -d "hlo" ] && git clone --depth 1 -b ${HLO_BRANCH} ${HLO_REPO} hlo
    [ ! -d "gemm_fusion_benchmarking_scripts" ] && git clone --depth 1 ${BENCHMARK_SCRIPTS_REPO} gemm_fusion_benchmarking_scripts
    echo "--- Workspace setup complete ---"
}

patch_xla() {
    echo "--- Patching XLA ---"
    pushd xla
    if ! patch -R -p1 -s -f --dry-run < ../xla_local_cudnn_frontend.patch; then
      patch -p1 --forward < ../xla_local_cudnn_frontend.patch
    fi
    popd
    echo "--- XLA patching complete ---"
}


# --- Main Commands ---

build() {
    echo "--- Building image from Dockerfile ---"
    setup_workspace
    patch_xla
    docker rmi ${IMG_TAG} || true
    docker build -t ${IMG_TAG} .
    echo "--- Build complete. Image: ${IMG_TAG} ---"
}

dev() {
    DEV_TYPE=${1:-"base"} # Default to 'base' for JAX container
    
    if [ "$DEV_TYPE" == "base" ]; then
        CONTAINER_NAME=${BASE_DEV_CONTAINER_NAME}
        IMAGE_NAME=${BASE_IMAGE}
        echo "--- Starting BASE development shell (from ${IMAGE_NAME}) ---"
    elif [ "$DEV_TYPE" == "local" ]; then
        CONTAINER_NAME=${LOCAL_DEV_CONTAINER_NAME}
        IMAGE_NAME=${IMG_TAG}
        echo "--- Starting LOCAL development shell (from ${IMAGE_NAME}) ---"
        if [[ "$(docker images -q ${IMAGE_NAME} 2> /dev/null)" == "" ]]; then
            echo "Error: Local image '${IMAGE_NAME}' not found."
            echo "Please run './manage.sh build' first to create it."
            exit 1
        fi
    else
        echo "Error: Invalid dev type '${DEV_TYPE}'. Use 'base' or 'local'."
        exit 1
    fi

    echo "--- Starting development shell ---"
    if [ ! "$(docker ps -q -f name=${CONTAINER_NAME})" ]; then
        if [ "$(docker ps -aq -f status=exited -f name=${CONTAINER_NAME})" ]; then
            echo "Restarting existing container..."
            docker start ${CONTAINER_NAME}
        else
            echo "Creating new development container..."
            # Mount all source code directories
            docker create --gpus all -it \
                --name "${CONTAINER_NAME}" \
                --net=host \
                --security-opt seccomp=unconfined \
                --cap-add SYS_PTRACE \
                -v "$(pwd)":/workspace \
                -w /workspace \
                "${IMAGE_NAME}"
            docker start ${CONTAINER_NAME}
        fi
    else
        echo "Container is already running."
    fi

    echo "Attaching to container. To exit, type 'exit'."
    docker exec -it "${CONTAINER_NAME}" bash
}

commit_image() {
    echo "--- Committing BASE container to image ---"
    if [ ! "$(docker ps -aq -f name=${BASE_DEV_CONTAINER_NAME})" ]; then
        echo "Error: Development container '${BASE_DEV_CONTAINER_NAME}' not found."
        echo "Please run './manage.sh dev base' first to create and use it."
        exit 1
    fi
    docker commit "${BASE_DEV_CONTAINER_NAME}" "${IMG_TAG}"
    echo "--- Commit complete. Image created: ${IMG_TAG} ---"
}

push_image() {
    echo "--- Pushing image to registry ---"
    echo "Tagging image as: ${REMOTE_IMG_TAG}"
    docker tag "${IMG_TAG}" "${REMOTE_IMG_TAG}"

    echo "Logging in to registry..."
    docker login "$(echo "${REMOTE_IMG_TAG}" | cut -d/ -f1)"

    echo "Pushing image..."
    docker push "${REMOTE_IMG_TAG}"

    echo "--- Push complete: ${REMOTE_IMG_TAG} ---"
}

cleanup() {
    echo "--- Cleaning up development containers ---"
    # Stop and remove the base dev container
    if [ "$(docker ps -q -f name=${BASE_DEV_CONTAINER_NAME})" ]; then
        docker stop ${BASE_DEV_CONTAINER_NAME}
    fi
    if [ "$(docker ps -aq -f name=${BASE_DEV_CONTAINER_NAME})" ]; then
        docker rm ${BASE_DEV_CONTAINER_NAME}
    fi
    # Stop and remove the local dev container
    if [ "$(docker ps -q -f name=${LOCAL_DEV_CONTAINER_NAME})" ]; then
        docker stop ${LOCAL_DEV_CONTAINER_NAME}
    fi
    if [ "$(docker ps -aq -f name=${LOCAL_DEV_CONTAINER_NAME})" ]; then
        docker rm ${LOCAL_DEV_CONTAINER_NAME}
    fi
    echo "--- Cleanup complete ---"
}

usage() {
    echo "Usage: $0 {build|dev|commit|push|cleanup}"
    echo "  build: (Default) Build a clean image using the Dockerfile."
    echo "  dev [base|local]: Enter a development shell."
    echo "    - base: (Default) Use the pre-built JAX image for rapid development."
    echo "    - local: Use the locally built image (from './manage.sh build') for debugging."
    echo "  commit: Commit the state of the BASE development container to a new image."
    echo "  push: Push the latest image to the remote registry."
    echo "  cleanup: Stop and remove ALL development containers."
    exit 1
}


# --- Command Dispatcher ---
COMMAND=${1:-"build"} # Default command is 'build'

case "$COMMAND" in
    build)
        build
        ;;
    dev)
        shift || true
        dev "$@"
        ;;
    commit)
        commit_image
        ;;
    push)
        push_image
        ;;
    cleanup)
        cleanup
        ;;
    *)
        usage
        ;;
esac 