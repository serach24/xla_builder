#!/bin/bash
set -e

# -----------------------------------------------------------------------------
# A script to build a custom JAX container with specified versions of
# CUDA, cuDNN, NCCL, XLA, JAX, etc. and push to a GitLab registry
# -----------------------------------------------------------------------------

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Log a message with color
log_message() {
  local color="$1"
  local message="$2"
  echo -e "${color}${message}${NC}"
}

# Log an informational message
log_info() {
  log_message "${BLUE}" "$1"
}

# Log a success message
log_success() {
  log_message "${GREEN}" "$1"
}

# Log a warning message
log_warning() {
  log_message "${YELLOW}" "$1"
}

# Log an error message
log_error() {
  log_message "${RED}" "$1"
}

# Check for required tools
check_required_tools() {
  log_info "Checking for required tools..."
  local missing_tools=()

  # List of required tools
  local tools=("git" "docker" "curl" "tar" "sed" "grep" "yq")

  for tool in "${tools[@]}"; do
    if ! command -v "$tool" &> /dev/null; then
      missing_tools+=("$tool")
    fi
  done

  # Check Docker is running
  if command -v docker &> /dev/null; then
    if ! docker info &> /dev/null; then
      log_error "Docker is installed but not running. Please start Docker service."
      exit 1
    fi
  fi

  if [ ${#missing_tools[@]} -ne 0 ]; then
    log_error "Missing required tools: ${missing_tools[*]}"
    log_error "Please install these tools and try again."
    exit 1
  fi

  log_success "All required tools are available."
}

# Function to detect if a path is local or remote
is_local_path() {
  local path="$1"
  # Return true (0) if it's a local directory or file
  if [ -e "$path" ]; then
    return 0
  fi
  # Return false (1) if it looks like a URL
  if [[ "$path" == http* || "$path" == git* || "$path" == ftp* ]]; then
    return 1
  fi
  # If it doesn't exist locally and doesn't look like a URL, warn and assume remote
  log_warning "Warning: Path '$path' doesn't exist locally and doesn't look like a URL."
  log_warning "Assuming it's a remote repository or URL."
  return 1
}

# Function to detect if a path is GitLab internal repository
is_gitlab_internal_repo() {
  local path="$1"

  # Check if path contains "gitlab" first
  if [[ "$path" == *gitlab* ]];then
    if [[ "$path" == ssh://* ]]; then
      # Valid GitLab SSH URL
      return 0
    else
      # Found GitLab in the URL but not using SSH protocol - FATAL ERROR
      log_error "ERROR: GitLab repository detected but not using SSH protocol: ${path}"
      log_error "For internal GitLab repositories, SSH protocol is REQUIRED."
      log_error "Aborting build to prevent authentication issues."
      exit 1
    fi
  fi

  # Not a GitLab URL
  return 1
}

# Handle build errors
handle_build_error() {
  local stage=$1
  local exit_code=$2
  log_error "Error: ${stage} stage failed with exit code ${exit_code}"
  log_error "Build process aborted."
  exit $exit_code
}

# Function to extract version from a filename
extract_version_from_filename() {
  local filename="$1"
  local pattern="$2"
  local default_value="$3"

  if [[ "$filename" =~ $pattern ]]; then
    echo "${BASH_REMATCH[1]}"
    return 0
  fi

  # Return the default value if pattern not found
  echo "$default_value"
  return 1
}

# Default values
CUDA_BASE_IMAGE=""
JAX_TOOLBOX_REPO="https://github.com/NVIDIA/JAX-Toolbox.git"
JAX_TOOLBOX_REF="main"
JAX_VERSION="0.4.33"
JAX_PATH="https://github.com/google/jax.git"  # Can be local path or repo URL
JAX_REF="main"
XLA_PATH="https://github.com/openxla/xla.git"  # Can be local path or repo URL
XLA_REF="main"
TE_PATH="https://github.com/NVIDIA/TransformerEngine.git"  # Can be local path or repo URL
TE_REF="main"
CUDNN_VERSION=""  #
CUDNN_VERSION=""  # cudnn version for hermetic cuda build
CUDNN_PATH=""     # Can be local tar file or URL to tar file
NCCL_VERSION=""   # nccl version for hermetic cuda build
NCCL_PATH=""      # Can be local tar file or URL to tar file
CUDA_VERSION=""   # cuda version for hermetic cuda build
CUDA_PATH=""      # Can be local tar file or URL to tar file
PUSH_IMAGE=false
SOURCE_OVERRIDES=""
TAG="" # Custom tag for the container image
GITLAB_REGISTRY="gitlab-master.nvidia.com:5005"
PROJECT_DOMAIN="dl/dgx/jax"

# Build paths inside the container
BUILD_PATH_INT_CUDA="/usr/local/cuda"
BUILD_PATH_INT_CUDNN="/opt/nvidia/cudnn"
BUILD_PATH_INT_NCCL="/opt/nvidia/nccl"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# Variables that will be set during execution
WORK_DIR=""
BUILD_ID=""
TIMESTAMP=""
IMAGE_TAG=""
LOCAL_TAG=""
BUILD_CONTEXT=""
BUILD_ARGS=""
BASE_DOCKERFILE=""
JAX_DOCKERFILE=""

# Path status variables
JAX_IS_LOCAL=false
XLA_IS_LOCAL=false
TE_IS_LOCAL=false
CUDA_IS_LOCAL=false
CUDNN_IS_LOCAL=false
NCCL_IS_LOCAL=false
JAX_IS_GITLAB=false
XLA_IS_GITLAB=false
TE_IS_GITLAB=false
NCCL_IS_GITLAB=false

# Usage Information
print_usage() {
  echo -e "${BLUE}Usage:${NC} $0 [options]"
  echo ""
  echo "Options:"
  echo "  --cuda_base_image IMAGE     Specify the CUDA base image (default: ${CUDA_BASE_IMAGE})"
  echo "  --jax_toolbox_ref REF       Specify the JAX Toolbox repo branchh (default: main)"
  echo "  --jax_version VERSION       Specify the JAX version for PyPI installation (default: ${JAX_VERSION})"
  echo "  --jax_path PATH_OR_URL      Specify a local JAX directory or repository URL (default: ${JAX_PATH})"
  echo "  --jax_ref REF               Specify the JAX branch (default: main)"
  echo "  --xla_path PATH_OR_URL      Specify a local XLA directory or repository URL"
  echo "  --xla_ref REF               Specify the XLA branch (when using repository URL)"
  echo "  --te_path PATH_OR_URL       Specify a local Transformer Engine directory or repository URL"
  echo "  --te_ref REF                Specify the Transformer Engine branch (when using repository URL)"
  echo "  --cuda_path PATH_OR_URL     Specify a local CUDA tarball or URL to CUDA tarball"
  echo "  --cudnn_path PATH_OR_URL    Specify a local cuDNN tarball or URL to cuDNN tarball"
  echo "  --nccl_path PATH_OR_URL     Specify a local NCCL tarball or URL to NCCL tarball"
  echo "  --source_overrides OVERRIDES Additional source overrides (advanced)"
  echo "  --tag TAG                   Specify a custom tag for the container (default: auto-generated from date)"
  echo "  --push                      Push the built image to the GitLab registry"
  echo ""
    echo "Examples:"
  echo "  $0 --jax_path ./my-jax-dir --tag my-custom-tag --push"
  echo "  $0 --jax_path https://github.com/google/jax.git --jax-ref fix_crash # Use specific JAX version"
  echo "  $0 --cuda_path ~/downloads/cuda_12.2.0_535.54.03_linux.run  # Use local CUDA installer"
  echo "  $0 --cudnn_path ~/downloads/cudnn-linux-x86_64-8.9.5.29_cuda12-archive.tar.xz  # Use local cuDNN tarball"
  echo "  $0 --nccl_path ~/downloads/nccl_2.18.3-1+cuda12.0_x86_64.txz  # Use local NCCL tarball"
  echo ""
}

# Argument parsing
parse_arguments() {
  while [ "$#" -gt 0 ]; do
    case "$1" in
      --help|-h) print_usage; exit 0 ;;
      --cuda_base_image) CUDA_BASE_IMAGE="$2"; shift 2 ;;
      --jax_toolbox_ref) JAX_TOOLBOX_REF="$2"; shift 2 ;;
      --jax_version) JAX_VERSION="$2"; shift 2 ;;
      --jax_path)
        JAX_PATH="$2"
        shift 2
        ;;
      --jax_ref) JAX_REF="$2"; shift 2 ;;
      --xla_path)
        XLA_PATH="$2"
        shift 2
        ;;
      --xla_ref) XLA_REF="$2"; shift 2 ;;
      --te_path)
        TE_PATH="$2"
        shift 2
        ;;
      --te_ref) TE_REF="$2"; shift 2 ;;
      --cuda_path)
        CUDA_PATH="$2"
        shift 2
        ;;
      --cudnn_path)
        CUDNN_PATH="$2"
        shift 2
        ;;
      --nccl_path)
        NCCL_PATH="$2"
        shift 2
        ;;
      --source_overrides) SOURCE_OVERRIDES="$2"; shift 2 ;;
      --tag) TAG="$2"; shift 2 ;;
      --push) PUSH_IMAGE=true; shift ;;
      *) log_error "Unknown parameter passed: $1"; print_usage; exit 1 ;;
    esac
  done
}

# Image tag creation
create_image_tag() {
  # Create unique identifier for this build
  BUILD_ID="local_custom_build_"$(date +%Y%m%d%H%M%S)
  TIMESTAMP=$(date +%Y-%m-%d)

  # Use custom tag if provided, otherwise use auto-generated ID
  IMAGE_TAG=${TAG:-"${BUILD_ID}-${TIMESTAMP}"}
  LOCAL_TAG=${TAG:-"jax:${BUILD_ID}"}
}

# Path detection
detect_path_types() {
  # Check if paths are local directories or remote repositories
  if [ -n "$JAX_PATH" ]; then
    if is_local_path "$JAX_PATH"; then
      JAX_IS_LOCAL=true
      log_info "Using local JAX directory: ${JAX_PATH}"
      # Resolve to absolute path if needed
      if [[ ! "$JAX_PATH" = /* ]]; then
        JAX_PATH="$(realpath "$JAX_PATH")"
      fi
    elif is_gitlab_internal_repo "$JAX_PATH"; then
      JAX_IS_GITLAB=true
      JAX_IS_LOCAL=false
      log_info "Using GitLab internal JAX repository: ${JAX_PATH}"
    else
      JAX_IS_LOCAL=false
      JAX_IS_GITLAB=false
      log_info "Using remote JAX repository: ${JAX_PATH}"
    fi
  fi

  if [ -n "$XLA_PATH" ]; then
    if is_local_path "$XLA_PATH"; then
      XLA_IS_LOCAL=true
      log_info "Using local XLA directory: ${XLA_PATH}"
      # Resolve to absolute path if needed
      if [[ ! "$XLA_PATH" = /* ]]; then
        XLA_PATH="$(realpath "$XLA_PATH")"
      fi
    elif is_gitlab_internal_repo "$XLA_PATH"; then
      XLA_IS_GITLAB=true
      XLA_IS_LOCAL=false
      log_info "Using GitLab internal XLA repository: ${XLA_PATH}"
    else
      XLA_IS_LOCAL=false
      XLA_IS_GITLAB=false
      log_info "Using remote XLA repository: ${XLA_PATH}"
    fi
  fi

  if [ -n "$TE_PATH" ]; then
    if is_local_path "$TE_PATH"; then
      TE_IS_LOCAL=true
      log_info "Using local Transformer Engine directory: ${TE_PATH}"
      # Resolve to absolute path if needed
      if [[ ! "$TE_PATH" = /* ]]; then
        TE_PATH="$(realpath "$TE_PATH")"
      fi
    elif is_gitlab_internal_repo "$TE_PATH"; then
      TE_IS_GITLAB=true
      TE_IS_LOCAL=false
      log_info "Using GitLab internal Transformer Engine repository: ${TE_PATH}"
    else
      TE_IS_LOCAL=false
      TE_IS_GITLAB=false
      log_info "Using remote Transformer Engine repository: ${TE_PATH}"
    fi
  fi

  # Check if CUDA file is local or remote
  if [ -n "$CUDA_PATH" ]; then
    CUDA_FILENAME=$(basename "$CUDA_PATH")
    if is_local_path "$CUDA_PATH"; then
      CUDA_IS_LOCAL=true
      log_info "Using local CUDA file: ${CUDA_PATH}"
      # Resolve to absolute path if needed
      if [[ ! "$CUDA_PATH" = /* ]]; then
        CUDA_PATH="$(realpath "$CUDA_PATH")"
      fi
    else
      CUDA_IS_LOCAL=false
      log_info "Using remote CUDA file: ${CUDA_PATH}"
    fi
  fi

  # Check if cuDNN file is local or remote
  if [ -n "$CUDNN_PATH" ]; then
    CUDNN_FILENAME=$(basename "$CUDNN_PATH")
    if is_local_path "$CUDNN_PATH"; then
      CUDNN_IS_LOCAL=true
      log_info "Using local cuDNN file: ${CUDNN_PATH}"
      # Resolve to absolute path if needed
      if [[ ! "$CUDNN_PATH" = /* ]]; then
        CUDNN_PATH="$(realpath "$CUDNN_PATH")"
      fi
    else
      CUDNN_IS_LOCAL=false
      log_info "Using remote cuDNN file: ${CUDNN_PATH}"
    fi
  fi

  # Check if NCCL file is local or remote
  if [ -n "$NCCL_PATH" ]; then
    NCCL_FILENAME=$(basename "$NCCL_PATH")
    if is_local_path "$NCCL_PATH"; then
      NCCL_IS_LOCAL=true
      log_info "Using local NCCL file: ${NCCL_PATH}"
      # Resolve to absolute path if needed
      if [[ ! "$NCCL_PATH" = /* ]]; then
        NCCL_PATH="$(realpath "$NCCL_PATH")"
      fi
    else
      NCCL_IS_LOCAL=false
      NCCL_IS_GITLAB=false
      log_info "Using remote NCCL file: ${NCCL_PATH}"
    fi
  fi
}

# Print configuration
print_configuration() {
  log_success "=== JAX Container Build Configuration ==="
  echo -e "CUDA Base Image:   ${YELLOW}${CUDA_BASE_IMAGE}${NC}"
  echo -e "JAX Toolbox Repo:  ${YELLOW}${JAX_TOOLBOX_REPO}${NC}"
  echo -e "JAX Toolbox Ref:   ${YELLOW}${JAX_TOOLBOX_REF}${NC}"
  echo -e "JAX Version:       ${YELLOW}${JAX_VERSION}${NC}"
  echo -e "JAX Path:          ${YELLOW}${JAX_PATH}${NC}"
  if [ "$JAX_IS_LOCAL" = true ]; then
    echo -e "  (Using local JAX directory)"
  else
    echo -e "  (Using remote repository)"
    echo -e "JAX Reference:     ${YELLOW}${JAX_REF:-"(none)"}${NC}"
  fi
  echo -e "XLA Path:          ${YELLOW}${XLA_PATH:-"(default)"}${NC}"
  if [ "$XLA_IS_LOCAL" = true ]; then
    echo -e "  (Using local XLA directory)"
  elif [ -n "$XLA_PATH" ] && [ "$XLA_IS_LOCAL" = false ]; then
    echo -e "  (Using remote repository)"
    echo -e "XLA Reference:     ${YELLOW}${XLA_REF:-"(none)"}${NC}"
  fi
  echo -e "TE Path:           ${YELLOW}${TE_PATH:-"(none)"}${NC}"
  if [ "$TE_IS_LOCAL" = true ]; then
    echo -e "  (Using local Transformer Engine directory)"
  elif [ -n "$TE_PATH" ] && [ "$TE_IS_LOCAL" = false ]; then
    echo -e "  (Using remote repository)"
    echo -e "TE Reference:      ${YELLOW}${TE_REF:-"(none)"}${NC}"
  fi
  if [ -n "$CUDA_PATH" ]; then
    if [ "$CUDA_IS_LOCAL" = true ]; then
      echo -e "  (Using local CUDA file: ${CUDA_PATH})"
    else
      echo -e "  (Using remote CUDA file: ${CUDA_PATH})"
    fi
  fi
  if [ -n "$CUDNN_PATH" ]; then
    if [ "$CUDNN_IS_LOCAL" = true ]; then
      echo -e "  (Using local cuDNN file: ${CUDNN_PATH})"
    else
      echo -e "  (Using remote cuDNN file: ${CUDNN_PATH})"
    fi
  fi
  if [ -n "$NCCL_PATH" ]; then
    if [ "$NCCL_IS_LOCAL" = true ]; then
      echo -e "  (Using local NCCL file: ${NCCL_PATH})"
    else
      echo -e "  (Using remote NCCL file: ${NCCL_PATH})"
    fi
  fi
  
  echo -e "SM Architectures:  ${YELLOW}${SM_LIST}${NC}"
  echo -e "Source Overrides:  ${YELLOW}${SOURCE_OVERRIDES:-"(none)"}${NC}"
  echo -e "Image Tag:         ${YELLOW}${IMAGE_TAG}${NC}"
  echo -e "Push Image:        ${YELLOW}${PUSH_IMAGE}${NC}"
  log_success "=========================================="
}

# Initialize working directory
setup_workspace() {
  # Create a temporary directory
  WORK_DIR=$(mktemp -d)
  log_info "Working directory: ${WORK_DIR}"
  BUILD_DIR="$WORK_DIR/build"
  BUILD_CONTEXT="$WORK_DIR/build"

  # Create subdirectories
  mkdir -p "$BUILD_DIR"
  mkdir -p "$BUILD_CONTEXT"
  mkdir -p "$BUILD_DIR/scripts"

  # Set up dockerfile paths
  BASE_DOCKERFILE="$WORK_DIR/build/Dockerfile.base"
  JAX_DOCKERFILE="$WORK_DIR/build/Dockerfile.jax"
}

# Clone a repository with specific parameters
clone_repository() {
  local repo_url="$1"
  local target_dir="$2"
  local ref="$3"
  local repo_name="$4"
  local copy_path="$5"
  local dest_path="$6"

  log_info "Cloning ${repo_name:-repository} from ${repo_url}..."
  cd "$WORK_DIR"
  git clone "$repo_url" "$target_dir"
  cd "$target_dir"

  if [ -n "$ref" ] && [ "$ref" != "main" ]; then
    log_info "Checking out reference: ${ref}"
    git checkout "$ref"
  fi

  local revision=$(git rev-parse HEAD)
  log_success "${repo_name:-Repository} revision: ${revision}"

  # If copy path and destination are provided, copy files
  if [ -n "$copy_path" ] && [ -n "$dest_path" ]; then
    log_info "Copying files from ${copy_path} to ${dest_path}..."
    mkdir -p "$dest_path"
    cp -r "$copy_path"/* "$dest_path/"
  fi
  cd "$WORK_DIR"

  # Return the revision for use by the caller
  echo "$revision"
}

# Setup build context for Docker
setup_build_context() {
  log_info "Setting up build context..."

  # Check if we need a custom build context
    # Handle local repositories
    handle_local_jax
    handle_local_xla
    handle_local_te

    # Handle local files
    handle_local_cuda
    handle_local_cudnn
    handle_local_nccl

    # Handle GitLab repositories
    handle_gitlab_jax
    handle_gitlab_xla
    handle_gitlab_te
}

# Handle local JAX dir
handle_local_jax() {
  if [ "$JAX_IS_LOCAL" = true ]; then
    log_info "Copying local JAX repository to build context..."

    # Create directory for jax in context
    local JAX_DIR_PATH="$BUILD_CONTEXT/jax"
    mkdir -p $JAX_DIR_PATH
    cp -r "$JAX_PATH/." "$JAX_DIR_PATH/"

    # Replace git-clone.sh line with COPY command for JAX from Dockerfile.jax if it exists
    if [ -f "$WORK_DIR/build/Dockerfile.jax" ]; then
      sed -i '/git-clone.sh ${URLREF_JAX} ${SRC_PATH_JAX}/d' "$WORK_DIR/build/Dockerfile.jax"
      sed -i '/ADD build-jax.sh build-te.sh local_cuda_arch \/usr\/local\/bin\//i COPY jax \${SRC_PATH_JAX}/' "$WORK_DIR/build/Dockerfile.jax"
      log_info "Replaced git-clone.sh with COPY instruction in Dockerfile.jax"
    fi
  fi
}

# Handle local XLA repository
handle_local_xla() {
  if [ "$XLA_IS_LOCAL" = true ]; then
    log_info "Copying local XLA repository to build context..."

    # Create directory for xla in context
    local XLA_DIR_PATH="$BUILD_CONTEXT/xla"
    mkdir -p $XLA_DIR_PATH
    cp -r "$XLA_PATH/." "$XLA_DIR_PATH/"

    # Remove git-clone.sh line for XLA from Dockerfile.jax if it exists
    if [ -f "$WORK_DIR/build/Dockerfile.jax" ]; then
      sed -i '/git-clone.sh ${URLREF_XLA} ${SRC_PATH_XLA}/d' "$WORK_DIR/build/Dockerfile.jax"
      sed -i '/ADD build-jax.sh build-te.sh local_cuda_arch \/usr\/local\/bin\//i COPY xla \${SRC_PATH_XLA}/' "$WORK_DIR/build/Dockerfile.jax"
      log_info "Replaced git-clone.sh with COPY instruction in Dockerfile.jax"
    fi
  fi
}

# Handle local Transformer Engine repository
handle_local_te() {
  if [ "$TE_IS_LOCAL" = true ]; then
    log_info "Copying local Transformer Engine repository to build context..."

    # Create directory for te in context
    local TE_DIR_PATH="$BUILD_CONTEXT/te"
    mkdir -p $TE_DIR_PATH
    cp -r "$TE_PATH/." "$TE_DIR_PATH/"

    # Remove git-clone.sh line for TE from Dockerfile.jax if it exists
    if [ -f "$WORK_DIR/build/Dockerfile.jax" ]; then
      sed -i '/git-clone.sh ${URLREF_TRANSFORMER_ENGINE} ${SRC_PATH_TRANSFORMER_ENGINE}/d' "$WORK_DIR/build/Dockerfile.jax"
      sed -i '/ADD build-jax.sh build-te.sh local_cuda_arch \/usr\/local\/bin\//i COPY te \${SRC_PATH_TRANSFORMER_ENGINE}/' "$WORK_DIR/build/Dockerfile.jax"
      log_info "Replaced git-clone.sh with COPY instruction in Dockerfile.jax"
    fi
  fi
}

# Handle local CUDA file
handle_local_cuda() {
  if [ "$CUDA_IS_LOCAL" = true ]; then
    log_info "Copying local CUDA file to build context..."
    CUDA_INSTALLER_PATH="$BUILD_CONTEXT/cuda_installer"
    mkdir -p "$CUDA_INSTALLER_PATH"
    cp "$CUDA_PATH" "$CUDA_INSTALLER_PATH/$CUDA_FILENAME"
    CUDA_INSTALLER_PATH_RELATIVE="cuda_installer/$CUDA_FILENAME"
    # Add build arg to indicate local CUDA file is being used
    BUILD_ARGS="$BUILD_ARGS --build-arg CUDA_LOCAL=true --build-arg CUDA_INSTALLER=/tmp/$CUDA_FILENAME"
  elif [ -n "$CUDA_PATH" ]; then
    # Remote URL for CUDA
    log_info "Using remote CUDA URL: $CUDA_PATH"
    BUILD_ARGS="$BUILD_ARGS --build-arg CUDA_LOCAL=false --build-arg CUDA_INSTALLER=$CUDA_PATH"
  fi
}

# Handle local cuDNN file
handle_local_cudnn() {
  if [ "$CUDNN_IS_LOCAL" = true ]; then
    log_info "Copying local cuDNN file to build context..."
    CUDNN_INSTALLER_PATH="$BUILD_CONTEXT/cudnn_installer"
    mkdir -p "$CUDNN_INSTALLER_PATH"
    cp "$CUDNN_PATH" "$CUDNN_INSTALLER_PATH/$CUDNN_FILENAME"
    CUDNN_INSTALLER_PATH_RELATIVE="cudnn_installer/$CUDNN_FILENAME"
    # Add build arg to indicate local cuDNN file is being used
    BUILD_ARGS="$BUILD_ARGS --build-arg CUDNN_LOCAL=true --build-arg CUDNN_INSTALLER=/tmp/$CUDNN_FILENAME"
  elif [ -n "$CUDNN_PATH" ]; then
    # Remote URL for cuDNN
    log_info "Using remote cuDNN URL: $CUDNN_PATH"
    BUILD_ARGS="$BUILD_ARGS --build-arg CUDNN_LOCAL=false --build-arg CUDNN_INSTALLER=$CUDNN_PATH"
  fi
}

# Handle local NCCL file
handle_local_nccl() {
  if [ "$NCCL_IS_LOCAL" = true ]; then
    log_info "Copying local NCCL file to build context..."
    NCCL_INSTALLER_PATH="$BUILD_CONTEXT/nccl_installer"
    mkdir -p "$NCCL_INSTALLER_PATH"
    cp "$NCCL_PATH" "$NCCL_INSTALLER_PATH/$NCCL_FILENAME"
    NCCL_INSTALLER_PATH_RELATIVE="nccl_installer/$NCCL_FILENAME"
    # Add build arg to indicate local NCCL file is being used
    BUILD_ARGS="$BUILD_ARGS --build-arg NCCL_LOCAL=true --build-arg NCCL_INSTALLER=/tmp/$NCCL_FILENAME"
  elif [ -n "$NCCL_PATH" ]; then
    # Remote URL for NCCL
    log_info "Using remote NCCL URL: $NCCL_PATH"
    BUILD_ARGS="$BUILD_ARGS --build-arg NCCL_LOCAL=false --build-arg NCCL_INSTALLER=$NCCL_PATH"
  fi
}

# Handle GitLab JAX repository
handle_gitlab_jax() {
  if [ "$JAX_IS_GITLAB" = true ]; then
    log_info "Handling GitLab JAX repository..."

    # Create directory for jax in context
    local JAX_DIR_PATH="$BUILD_CONTEXT/jax"

    # Clone the repository to build context
    clone_repository "$JAX_PATH" "$JAX_DIR_PATH" "$JAX_REF" "JAX" "" ""

    # Replace git-clone.sh line with COPY command for JAX from Dockerfile.jax if it exists
    if [ -f "$WORK_DIR/build/Dockerfile.jax" ]; then
      sed -i '/git-clone.sh ${URLREF_JAX} ${SRC_PATH_JAX}/d' "$WORK_DIR/build/Dockerfile.jax"
      sed -i '/ADD build-jax.sh build-te.sh local_cuda_arch \/usr\/local\/bin\//i COPY jax \${SRC_PATH_JAX}/' "$WORK_DIR/build/Dockerfile.jax"
      log_info "Replaced git-clone.sh with COPY instruction in Dockerfile.jax"
    fi
  fi
}

# Handle GitLab XLA repository
handle_gitlab_xla() {
  if [ "$XLA_IS_GITLAB" = true ]; then
    log_info "Cloning GitLab XLA repository..."

    # Create directory for xla in context
    local XLA_DIR_PATH="$BUILD_CONTEXT/xla"

    # Clone the repository to build context
    clone_repository "$XLA_PATH" "$XLA_DIR_PATH" "$XLA_REF" "XLA" "" ""

    # Replace git-clone.sh line with COPY command for XLA from Dockerfile.jax if it exists
    if [ -f "$WORK_DIR/build/Dockerfile.jax" ]; then
      sed -i '/git-clone.sh ${URLREF_XLA} ${SRC_PATH_XLA}/d' "$WORK_DIR/build/Dockerfile.jax"
      sed -i '/ADD build-jax.sh build-te.sh local_cuda_arch \/usr\/local\/bin\//i COPY xla \${SRC_PATH_XLA}/' "$WORK_DIR/build/Dockerfile.jax"
      log_info "Replaced git-clone.sh with COPY --from=builder instruction in Dockerfile.jax"
    fi
  fi
}

# Handle GitLab Transformer Engine repository
handle_gitlab_te() {
  if [ "$TE_IS_GITLAB" = true ]; then
    log_info "Handling GitLab Transformer Engine repository..."

    # Create directory for te in context
    local TE_DIR_PATH="$BUILD_CONTEXT/te"

    # Clone the repository to build context
    clone_repository "$TE_PATH" "$TE_DIR_PATH" "$TE_REF" "Transformer-engine" "" ""

    # Replace git-clone.sh line with COPY command for TE from Dockerfile.jax if it exists
    if [ -f "$WORK_DIR/build/Dockerfile.jax" ]; then
      sed -i '/git-clone.sh ${URLREF_TRANSFORMER_ENGINE} ${SRC_PATH_TRANSFORMER_ENGINE}/d' "$WORK_DIR/build/Dockerfile.jax"
      sed -i '/ADD build-jax.sh build-te.sh local_cuda_arch \/usr\/local\/bin\//i COPY te \${SRC_PATH_TRANSFORMER_ENGINE}/' "$WORK_DIR/build/Dockerfile.jax"
      log_info "Replaced git-clone.sh with COPY --from=builder instruction in Dockerfile.jax"
    fi
  fi
}

# Copy installation scripts
copy_install_scripts() {
  if [ -f "$SCRIPT_DIR/install_cuda.sh" ] && [ -f "$SCRIPT_DIR/install_cudnn.sh" ] && [ -f "$SCRIPT_DIR/install_nccl.sh" ]; then
    cp "$SCRIPT_DIR/install_cuda.sh" "$SCRIPT_DIR/install_cudnn.sh" "$SCRIPT_DIR/install_nccl.sh" "$BUILD_CONTEXT"
  else
    log_error "Unable to access install scripts."
    exit 1
  fi
}

# Enhance Dockerfile.base
enhance_base_dockerfile() {
  if [ -f "$BASE_DOCKERFILE" ]; then
    log_info "Enhancing ${BASE_DOCKERFILE}..."

    # Add CUDA installation if needed
    if [ -n $CUDA_PATH ]; then
      add_cuda_installation_to_dockerfile
    fi

    # Add cuDNN installation if needed
    if [ -n $CUDNN_PATH ]; then
      add_cudnn_installation_to_dockerfile
    fi

    # Add NCCL installation if needed
    if [ -n $NCCL_PATH ]; then
      add_nccl_installation_to_dockerfile
    fi

    # Patch pip-finalize.sh to avoid errors with double installation
    if [ -f "$WORK_DIR/build/pip-finalize.sh" ]; then
      sed -i 's/"${post_install}"/"${post_install}" || true/' "$BUILD_CONTEXT/pip-finalize.sh"
    fi

    # Add build identification variables
    BUILD_DATE=$(date +%Y-%m-%d)
    NVIDIA_BUILD_ID="CUSTOM_LOCAL_BUILD_${BUILD_ID}"

    # Add NVIDIA build identification
    sed -i '/FROM ${BASE_IMAGE}/aARG NVIDIA_BUILD_ID\nENV NVIDIA_BUILD_ID=${NVIDIA_BUILD_ID}' "$BASE_DOCKERFILE"

    # Increase git buffer for large repositories
    sed -i '/^git config --global user.email/agit config --global http.postBuffer 1048576000' "$BASE_DOCKERFILE"

    # Add create_link_farm for CUDA builds
    handle_create_link_farm_script
    echo -e "\nADD create_link_farm.sh /usr/local/bin\nRUN create_link_farm.sh\nENV BUILD_DATE=${BUILD_DATE}" >> "$BASE_DOCKERFILE"

    # Remove potentially problematic OFED installation
    sed -i "/install-ofed.sh/d" "$BASE_DOCKERFILE"

    # Increase buffer for performance testing
    echo "RUN git config --global http.postBuffer 157286400" >> "$BASE_DOCKERFILE"

    log_success "Dockerfile.base enhanced"
  fi
}

# Handle create_link_farm.sh script
handle_create_link_farm_script() {
  log_info "Preparing create_link_farm.sh script..."

  # Clone NVIDIA's internal JAX repository to get the create_link_farm.sh script
  log_info "Cloning NVIDIA internal JAX repository to get create_link_farm.sh..."
  NVIDIA_JAX_DIR="$BUILD_DIR/nvidia-jax"
  NVIDIA_JAX_REPO_URL="ssh://git@gitlab-master.nvidia.com:12051/dl/dgx/jax.git"
  NVIDIA_JAX_REV=$(clone_repository $NVIDIA_JAX_REPO_URL "nvidia-jax" "main" "NVIDIA internal JAX" "" "")

  # Find and copy the create_link_farm.sh script
  if [ -f "nvidia-jax/create_link_farm.sh" ]; then
    log_info "Found create_link_farm.sh in the repository root."
    cp "nvidia-jax/create_link_farm.sh" "$BUILD_CONTEXT"
  else
    # Search for the script in the repository
    CREATE_LINK_FARM_PATH=$(find "nvidia-jax" -name "create_link_farm.sh" | head -n 1)

    if [ -n "$CREATE_LINK_FARM_PATH" ]; then
      log_info "Found create_link_farm.sh at $CREATE_LINK_FARM_PATH"
      cp "$CREATE_LINK_FARM_PATH" "$BUILD_CONTEXT"
    else
      # If the script doesn't exist in the repo, create a basic version
      log_error "create_link_farm.sh not found in the NVIDIA repository."
      exit 1
    fi
  fi

  log_success "$BUILD_CONTEXT/create_link_farm.sh script prepared."
  return 0
}

# Add CUDA installation to Dockerfile
add_cuda_installation_to_dockerfile() {
  if [ -n "$CUDA_PATH" ]; then
    # Add CUDA installation before any CUDA-related steps
    sed -i '/FROM ${BASE_IMAGE}/a\
ADD install_cuda.sh /usr/local/bin/\
ARG CUDA_INSTALLER=""\
ARG CUDA_LOCAL=false\
RUN /usr/local/bin/install_cuda.sh "$CUDA_INSTALLER"\
ENV CUDA_VERSION=$CUDA_VERSION' "$BASE_DOCKERFILE"
    if [ "$CUDA_IS_LOCAL" = true ]; then
      sed -i '/RUN \/usr\/local\/bin\/install_cuda.sh "$CUDA_INSTALLER"/iCOPY '"$CUDA_INSTALLER_PATH_RELATIVE"' /tmp/'"$CUDA_FILENAME"'' "$BASE_DOCKERFILE"
      sed -i '/ENV CUDA_VERSION=$CUDA_VERSION/iRUN rm -rf /tmp/'"$CUDA_FILENAME"'' "$BASE_DOCKERFILE"
    fi
  fi
}

# Add cuDNN installation to Dockerfile
add_cudnn_installation_to_dockerfile() {
  if [ -n "$CUDNN_PATH" ]; then
    # If local path of cudnn is provided copy it to image
    if [ "$CUDNN_IS_LOCAL" = true ]; then
      sed -i '/ADD symlnk-cudnn.sh \/usr\/local\/bin/iCOPY '"$CUDNN_INSTALLER_PATH_RELATIVE"' /tmp/'"$CUDNN_FILENAME"'' "$BASE_DOCKERFILE"
    fi
    # Add cuDNN installation after CUDA setup but before any cuDNN usage
    sed -i '/ADD symlnk-cudnn.sh \/usr\/local\/bin/i\
ADD install_cudnn.sh /usr/local/bin/\
ARG CUDNN_INSTALLER=""\
ARG CUDNN_LOCAL=false\
RUN /usr/local/bin/install_cudnn.sh "$CUDNN_INSTALLER"\
ENV CUDNN_VERSION=$CUDNN_VERSION' "$BASE_DOCKERFILE"
    if [ "$CUDNN_IS_LOCAL" = true ]; then
      sed -i '/ADD symlnk-cudnn.sh \/usr\/local\/bin/iRUN rm -rf /tmp/'"$CUDNN_FILENAME"'' "$BASE_DOCKERFILE"
    fi
    # Make symlnk-cudnn.sh optional since we might have installed cuDNN ourselves
    sed -i 's/RUN symlnk-cudnn.sh/RUN symlnk-cudnn.sh || true/' "$BASE_DOCKERFILE"
  fi
}

# Add NCCL installation to Dockerfile
add_nccl_installation_to_dockerfile() {
  if [ -n "$NCCL_PATH" ]; then
    # If local path of cudnn is provided copy it to image
    if [ "$NCCL_IS_LOCAL" = true ]; then
      sed -i '/ADD symlnk-nccl.sh \/usr\/local\/bin/iCOPY '"$NCCL_INSTALLER_PATH_RELATIVE"' /tmp/'"$NCCL_FILENAME"'' "$BASE_DOCKERFILE"
    fi
    # Add NCCL installation after CUDA setup but before any NCCL usage
    sed -i '/ADD symlnk-nccl.sh \/usr\/local\/bin/i\
ADD install_nccl.sh /usr/local/bin/\
ARG NCCL_INSTALLER=""\
ARG NCCL_LOCAL=false\
RUN /usr/local/bin/install_nccl.sh "$NCCL_INSTALLER"\
RUN export NCCL_VERSION=$NCCL_VERSION' "$BASE_DOCKERFILE"
    if [ "$NCCL_IS_LOCAL" = true ]; then
      sed -i '/ADD symlnk-nccl.sh \/usr\/local\/bin/iRUN rm -rf /tmp/'"$NCCL_FILENAME"'' "$BASE_DOCKERFILE"
    fi
    # Make symlnk-nccl.sh optional since we might have installed NCCL ourselves
    sed -i 's/RUN symlnk-nccl.sh/RUN symlnk-nccl.sh || true/' "$BASE_DOCKERFILE"
  fi
}

# Enhance Dockerfile.jax
enhance_jax_dockerfile() {
  if [ -f "$JAX_DOCKERFILE" ]; then
    log_info "Enhancing ${JAX_DOCKERFILE}..."

    # Add shallow submodule update to git-clone.sh
    if [ -f "$WORK_DIR/build/git-clone.sh" ]; then
      sed -i 's/git submodule update/git submodule update --depth 1 /' "$BUILD_CONTEXT/git-clone.sh"
    fi

    # mount the /tmp dir in build context for jax build 
    # add WAR for local cuda config install https://nvbugspro.nvidia.com/bug/5293372.
    sed -i 's/RUN build-jax.sh/RUN --mount=type=cache,target=\/tmp build-jax.sh  --build-param=--bazel_options=--@local_config_cuda\/\/cuda:override_include_cuda_libs=true/' $JAX_DOCKERFILE

    # Add JAX version information
    JAX_VERSION_ENV=$(date '+%y.%m')
    echo 'ENV NVIDIA_PRODUCT_NAME=JAX' >> "$JAX_DOCKERFILE"
    echo 'ENV NVIDIA_JAX_VERSION='"${JAX_VERSION_ENV}"'' >> "$JAX_DOCKERFILE"

    # Add HLO runner build sections if directories exist
    add_hlo_tools_and_files_to_dockerfile

    log_success "Dockerfile.jax enhanced"
  fi
}

# Add HLO runner to Dockerfile.jax
add_hlo_tools_and_files_to_dockerfile() {
  # CLone xla-hlo repo
  sed -i '/## Transformer engine: check out source and build wheel/i RUN --mount=type=cache,target=\/tmp <<"EOF" bash -ex \
  cd /opt/xla \
  mkdir -p /opt/hlo_runner \
  ./configure.py --backend CUDA --cuda_compute_capabilities 8.0,9.0,10.0 --local_cuda_path=/usr/local/cuda --local_cudnn_path=/opt/nvidia/cudnn --local_nccl_path=/opt/nvidia/nccl --nccl \
  bazel --output_user_root=\${BAZEL_CACHE} build -- //xla/tools/multihost_hlo_runner:hlo_runner_main //xla/hlo/tools:hlo-opt //xla/tools:compute_cost \
  if [ -f bazel-bin/xla/tools/multihost_hlo_runner/hlo_runner_main ] && [ -f bazel-bin/xla/hlo/tools/hlo-opt ] && [ -f bazel-bin/xla/tools/compute_cost ]; then \
    cp -f /opt/xla/bazel-bin/xla/tools/multihost_hlo_runner/hlo_runner_main /opt/hlo_runner \
    cp -f /opt/xla/bazel-bin/xla/hlo/tools/hlo-opt /opt/hlo_runner \
    cp -f /opt/xla/bazel-bin/xla/tools/compute_cost /opt/hlo_runner \
  fi \
  bazel clean \nEOF' "$JAX_DOCKERFILE"

  # Add copy commands to bring HLO tools to the final image
  sed -i '/# Preserve the versions of jax and xla/i COPY --from=builder /opt/hlo_runner/hlo_runner_main /usr/local/bin/hlo_runner_main' "$JAX_DOCKERFILE"
  sed -i '/# Preserve the versions of jax and xla/i COPY --from=builder /opt/hlo_runner/hlo-opt /usr/local/bin/hlo-opt' "$JAX_DOCKERFILE"
  sed -i '/# Preserve the versions of jax and xla/i COPY --from=builder /opt/hlo_runner/compute_cost /usr/local/bin/compute_cost' "$JAX_DOCKERFILE"
}

# Configure build arguments
configure_build_args() {
  # JAX override (if not using local JAX)
  if [ -n "$JAX_PATH" ] && [ "$JAX_IS_LOCAL" = false ]; then
    BUILD_ARGS="$BUILD_ARGS --build-arg URLREF_JAX=${JAX_PATH}#${JAX_REF}"
  fi

  # XLA override (if not using local XLA)
  if [ -n "$XLA_PATH" ] && [ "$XLA_IS_LOCAL" = false ]; then
    BUILD_ARGS="$BUILD_ARGS --build-arg URLREF_XLA=${XLA_PATH}#${XLA_REF}"
  fi

  # Transformer Engine override (if not using local TE)
  if [ -n "$TE_PATH" ] && [ "$TE_IS_LOCAL" = false ]; then
      BUILD_ARGS="$BUILD_ARGS --build-arg URLREF_TRANSFORMER_ENGINE=${TE_PATH}#${TE_REF}"
  fi

  log_info "Build arguments configured"
}

# Build base image
build_base_image() {
  log_info "Building base image..."
  log_info "BUILD ARGS: $BUILD_ARGS"
  log_info "CUDNN_INSTALLER: $CUDNN_INSTALLER"
  cd "$WORK_DIR/build"
  set +e  # Don't exit on error, handle it manually
  docker build \
    $([ -n "$CUDA_BASE_IMAGE" ] && echo "--build-arg BASE_IMAGE=${CUDA_BASE_IMAGE}") \
    --build-arg GIT_USER_NAME="JAX Custom Build" \
    --build-arg GIT_USER_EMAIL="jax@custom.build" \
    $BUILD_ARGS \
    -t jax-base:${BUILD_ID} \
    --progress=plain \
    -f "${BASE_DOCKERFILE}" \
    .
  BASE_BUILD_STATUS=$?
  set -e  # Restore exit on error

  if [ $BASE_BUILD_STATUS -ne 0 ]; then
    handle_build_error "Base image" $BASE_BUILD_STATUS
  fi
  log_success "Base image built successfully"
}

# Build JAX image
build_jax_image() {
  log_info "Building JAX image..."
  set +e  # Don't exit on error, handle it manually
  docker build \
    --build-arg BASE_IMAGE="jax-base:${BUILD_ID}" \
    --build-arg BUILD_DATE="$(date +%Y-%m-%d)" \
    ${BUILD_ARGS} \
    -t ${LOCAL_TAG} \
    --progress=plain \
    -f "${JAX_DOCKERFILE}" \
    "$BUILD_CONTEXT"
  JAX_BUILD_STATUS=$?
  set -e  # Restore exit on error

  if [ $JAX_BUILD_STATUS -ne 0 ]; then
    log_warning "JAX build failed. This may be due to SOURCE_OVERRIDES configuration or incompatible versions."
    log_warning "Check that your JAX, XLA, and Transformer Engine versions are compatible."
    handle_build_error "JAX image" $JAX_BUILD_STATUS
  fi
  log_success "JAX image built successfully"
}

# Tag and push image
tag_and_push_image() {
  log_info "Tagging and pushing image to GitLab registry: ${GITLAB_REGISTRY}/${PROJECT_DOMAIN}"

  # Tag the image
  tag_image

  # Push the image
  push_image

  log_success "Image tagged and pushed successfully"
}

# Tag the image
tag_image() {
  set +e  # Don't exit on error, handle it manually
  docker tag ${LOCAL_TAG} "${GITLAB_REGISTRY}/${PROJECT_DOMAIN}:${IMAGE_TAG}"
  TAG_STATUS=$?
  set -e  # Restore exit on error

  if [ $TAG_STATUS -ne 0 ]; then
    handle_build_error "Image tagging" $TAG_STATUS
  fi
}

# Push the image
push_image() {
  set +e  # Don't exit on error, handle it manually
  docker push "${GITLAB_REGISTRY}/${PROJECT_DOMAIN}:${IMAGE_TAG}"
  PUSH_STATUS=$?
  set -e  # Restore exit on error

  if [ $PUSH_STATUS -ne 0 ]; then
    log_warning "Failed to push to GitLab registry."
    log_warning "You may need to login to the registry first."
    log_warning "Since 2FA is enabled in your organization, use a Personal Access Token (PAT)"
    log_warning "--------------------------------------------------"
    log_warning "To login manually, run:"
    log_warning "docker login ${GITLAB_REGISTRY} -u <your-username>"
    log_warning "When prompted for password, enter your Personal Access Token"
    log_warning "You can create a token at: GitLab > Settings > Access Tokens"
    log_warning "Make sure to enable the 'write_registry' and 'read_registry' scopes."
    log_warning "--------------------------------------------------"
    log_warning "After logging in, you can push the image manually with:"
    log_warning "docker push ${GITLAB_REGISTRY}/${PROJECT_DOMAIN}:${IMAGE_TAG}"
    handle_build_error "Image push" $PUSH_STATUS
  fi
}

# Cleanup
perform_cleanup() {
  local exit_code=$?
  log_info "Cleaning up..."
  # Remove the temporary directory
  if [ -n "$WORK_DIR" ] && [ -d "$WORK_DIR" ]; then
    rm -rf "$WORK_DIR"
  fi

  # Find and remove dangling images related to our build
  for img in "jax-base:${BUILD_ID}" "jax-mealkit:${BUILD_ID}"; do
    if docker images --format "{{.Repository}}:{{.Tag}}" | grep -q "^${img}$"; then
      log_info "Removing intermediate image: ${img}"
      docker rmi "${img}" >/dev/null 2>&1 || true
    fi
  done

  if [ $exit_code -eq 0 ]; then
    log_success "Build completed successfully!"
    if [ "$PUSH_IMAGE" = true ]; then
      log_success "Image pushed to: ${GITLAB_REGISTRY}/${PROJECT_DOMAIN}:${IMAGE_TAG}"
    else
      log_success "Image built as: ${LOCAL_TAG}"
      log_warning "To push the image, run:"
      echo -e "docker tag ${LOCAL_TAG} ${GITLAB_REGISTRY}/${PROJECT_DOMAIN}:${IMAGE_TAG}"
      echo -e "docker push ${GITLAB_REGISTRY}/${PROJECT_DOMAIN}:${IMAGE_TAG}"
    fi
  else
    log_error "Build failed with exit code $exit_code"
    exit $exit_code
  fi
}

# Main function
main() {
  # Parse command line arguments
  parse_arguments "$@"

  # Check if all the required tools are installed.
  check_required_tools

  # Create image tag
  create_image_tag

  # Detect local vs remote paths
  detect_path_types

  # Print the configuration
  print_configuration

  # Set up the workspace
  setup_workspace

  # Clone JAX Toolbox
  clone_repository "$JAX_TOOLBOX_REPO" "jax-toolbox" "$JAX_TOOLBOX_REF" "JAX Toolbox" ".github/container" "$BUILD_CONTEXT"

  # Setup build context
  setup_build_context

  # Create installation scripts
  copy_install_scripts

  # Enhance Dockerfiles
  enhance_base_dockerfile
  enhance_jax_dockerfile

  # Configure build arguments
  configure_build_args

  # Build the images
  build_base_image
  build_jax_image

  # Tag and push if requested
  if [ "$PUSH_IMAGE" = true ]; then
    tag_and_push_image
  fi

  log_success "Image build completed!"
}

# Register cleanup handler
trap perform_cleanup EXIT

# Run main function with all arguments
main "$@"  
