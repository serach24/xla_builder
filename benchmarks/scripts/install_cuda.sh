#!/bin/bash
set -e

# Install CUDA from local file or URL
CUDA_INSTALLER=${1:-""}

if [ -z "$CUDA_INSTALLER" ]; then
  echo "Error: CUDA_INSTALLER must be provided"
  exit 1
fi

# Install required dependencies for NVIDIA installers
echo "Installing required dependencies for CUDA installer..."
apt-get update && apt-get install -y --no-install-recommends \
  libxml2 \
  libxml2-dev \
  libxml-commons-external-java \
  perl \
  libxnvctrl0 \
  ca-certificates \
  build-essential \
  gnupg \
  pkg-config

# Create temp directory
TEMP_DIR=$(mktemp -d)
cd $TEMP_DIR
CUDA_VERSION_LOCAL=""

if [ -n "$CUDA_INSTALLER" ] && [ -f "$CUDA_INSTALLER" ]; then
  echo "Installing CUDA from local file: $CUDA_INSTALLER"

  # Determine file type and handle accordingly
  if [[ "$CUDA_INSTALLER" == *.run ]]; then
    # CUDA runfile installer
    chmod +x "$CUDA_INSTALLER"
    "$CUDA_INSTALLER" --silent --toolkit --samples --override
  elif [[ "$CUDA_INSTALLER" == *.tar.gz || "$CUDA_INSTALLER" == *.tgz ]]; then
    # CUDA tarball
    mkdir -p /usr/local/cuda-extracted
    tar -xf "$CUDA_INSTALLER" -C /usr/local/cuda-extracted --strip-components=1
    rm -rf /usr/local/cuda
    mv /usr/local/cuda-extracted /usr/local/cuda
  else
    echo "Unsupported CUDA installer format: $CUDA_INSTALLER"
    exit 1
  fi
elif [ -n "$CUDA_INSTALLER" ]; then
  # Download CUDA installer from URL
  echo "Downloading CUDA from URL: $CUDA_INSTALLER"
  curl -fsSL -O "$CUDA_INSTALLER"
  if [ $? -ne 0 ]; then
    echo "Failed to download CUDA installer from URL: $CUDA_INSTALLER"
    exit 1
  fi
  INSTALLER_FILE=$(basename "$CUDA_INSTALLER")

  # Handle downloaded file
  if [[ "$INSTALLER_FILE" == *.run ]]; then
    chmod +x "$INSTALLER_FILE"
    ./"$INSTALLER_FILE" --silent --toolkit --samples --override
  elif [[ "$INSTALLER_FILE" == *.tar.gz || "$INSTALLER_FILE" == *.tgz ]]; then
    mkdir -p /usr/local/cuda-extracted
    tar -xf "$INSTALLER_FILE" -C /usr/local/cuda-extracted --strip-components=1
    rm -rf /usr/local/cuda
    mv /usr/local/cuda-extracted /usr/local/cuda
  else
    echo "Unsupported CUDA installer format: $INSTALLER_FILE"
    exit 1
  fi
fi

if [[ ! -e "/usr/local/cuda/lib" ]]; then
  ln -s /usr/local/cuda/lib64 /usr/local/cuda/lib
fi

if command -v nvcc &> /dev/null; then
  CUDA_VERSION_LOCAL=$(nvcc --version | grep "release" | awk '{print $6}' | cut -c2-)
  export CUDA_VERSION=$CUDA_VERSION_LOCAL
  echo "Cuda Version set to: $CUDA_VERSION_LOCAL"
fi

echo "CUDA installation completed"
