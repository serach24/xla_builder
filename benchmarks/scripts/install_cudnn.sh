#!/bin/bash
set -e

# Install cuDNN from local file or URL
CUDNN_INSTALLER=${1:-""}

if [ -z "$CUDNN_INSTALLER" ]; then
  echo "Error: CUDNN_INSTALLER must be provided"
  exit 1
fi

# Create temp directory
TEMP_DIR=$(mktemp -d)
cd $TEMP_DIR
CUDNN_EXTRACT_DIR=cudnn_extracted
mkdir -p $CUDNN_EXTRACT_DIR
CUDNN_VERSION_LOCAL=""

# Install required dependencies
echo "Installing required dependencies for cuDNN extraction..."
apt-get update && apt-get install -y --no-install-recommends \
  ca-certificates \
  xz-utils \
  build-essential \
  gnupg \
  pkg-config

# download the file if url link is provided
if [ ! -f "$CUDNN_INSTALLER" ]; then
   curl -fsSL -O "$CUDNN_INSTALLER"
   CUDNN_INSTALLER=$(basename "$CUDNN_INSTALLER")
fi

FILE_TYPE=$(file -b --mime-type "$CUDNN_INSTALLER")

case "$FILE_TYPE" in
  application/x-tar | application/gzip | application/x-xz | application/x-bzip2)
    EXTRACT_CMD="tar -xf $CUDNN_INSTALLER -C $CUDNN_EXTRACT_DIR" ;;
  application/x-debian-package | application/vnd.debian.binary-package)
    EXTRACT_CMD="dpkg -i $CUDNN_INSTALLER" ;;
  *)
    echo "Unsupported or invalid archive format (File type: $FILE_TYPE)"
    echo "Check if the URL is correct and points to a valid tar archive."
    exit 1
    ;;
esac

echo "Installing cuDNN from local file: $CUDNN_INSTALLER"
dpkg --remove --force-depends libcudnn8 libcudnn8-dev libcudnn9-cuda-12 libcudnn9-dev-cuda-12 || true

if [ $? -ne 0 ]; then
  # Try to fix any dependency issues
  apt-get update && apt-get install -f -y
fi

echo "Extraction command: $EXTRACT_CMD"

if [[ "$CUDNN_INSTALLER" == *.deb ]]; then
  # Install the .deb package
  echo "Installing cuDNN from downloaded .deb package"
  $EXTRACT_CMD
  if [ $? -ne 0 ]; then
    echo "Failed to install cuDNN from .deb package"
    exit 1
  fi
  
  CUDNN_REPO_DIR=$(find /var -name "cudnn-local-repo-*" -type d 2>/dev/null | head -n 1)
  if [ -n "$CUDNN_REPO_DIR" ]; then
    cp $CUDNN_REPO_DIR/cudnn-*-keyring.gpg /usr/share/keyrings/
  fi

  apt-get update
  apt-get install -y cudnn

  # Try to extract version from cudnn_version.h if not already available
  if [ -z "$CUDNN_VERSION_LOCAL" ] && [ -f "/usr/include/cudnn_version.h" ]; then
    CUDNN_H_VERSION=$(grep "#define CUDNN_MAJOR" "/usr/include/cudnn_version.h" | awk '{print $3}')
    CUDNN_H_MINOR=$(grep "#define CUDNN_MINOR" "/usr/include/cudnn_version.h" | awk '{print $3}')
    CUDNN_H_PATCHLEVEL=$(grep "#define CUDNN_PATCHLEVEL" "/usr/include/cudnn_version.h" | awk '{print $3}')

    if [ -n "$CUDNN_H_VERSION" ] && [ -n "$CUDNN_H_MINOR" ]; then
      CUDNN_VERSION_LOCAL="$CUDNN_H_VERSION.$CUDNN_H_MINOR.$CUDNN_H_PATCHLEVEL"
      export CUDNN_VERSION=$CUDNN_VERSION_LOCAL
      echo "Extracted cuDNN version from header: $CUDNN_VERSION_LOCAL"
    fi
  fi
else
  # Install tarfile, find cuDNN files
  $EXTRACT_CMD
  CUDNN_DIR=$(find . -name "cudnn.h" -o -name "libcudnn.so*" | head -n 1 | xargs dirname)
  CUDNN_ROOT=$(dirname "$CUDNN_DIR")
  CUDNN_HERMETIC_DIR="/opt/nvidia/cudnn"
  echo "CUDNN_DIR = $CUDNN_DIR"
  mkdir -p $CUDNN_HERMETIC_DIR
  cp -rf $CUDNN_ROOT/* $CUDNN_HERMETIC_DIR/

  # Clean broken symlinks
  find /usr/include -maxdepth 1 -type l -name 'cudnn*.h' -exec rm -f {} +

  MACHINE="$(uname -m)"
  
  # Determine which library directory exists (lib or lib64)
  if [ -d "$CUDNN_ROOT/lib" ]; then
    LIB_DIR="$CUDNN_ROOT/lib"
    echo "Using lib directory: $LIB_DIR"
  elif [ -d "$CUDNN_ROOT/lib64" ]; then
    LIB_DIR="$CUDNN_ROOT/lib64"
    echo "Using lib64 directory: $LIB_DIR"
    ln -sf  $CUDNN_HERMETIC_DIR/lib64 $CUDNN_HERMETIC_DIR/lib
  else
    echo "Error: Neither lib nor lib64 directory found in $CUDNN_ROOT"
    exit 1
  fi
  
  # Older cuDNN distribution format
  cp -a $CUDNN_ROOT/include/cudnn*.h /usr/include/${MACHINE}-linux-gnu/
  cp -a $CUDNN_ROOT/include/cudnn*.h /usr/include/
  cp -a $LIB_DIR/libcudnn*so* /usr/lib/
  cp -a $LIB_DIR/libcudnn*so* /usr/lib/${MACHINE}-linux-gnu/
  chmod a+r /usr/include/cudnn*.h /usr/lib/libcudnn*

  # Try to extract version from cudnn_version.h if not already available
  if [ -z "$CUDNN_VERSION_LOCAL" ]; then
    CUDNN_INC_FILE="$CUDNN_ROOT/include/cudnn_version.h"
    if [ -f "$CUDNN_INC_FILE" ]; then
      CUDNN_H_VERSION=$(grep "#define CUDNN_MAJOR" "$CUDNN_INC_FILE" | awk '{print $3}')
      CUDNN_H_MINOR=$(grep "#define CUDNN_MINOR" "$CUDNN_INC_FILE" | awk '{print $3}')
      CUDNN_H_PATCHLEVEL=$(grep "#define CUDNN_PATCHLEVEL" "$CUDNN_INC_FILE" | awk '{print $3}')
      if [ -n "$CUDNN_H_VERSION" ] && [ -n "$CUDNN_H_MINOR" ] && [ -n "$CUDNN_H_PATCHLEVEL" ]; then
        CUDNN_VERSION_LOCAL="$CUDNN_H_VERSION.$CUDNN_H_MINOR.$CUDNN_H_PATCHLEVEL"
        export CUDNN_VERSION=$CUDNN_VERSION_LOCAL
        echo "Extracted cuDNN version from header: $CUDNN_VERSION_LOCAL"
      fi
    fi
  fi
fi

ldconfig
# Cleanup
rm -rf $TEMP_DIR

echo "cuDNN installation completed"