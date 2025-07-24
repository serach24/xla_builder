#!/bin/bash
set -e

# Install NCCL from local file or URL
NCCL_INSTALLER=${1:-""}

if [ -z "$NCCL_INSTALLER" ]; then
  echo "Error: NCCL_INSTALLER must be provided"
  exit 1
fi

# Create temp directory
TEMP_DIR=$(mktemp -d)
cd $TEMP_DIR
NCCL_EXTRACT_DIR=nccl_extracted
mkdir -p $NCCL_EXTRACT_DIR
NCCL_VERSION_LOCAL=""

# Install required dependencies
echo "Installing required dependencies for NCCL extraction..."
apt-get update && apt-get install -y --no-install-recommends \
  ca-certificates \
  xz-utils \
  build-essential \
  gnupg \
  pkg-config

# download the file if url link is provided
if [ ! -f "$NCCL_INSTALLER" ]; then
   curl -fsSL -O "$NCCL_INSTALLER"
   NCCL_INSTALLER=$(basename "$NCCL_INSTALLER")
fi

FILE_TYPE=$(file -b --mime-type "$NCCL_INSTALLER")

case "$FILE_TYPE" in
  application/x-tar | application/gzip | application/x-xz | application/x-bzip2)
    EXTRACT_CMD="tar -xf $NCCL_INSTALLER -C $NCCL_EXTRACT_DIR" ;;
  application/x-debian-package | application/vnd.debian.binary-package)
    EXTRACT_CMD="dpkg -i $NCCL_INSTALLER" ;;
  *)
    echo "Unsupported or invalid archive format (File type: $FILE_TYPE)"
    echo "Check if the URL is correct and points to a valid tar archive."
    exit 1
    ;;
esac

echo "Installing NCCL from local file: $NCCL_INSTALLER"
dpkg --remove --force-depends libnccl2 libnccl-dev || true

if [ $? -ne 0 ]; then
  # Try to fix any dependency issues
  apt-get update && apt-get install -f -y
fi

echo "Extraction command: $EXTRACT_CMD"

if [[ "$NCCL_INSTALLER" == *.deb ]]; then
  # Install the .deb package
  echo "Installing NCCL from downloaded .deb package"
  $EXTRACT_CMD
  if [ $? -ne 0 ]; then
    echo "Failed to install NCCL from .deb package"
    exit 1
  fi

  apt-get update
  apt-get install -y libnccl2 libnccl-dev

  # Try to extract version from nccl.h if not already available
  if [ -z "$NCCL_VERSION_LOCAL" ] && [ -f "/usr/include/nccl.h" ]; then
    NCCL_H_MAJOR=$(grep "#define NCCL_MAJOR" "/usr/include/nccl.h" | awk '{print $3}')
    NCCL_H_MINOR=$(grep "#define NCCL_MINOR" "/usr/include/nccl.h" | awk '{print $3}')
    NCCL_H_PATCH=$(grep "#define NCCL_PATCH" "/usr/include/nccl.h" | awk '{print $3}')

    if [ -n "$NCCL_H_MAJOR" ] && [ -n "$NCCL_H_MINOR" ]; then
      NCCL_VERSION_LOCAL="$NCCL_H_MAJOR.$NCCL_H_MINOR.$NCCL_H_PATCH"
      export NCCL_VERSION=$NCCL_VERSION_LOCAL
      echo "Extracted NCCL version from header: $NCCL_VERSION_LOCAL"
    fi
  fi
else
  # Install tarfile, find NCCL files
  $EXTRACT_CMD
  NCCL_DIR=$(find $NCCL_EXTRACT_DIR -name "nccl.h" -o -name "libnccl.so*" | head -n 1 | xargs dirname)
  NCCL_ROOT=$(dirname "$NCCL_DIR")
  NCCL_HERMETIC_DIR="/opt/nvidia/nccl"
  echo "NCCL_DIR = $NCCL_DIR"
  mkdir -p $NCCL_HERMETIC_DIR
  cp -rf $NCCL_ROOT/* $NCCL_HERMETIC_DIR/

  # Clean broken symlinks
  find /usr/include -maxdepth 1 -type l -name 'nccl*.h' -exec rm -f {} +

  MACHINE="$(uname -m)"
  
  # Determine which library directory exists (lib or lib64)
  if [ -d "$NCCL_ROOT/lib" ]; then
    LIB_DIR="$NCCL_ROOT/lib"
    echo "Using lib directory: $LIB_DIR"
  elif [ -d "$NCCL_ROOT/lib64" ]; then
    LIB_DIR="$NCCL_ROOT/lib64"
    echo "Using lib64 directory: $LIB_DIR"
  else
    echo "Error: Neither lib nor lib64 directory found in $NCCL_ROOT"
    exit 1
  fi
  
  # NCCL distribution format
  cp -a $NCCL_ROOT/include/nccl*.h /usr/include/${MACHINE}-linux-gnu/
  cp -a $NCCL_ROOT/include/nccl*.h /usr/include/
  if [ -d "$NCCL_ROOT/bin" ]; then
    cp -a $NCCL_ROOT/bin/* /usr/bin/
  fi
  cp -a $LIB_DIR/libnccl*so* /usr/lib/
  cp -a $LIB_DIR/libnccl*so* /usr/lib/${MACHINE}-linux-gnu/
  chmod a+r /usr/include/nccl*.h /usr/lib/libnccl*

  # Try to extract version from nccl.h if not already available
  if [ -z "$NCCL_VERSION_LOCAL" ]; then
    NCCL_INC_FILE="$NCCL_ROOT/include/nccl.h"
    if [ -f "$NCCL_INC_FILE" ]; then
      NCCL_H_MAJOR=$(grep "#define NCCL_MAJOR" "$NCCL_INC_FILE" | awk '{print $3}')
      NCCL_H_MINOR=$(grep "#define NCCL_MINOR" "$NCCL_INC_FILE" | awk '{print $3}')
      NCCL_H_PATCH=$(grep "#define NCCL_PATCH" "$NCCL_INC_FILE" | awk '{print $3}')
      if [ -n "$NCCL_H_MAJOR" ] && [ -n "$NCCL_H_MINOR" ] && [ -n "$NCCL_H_PATCH" ]; then
        NCCL_VERSION_LOCAL="$NCCL_H_MAJOR.$NCCL_H_MINOR.$NCCL_H_PATCH"
        export NCCL_VERSION=$NCCL_VERSION_LOCAL
        echo "Extracted NCCL version from header: $NCCL_VERSION_LOCAL"
      fi
    fi
  fi
fi

ldconfig
# Cleanup
rm -rf $TEMP_DIR

echo "NCCL installation completed"