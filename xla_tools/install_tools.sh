#!/bin/bash
set -e

echo "Installing custom DKG tools to XLA..."

XLA_DKG_DIR="/opt/xla/xla/tools/dkg"
SOURCE_DIR="/workspace/xla_tools"

# Ensure target directory exists
mkdir -p "$XLA_DKG_DIR"

# Copy/replace modified files
echo "Copying modified files..."
cp "$SOURCE_DIR/generate_inputs.cc" "$XLA_DKG_DIR/"
cp "$SOURCE_DIR/run_kernel.cc" "$XLA_DKG_DIR/"

# Copy new files
echo "Adding new files..."
cp "$SOURCE_DIR/extract_fusions.cc" "$XLA_DKG_DIR/"
cp "$SOURCE_DIR/output_diff.cc" "$XLA_DKG_DIR/"

# Update BUILD file
echo "Updating BUILD file..."
cp "$SOURCE_DIR/BUILD" "$XLA_DKG_DIR/"

echo "Files installed successfully!"
echo ""
echo "To build the tools, run:"
echo "  cd /opt/xla"
echo "  bazel build //xla/tools/dkg:all"
echo ""
echo "Tools will be available at:"
echo "  /opt/xla/bazel-bin/xla/tools/dkg/generate_inputs"
echo "  /opt/xla/bazel-bin/xla/tools/dkg/extract_fusions"
echo "  /opt/xla/bazel-bin/xla/tools/dkg/output_diff"
echo "  /opt/xla/bazel-bin/xla/tools/dkg/run_kernel"

