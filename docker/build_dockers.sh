#!/bin/bash

# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

set -exo pipefail

REPO_ROOT=$(git -C "$(dirname "$(readlink -f "$0")")" rev-parse --show-toplevel)
# shellcheck source=versions.env
source "$REPO_ROOT/versions.env"

# Main script used to build the Docker images for the CV-CUDA project
# Usage: ./build_dockers.sh [REGISTRY_PREFIX] [MODE]
# REGISTRY_PREFIX: Optional registry prefix for Docker images (e.g., "myregistry.com/")
#                  If empty or not provided, images will be built locally for native architecture
# MODE: Optional build mode - "multiarch" or "local" (default: "multiarch" if REGISTRY_PREFIX set, "local" otherwise)
#       - "multiarch": Build multi-architecture images (x86_64 + aarch64) and push to registry (requires REGISTRY_PREFIX)
#       - "local": Build for native architecture only and load into local Docker
# PUBLISH_UNVERSIONED: Optional env (default 0). By default a publication (multiarch) run
#                     pushes ONLY the explicit versioned tag (:v${VERSION}) so existing
#                     rolling unversioned tags are never overwritten; set PUBLISH_UNVERSIONED=1
#                     to also push the unversioned (":latest"-equivalent) tag. Local builds
#                     always apply both tags (nothing is published).

export VERSION=${VERSION:-19}  # Update version when changing anything in the Dockerfiles
# Reserved: the separately managed Jetson L4T image is not built by this
# script; the on-device Jetson (edge) build runs natively on the board,
# not from a docker/ recipe.
export TEGRA_VERSION=${TEGRA_VERSION:-1}

export REGISTRY_PREFIX=${1:-${REGISTRY_PREFIX:-}}
export PYVER=${PYVER:-"py310"}
export MANYLINUX_IMAGE_TAG="2026.09.14-1"
readonly MODE_MULTIARCH="multiarch"
readonly MODE_LOCAL="local"

# Python versions for the multi-Python devel image
export PYTHON_VERSIONS_310_TO_314="3.10 3.11 3.12 3.13 3.14 3.14t"

# Parse MODE from command line argument, or auto-detect based on REGISTRY_PREFIX
MODE="${2:-}"
if [[ -z "$MODE" ]]; then
    if [[ -n "$REGISTRY_PREFIX" ]]; then
        MODE="$MODE_MULTIARCH"
    else
        MODE="$MODE_LOCAL"
    fi
fi

# Validate MODE
if [[ "$MODE" != "$MODE_MULTIARCH" && "$MODE" != "$MODE_LOCAL" ]]; then
    echo "Error: Unsupported mode '$MODE'. Supported values are: $MODE_MULTIARCH, $MODE_LOCAL" >&2
    exit 1
fi

# Multiarch mode requires a registry
if [[ "$MODE" == "$MODE_MULTIARCH" && -z "$REGISTRY_PREFIX" ]]; then
    echo "Error: $MODE_MULTIARCH mode requires REGISTRY_PREFIX to be set" >&2
    echo "Usage: $0 <REGISTRY_PREFIX> $MODE_MULTIARCH" >&2
    exit 1
fi

CACHE_MAX_USED_SPACE=${CACHE_MAX_USED_SPACE:-20GB}
CACHE_MIN_FREE_SPACE=${CACHE_MIN_FREE_SPACE:-40GB}
BUILD_MAX_PARALLELISM=${BUILD_MAX_PARALLELISM:-2}
if [[ ! "$CACHE_MAX_USED_SPACE" =~ ^[1-9][0-9]*(MB|GB|TB)$ ]]; then
    echo "Error: CACHE_MAX_USED_SPACE must be positive, with MB, GB, or TB units" >&2
    exit 1
fi
if [[ ! "$CACHE_MIN_FREE_SPACE" =~ ^[0-9]+(MB|GB|TB)$ ]]; then
    echo "Error: CACHE_MIN_FREE_SPACE must be nonnegative, with MB, GB, or TB units" >&2
    exit 1
fi
if [[ ! "$BUILD_MAX_PARALLELISM" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: BUILD_MAX_PARALLELISM must be a positive integer" >&2
    exit 1
fi
for tool in docker python3 flock; do
    command -v "$tool" >/dev/null || { echo "Error: $tool is required" >&2; exit 1; }
done
PRUNE_HELP=$(docker buildx prune --help)
for option in --max-used-space --min-free-space --reserved-space; do
    if [[ "$PRUNE_HELP" != *"$option"* ]]; then
        echo "Error: update Docker Buildx to a version supporting prune $option" >&2
        exit 1
    fi
done
if ! docker buildx history rm --help >/dev/null; then
    echo "Error: update Docker Buildx to a version supporting history rm" >&2
    exit 1
fi

CACHE_FLAGS=()
CACHE_REGISTRY_PREFIX="$REGISTRY_PREFIX"
if [[ "${NO_CACHE:-0}" == "1" ]]; then
    CACHE_FLAGS=(--no-cache --pull)
    CACHE_REGISTRY_PREFIX=""
    echo "Rebuilding without layer-cache reuse or registry-cache imports"
fi

echo "Build mode: $MODE"

# Publication tagging policy: publish ONLY the explicit versioned tag (:v${VERSION})
# by default so existing/rolling unversioned tags are never overwritten by a publication
# run. Set PUBLISH_UNVERSIONED=1 to also push the unversioned tag. Local (non-publishing)
# builds always apply both tags for convenience — nothing leaves the host.
export PUBLISH_UNVERSIONED=${PUBLISH_UNVERSIONED:-0}

# Keep tag arguments as an array so registry/image names remain single arguments.
tag_args() {
    local img="$1"
    IMAGE_TAG_ARGS=(-t "${img}:v${VERSION}")
    if [[ "$MODE" == "$MODE_LOCAL" || "$PUBLISH_UNVERSIONED" == "1" ]]; then
        IMAGE_TAG_ARGS+=(-t "$img")
    fi
}
# Regenerate requirements files from versions.env before building images
echo "Regenerating requirements files from versions.env..."
bash "$REPO_ROOT/generate_requirements.sh"

# Detect native architecture (used for local builds and context directory naming)
DETECTED_ARCH=$(uname -m)
case "$DETECTED_ARCH" in
    x86_64)
        NATIVE_ARCH="x86_64"
        NATIVE_PLATFORM="linux/amd64"
        ;;
    aarch64|arm64)
        NATIVE_ARCH="aarch64"
        NATIVE_PLATFORM="linux/arm64"
        ;;
    *)
        echo "Error: Unsupported detected architecture '$DETECTED_ARCH'" >&2
        exit 1
        ;;
esac
echo "Native architecture: $NATIVE_ARCH"

# Set platform(s) based on mode
if [[ "$MODE" == "$MODE_MULTIARCH" ]]; then
    PLATFORMS="linux/amd64,linux/arm64"
    echo "Building for platforms: $PLATFORMS"
else
    PLATFORMS="$NATIVE_PLATFORM"
    echo "Building for platform: $PLATFORMS (local native only)"
fi
export PLATFORMS

# Create isolated build context
python3 "$REPO_ROOT/docker/generate_sys_python_lock.py" --check
BUILD_CONTEXT_DIR=$(mktemp -d "${TMPDIR:-/tmp}/cvcuda_build.XXXXXX")
echo "Creating isolated build context at: $BUILD_CONTEXT_DIR"

cleanup_build_context() {
    echo "Cleaning up isolated build context: $BUILD_CONTEXT_DIR"
    rm -rf "$BUILD_CONTEXT_DIR"
}
trap cleanup_build_context EXIT

# Copy all necessary files to the isolated build context
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cp "$SCRIPT_DIR"/Dockerfile.* "$BUILD_CONTEXT_DIR/"
# Copy build requirements (docker/ is the source of truth for build dependencies)
cp "$SCRIPT_DIR"/requirements.sys_python.lock "$BUILD_CONTEXT_DIR/"
cp "$SCRIPT_DIR"/requirements.build.all_pythons.txt "$BUILD_CONTEXT_DIR/"

# Copy test requirements (single source of truth for test dependencies)
cp "$SCRIPT_DIR"/../tests/requirements.tests.common.txt "$BUILD_CONTEXT_DIR/"
cp "$SCRIPT_DIR"/../tests/requirements.tests.numpy1.txt "$BUILD_CONTEXT_DIR/"
cp "$SCRIPT_DIR"/../tests/requirements.tests.numpy2.txt "$BUILD_CONTEXT_DIR/"
cp "$SCRIPT_DIR"/../tests/requirements.tests.cu12.txt "$BUILD_CONTEXT_DIR/"
cp "$SCRIPT_DIR"/../tests/requirements.tests.cu12.numpy1.txt "$BUILD_CONTEXT_DIR/"
cp "$SCRIPT_DIR"/../tests/requirements.tests.cu13.txt "$BUILD_CONTEXT_DIR/"

# Copy bench requirements (single source of truth for benchmark dependencies)
cp "$SCRIPT_DIR"/../bench/python/requirements.bench.common.txt "$BUILD_CONTEXT_DIR/"
cp "$SCRIPT_DIR"/../bench/python/requirements.bench.cu12.txt "$BUILD_CONTEXT_DIR/"
cp "$SCRIPT_DIR"/../bench/python/requirements.bench.cu13.txt "$BUILD_CONTEXT_DIR/"

# Determine push/load strategy based on mode
if [[ "$MODE" == "$MODE_MULTIARCH" ]]; then
    echo "Multiarch mode: pushing images to registry '$REGISTRY_PREFIX'"
    PUSH_OR_LOAD="--push"
else
    echo "Local mode: loading images into local Docker"
    PUSH_OR_LOAD="--load"
fi

# Disable provenance and SBOM attestations to prevent hangs, especially with QEMU emulation
# These features can cause Docker buildx to hang during manifest push phase
ATTESTATION_FLAGS="--provenance=false --sbom=false"

# Set builder name based on mode
if [[ "$MODE" == "$MODE_MULTIARCH" ]]; then
    BUILDER_NAME="cvcuda_multiarch_builder"
else
    BUILDER_NAME="cvcuda_builder_${NATIVE_ARCH}"
fi

LOCK_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/cvcuda"
mkdir -p "$LOCK_DIR"
exec 9>"$LOCK_DIR/${BUILDER_NAME}.lock"
if ! flock -n 9; then
    echo "Error: another build_dockers.sh invocation is using $BUILDER_NAME" >&2
    exit 1
fi

cat > "$BUILD_CONTEXT_DIR/buildkitd.toml" <<EOF
[worker.oci]
  gc = true
  reservedSpace = "1MB"
  maxUsedSpace = "$CACHE_MAX_USED_SPACE"
  minFreeSpace = "$CACHE_MIN_FREE_SPACE"
  max-parallelism = $BUILD_MAX_PARALLELISM
[history]
  maxAge = 86400
  maxEntries = 10
EOF

# Check if builder already exists
if docker buildx ls | grep -q "^${BUILDER_NAME}[* ]"; then
    echo "Buildx builder '$BUILDER_NAME' already exists, reusing it"
    echo "Creation-time GC/parallelism settings are unchanged; per-image pruning uses the current cache limits"
else
    echo "Creating buildx builder: $BUILDER_NAME"
    docker buildx create --name "$BUILDER_NAME" --driver docker-container \
        --buildkitd-config "$BUILD_CONTEXT_DIR/buildkitd.toml"
fi

# Don't use 'docker buildx use' as it sets global state that conflicts with parallel builds
# Instead, we'll use --builder flag in each build command
docker buildx inspect --bootstrap "$BUILDER_NAME"

prune_build_cache() {
    echo "Trimming $BUILDER_NAME cache: target $CACHE_MAX_USED_SPACE used, $CACHE_MIN_FREE_SPACE free"
    docker buildx prune --builder "$BUILDER_NAME" --force --all \
        --max-used-space "$CACHE_MAX_USED_SPACE" \
        --min-free-space "$CACHE_MIN_FREE_SPACE" \
        --reserved-space 1MB
}

build_image() {
    local metadata_file="$BUILD_CONTEXT_DIR/build-metadata.json"
    local build_ref
    rm -f "$metadata_file"
    docker buildx build --metadata-file "$metadata_file" "$@" || return $?
    build_ref=$(python3 - "$metadata_file" <<'PY'
import json
import sys

with open(sys.argv[1]) as metadata:
    print(json.load(metadata)["buildx.build.ref"])
PY
    )
    if [[ "$build_ref" != "$BUILDER_NAME/"* || -z "${build_ref##*/}" ]]; then
        echo "Error: unexpected build reference in $metadata_file: $build_ref" >&2
        return 1
    fi
    docker buildx history rm --builder "$BUILDER_NAME" "${build_ref##*/}"
    prune_build_cache
}

prune_build_cache

# Note about QEMU emulation for multiarch builds
if [[ "$MODE" == "$MODE_MULTIARCH" ]]; then
    echo "Note: Multi-arch builds will use QEMU emulation for non-native architectures"
    echo "      This may be slower than native builds"

    # Optimize QEMU performance
    export QEMU_CPU=max
    echo "      QEMU_CPU set to 'max' for better performance"
fi

####### BASE IMAGES #######

# Manylinux2_28 with GCC 10
export MANYLINUX_GCC10="${REGISTRY_PREFIX}manylinux2_28_gcc10"
tag_args "$MANYLINUX_GCC10"
build_image \
    --builder "$BUILDER_NAME" \
    "${CACHE_FLAGS[@]}" \
    ${CACHE_REGISTRY_PREFIX:+--cache-from type=registry,ref=${MANYLINUX_GCC10}:v${VERSION}} \
    "${IMAGE_TAG_ARGS[@]}" \
    -f "$BUILD_CONTEXT_DIR/Dockerfile.gcc10.deps" \
    --build-arg "MANYLINUX_IMAGE_TAG=${MANYLINUX_IMAGE_TAG}" \
    ${REGISTRY_PREFIX:+--cache-to type=inline} \
    --platform ${PLATFORMS} \
    ${ATTESTATION_FLAGS} \
    ${PUSH_OR_LOAD} \
    "$BUILD_CONTEXT_DIR"

####### BUILDER IMAGES #######
# Manylinux-based, various GCC versions
# Dockerfile: Dockerfile.builder.deps
# CUDA toolkit is copied from official NVIDIA Docker images (multi-arch, no .run installer needed)

# GCC 10, CUDA 12.2
export BUILDER_CUDA_122="${REGISTRY_PREFIX}builder_cu12.2.2_gcc10"
tag_args "$BUILDER_CUDA_122"
build_image \
    --builder "$BUILDER_NAME" \
    "${CACHE_FLAGS[@]}" \
    ${CACHE_REGISTRY_PREFIX:+--cache-from type=registry,ref=${BUILDER_CUDA_122}:v${VERSION}} \
    "${IMAGE_TAG_ARGS[@]}" \
    -f "$BUILD_CONTEXT_DIR/Dockerfile.builder.deps" \
    --build-arg "FROM_IMAGE_NAME=${MANYLINUX_GCC10}:v${VERSION}" \
    --build-arg "CUDA_IMAGE=nvidia/cuda:12.2.2-devel-ubuntu22.04" \
    --build-arg "PYTHON_VERSIONS=${PYTHON_VERSIONS_310_TO_314}" \
    ${REGISTRY_PREFIX:+--cache-to type=inline} \
    --platform ${PLATFORMS} \
    ${ATTESTATION_FLAGS} \
    ${PUSH_OR_LOAD} \
    "$BUILD_CONTEXT_DIR"

# GCC 10, CUDA 12.5
export BUILDER_CUDA_125="${REGISTRY_PREFIX}builder_cu12.5.1_gcc10"
tag_args "$BUILDER_CUDA_125"
build_image \
    --builder "$BUILDER_NAME" \
    "${CACHE_FLAGS[@]}" \
    ${CACHE_REGISTRY_PREFIX:+--cache-from type=registry,ref=${BUILDER_CUDA_125}:v${VERSION}} \
    "${IMAGE_TAG_ARGS[@]}" \
    -f "$BUILD_CONTEXT_DIR/Dockerfile.builder.deps" \
    --build-arg "FROM_IMAGE_NAME=${MANYLINUX_GCC10}:v${VERSION}" \
    --build-arg "CUDA_IMAGE=nvidia/cuda:12.5.1-devel-ubuntu22.04" \
    --build-arg "PYTHON_VERSIONS=${PYTHON_VERSIONS_310_TO_314}" \
    ${REGISTRY_PREFIX:+--cache-to type=inline} \
    --platform ${PLATFORMS} \
    ${ATTESTATION_FLAGS} \
    ${PUSH_OR_LOAD} \
    "$BUILD_CONTEXT_DIR"

# GCC 10, CUDA 13.0.1
export BUILDER_CUDA_1301="${REGISTRY_PREFIX}builder_cu13.0.1_gcc10"
tag_args "$BUILDER_CUDA_1301"
build_image \
    --builder "$BUILDER_NAME" \
    "${CACHE_FLAGS[@]}" \
    ${CACHE_REGISTRY_PREFIX:+--cache-from type=registry,ref=${BUILDER_CUDA_1301}:v${VERSION}} \
    "${IMAGE_TAG_ARGS[@]}" \
    -f "$BUILD_CONTEXT_DIR/Dockerfile.builder.deps" \
    --build-arg "FROM_IMAGE_NAME=${MANYLINUX_GCC10}:v${VERSION}" \
    --build-arg "CUDA_IMAGE=nvidia/cuda:13.0.1-devel-ubuntu22.04" \
    --build-arg "PYTHON_VERSIONS=${PYTHON_VERSIONS_310_TO_314}" \
    ${REGISTRY_PREFIX:+--cache-to type=inline} \
    --platform ${PLATFORMS} \
    ${ATTESTATION_FLAGS} \
    ${PUSH_OR_LOAD} \
    "$BUILD_CONTEXT_DIR"

# GCC 10, CUDA 13.4.1
export BUILDER_CUDA_1341="${REGISTRY_PREFIX}builder_cu13.4.1_gcc10"
tag_args "$BUILDER_CUDA_1341"
build_image \
    --builder "$BUILDER_NAME" \
    "${CACHE_FLAGS[@]}" \
    ${CACHE_REGISTRY_PREFIX:+--cache-from type=registry,ref=${BUILDER_CUDA_1341}:v${VERSION}} \
    "${IMAGE_TAG_ARGS[@]}" \
    -f "$BUILD_CONTEXT_DIR/Dockerfile.builder.deps" \
    --build-arg "FROM_IMAGE_NAME=${MANYLINUX_GCC10}:v${VERSION}" \
    --build-arg "CUDA_IMAGE=nvidia/cuda:13.4.1-devel-ubuntu22.04" \
    --build-arg "PYTHON_VERSIONS=${PYTHON_VERSIONS_310_TO_314}" \
    ${REGISTRY_PREFIX:+--cache-to type=inline} \
    --platform ${PLATFORMS} \
    ${ATTESTATION_FLAGS} \
    ${PUSH_OR_LOAD} \
    "$BUILD_CONTEXT_DIR"

####### DEVEL IMAGES #######
# Ubuntu-based, various Python versions


# UBUNTU 22.04, CUDA 12.5, NUMPY 1
# Python 3.13 and 3.14 not supported by numpy 1
export DEVEL_U22_CU125_NUM1="${REGISTRY_PREFIX}devel_u22.04_cu12.5.1_num1"
tag_args "$DEVEL_U22_CU125_NUM1"
build_image \
    --builder "$BUILDER_NAME" \
    "${CACHE_FLAGS[@]}" \
    ${CACHE_REGISTRY_PREFIX:+--cache-from type=registry,ref=${DEVEL_U22_CU125_NUM1}:v${VERSION}} \
    "${IMAGE_TAG_ARGS[@]}" \
    -f "$BUILD_CONTEXT_DIR/Dockerfile.devel.deps" \
    --build-arg "BASE=nvidia/cuda:12.5.1-devel-ubuntu22.04" \
    --build-arg "PYTHON_VERSIONS=3.10" \
    --build-arg "VER_CUDA=12.5.1" \
    --build-arg "VER_NUMPY_MAJOR=1" \
    --build-arg "TORCH_CUDA_SUFFIX=cu12" \
    ${REGISTRY_PREFIX:+--cache-to type=inline} \
    --platform ${PLATFORMS} \
    ${ATTESTATION_FLAGS} \
    ${PUSH_OR_LOAD} \
    "$BUILD_CONTEXT_DIR"

# UBUNTU 22.04, CUDA 12.5, NUMPY 2, ALL PYTHON VERSIONS (3.10-3.14)
export DEVEL_U22_PY310_314_CU125_NUM2="${REGISTRY_PREFIX}devel_u22.04_py310-314_cu12.5.1_num2"
tag_args "$DEVEL_U22_PY310_314_CU125_NUM2"
build_image \
    --builder "$BUILDER_NAME" \
    "${CACHE_FLAGS[@]}" \
    ${CACHE_REGISTRY_PREFIX:+--cache-from type=registry,ref=${DEVEL_U22_PY310_314_CU125_NUM2}:v${VERSION}} \
    "${IMAGE_TAG_ARGS[@]}" \
    -f "$BUILD_CONTEXT_DIR/Dockerfile.devel.deps" \
    --build-arg "BASE=nvidia/cuda:12.5.1-devel-ubuntu22.04" \
    --build-arg "PYTHON_VERSIONS=${PYTHON_VERSIONS_310_TO_314}" \
    --build-arg "VER_CUDA=12.5.1" \
    --build-arg "VER_NUMPY_MAJOR=2" \
    --build-arg "TORCH_CUDA_SUFFIX=cu12" \
    --build-arg "CPYTHON_314T_VERSION=${cpython_314t}" \
    --build-arg "CPYTHON_314T_SHA256=${cpython_314t_sha256}" \
    ${REGISTRY_PREFIX:+--cache-to type=inline} \
    --platform ${PLATFORMS} \
    ${ATTESTATION_FLAGS} \
    ${PUSH_OR_LOAD} \
    "$BUILD_CONTEXT_DIR"


# UBUNTU 26.04, CUDA 13.4.1, NUMPY 2
export DEVEL_U26_CU1341_NUM2="${REGISTRY_PREFIX}devel_u26.04_cu13.4.1_num2"
tag_args "$DEVEL_U26_CU1341_NUM2"
build_image \
    --builder "$BUILDER_NAME" \
    "${CACHE_FLAGS[@]}" \
    ${CACHE_REGISTRY_PREFIX:+--cache-from type=registry,ref=${DEVEL_U26_CU1341_NUM2}:v${VERSION}} \
    "${IMAGE_TAG_ARGS[@]}" \
    -f "$BUILD_CONTEXT_DIR/Dockerfile.devel.deps" \
    --build-arg "BASE=nvidia/cuda:13.4.1-devel-ubuntu26.04" \
    --build-arg "PYTHON_VERSIONS=3.14 3.14t" \
    --build-arg "VER_CUDA=13.4.1" \
    --build-arg "VER_NUMPY_MAJOR=2" \
    --build-arg "TORCH_CUDA_SUFFIX=cu13" \
    --build-arg "CPYTHON_314T_VERSION=${cpython_314t}" \
    --build-arg "CPYTHON_314T_SHA256=${cpython_314t_sha256}" \
    --build-arg "INSTALL_NSIGHT_COMPUTE=1" \
    ${REGISTRY_PREFIX:+--cache-to type=inline} \
    --platform ${PLATFORMS} \
    ${ATTESTATION_FLAGS} \
    ${PUSH_OR_LOAD} \
    "$BUILD_CONTEXT_DIR"

# UBUNTU 26.04, CUDA 13.4.1, NUMPY 2, ALL PYTHON VERSIONS (3.10-3.14)
export DEVEL_U26_PY310_314_CU1341_NUM2="${REGISTRY_PREFIX}devel_u26.04_py310-314_cu13.4.1_num2"
tag_args "$DEVEL_U26_PY310_314_CU1341_NUM2"
build_image \
    --builder "$BUILDER_NAME" \
    "${CACHE_FLAGS[@]}" \
    ${CACHE_REGISTRY_PREFIX:+--cache-from type=registry,ref=${DEVEL_U26_PY310_314_CU1341_NUM2}:v${VERSION}} \
    "${IMAGE_TAG_ARGS[@]}" \
    -f "$BUILD_CONTEXT_DIR/Dockerfile.devel.deps" \
    --build-arg "BASE=nvidia/cuda:13.4.1-devel-ubuntu26.04" \
    --build-arg "PYTHON_VERSIONS=${PYTHON_VERSIONS_310_TO_314}" \
    --build-arg "VER_CUDA=13.4.1" \
    --build-arg "VER_NUMPY_MAJOR=2" \
    --build-arg "TORCH_CUDA_SUFFIX=cu13" \
    --build-arg "CPYTHON_314T_VERSION=${cpython_314t}" \
    --build-arg "CPYTHON_314T_SHA256=${cpython_314t_sha256}" \
    --build-arg "INSTALL_NSIGHT_COMPUTE=1" \
    ${REGISTRY_PREFIX:+--cache-to type=inline} \
    --platform ${PLATFORMS} \
    ${ATTESTATION_FLAGS} \
    ${PUSH_OR_LOAD} \
    "$BUILD_CONTEXT_DIR"


echo "Images complete; retaining bounded cache in $BUILDER_NAME for incremental builds"
