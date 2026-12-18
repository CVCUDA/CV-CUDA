[//]: # "SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved."
[//]: # "SPDX-License-Identifier: Apache-2.0"
[//]: # ""
[//]: # "Licensed under the Apache License, Version 2.0 (the 'License');"
[//]: # "you may not use this file except in compliance with the License."
[//]: # "You may obtain a copy of the License at"
[//]: # "http://www.apache.org/licenses/LICENSE-2.0"
[//]: # ""
[//]: # "Unless required by applicable law or agreed to in writing, software"
[//]: # "distributed under the License is distributed on an 'AS IS' BASIS"
[//]: # "WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied."
[//]: # "See the License for the specific language governing permissions and"
[//]: # "limitations under the License."

# CV-CUDA Docker Infrastructure

This directory contains the Docker infrastructure for building and developing CV-CUDA across multiple environments, architectures, and dependency combinations.

## Overview

The Docker setup is organized into two main categories of images:
1. **Builder Images** - Manylinux-based images for building redistributable packages
2. **Development Images** - Ubuntu-based images with full development/test environments

All images are **multi-architecture manifests** supporting:
- **x86_64** (AMD64)
- **aarch64** (ARM64)

Docker automatically selects the appropriate architecture when pulling images.

## Builder Images

Combines manylinux base with CUDA toolkit for building CV-CUDA packages.

| Image Name | GCC Version | CUDA Version | Base Image |  Purpose |
|------------|-------------|--------------|----------------|---------|
| `builder_cu12.2.2_gcc10` | 10 | 12.2.2 | `manylinux_2_28` | CUDA 12.2 builds for CV-CUDA packages (multi-arch) |
| `builder_cu12.5.1_gcc10` | 10 | 12.5.1 | `manylinux_2_28` | CUDA 12.5 builds for CV-CUDA packages (multi-arch) |
| `builder_cu13.0.1_gcc10` | 10 | 13.0.1 | `manylinux_2_28` | CUDA 13.0 builds for CV-CUDA packages (multi-arch) |
| `builder_cu13.4.1_gcc10` | 10 | 13.4.1 | `manylinux_2_28` | CUDA 13.4 builds for CV-CUDA packages (multi-arch) |

### Build Dependencies

| Image Name | Base Image | Dockerfile | Purpose |
|------------|------------|------------|---------|
| manylinux2_28_gcc${GCC_VER} | ManyLinux 2_28 (gcc 10) | Dockerfile.gcc${GCC_VER}.deps | Gcc base images, adding gcc to ManyLinux (multi-arch) |
| cu${CUDA_VER} | Ubuntu 22.04 | Dockerfile.cuda${CU_VER}.deps | CUDA base images, adding cuda toolkit to Ubuntu (multi-arch) |
| builder_cu${CUDA_VER}_gcc${GCC_VER} | ManyLinux 2_28 (gcc 10) | Dockerfile.builder.deps | Builder images, combining the Gcc base images with CUDA copied from the CUDA base images (multi-arch) |



```text
┌─────────────────┐    ┌─────────────────┐
│   ManyLinux     │    │   Ubuntu 22.04  │
└─────────┬───────┘    └─────────┬───────┘
          │                      │
          │ + GCC                │ + CUDA Toolkit
          │                      │
          ▼                      ▼
┌─────────────────┐    ┌─────────────────┐
│ GCC Base Images │    │ CUDA Base Images│
└─────────┬───────┘    └─────────┬───────┘
          │                      │
          │ BASE                 │ COPY CUDA binaries
          └──────────┬───────────┘
                     │
                     │ Combine
                     ▼
           ┌─────────────────┐
           │ Builder Images  │
           └─────────────────┘
```



### Builder Image Features

All builder images include:
- **CMake 3.24.4** - Modern build system
- **Python Support** - Multiple Python versions (3.10-3.14) from ManyLinux
- **nanobind** - Installed for all Python versions (Python bindings build dependency)
- **dlpack** - DLPack tensor exchange protocol headers (installed from source)
- **Documentation Tools** - Sphinx 8.1.3, sphinx_rtd_theme, breathe
- **Development Tools** - patchelf 0.19.1.0, setuptools, wheel
- **Host Compilers** - GCC 10 (gcc-toolset-10) and Clang 14.0.0 (pinned official LLVM 14.0.0
  prebuilt, SHA256-verified). Clang is a commonly-supported version, compatible with every CUDA
  toolkit in the matrix (CUDA 12.2 caps NVCC host Clang at 15). The plain
  ``clang``/``clang++``/``clang-14``/``clang++-14`` on PATH are wrappers that pin
  ``--gcc-toolchain`` to gcc-toolset-10, so Clang deterministically uses gcc-toolset-10's
  headers, crt and libstdc++ (the GCC 10 compatibility this manylinux builder retains). One
  image produces both GCC and Clang builds; override the host compiler with both ``CC`` and
  ``CXX`` (e.g. ``CC=gcc CXX=g++`` or ``CC=clang-14 CXX=clang++-14``).
- **CUDA Integration** - Full CUDA toolkit from base CUDA images
- **Git Support** - git-lfs for large file handling

## Development Images

Full Ubuntu-based environments with multiple Python versions, Numpy and Torch for development or testing purposes.

We leverage [NVIDIA-maintained base images](https://hub.docker.com/r/nvidia/cuda/tags) `nvidia/cuda:${CUDA_VER}$-devel-ubuntu${UB_VER}$`.

Dockerfile:  `Dockerfile.devel.deps`

The build script `build_dockers.sh` creates several development image variants:

| Image | Base Image | CUDA | NumPy | PyTorch | Python Versions |
|-------|------------|------|-------|---------|-----------------|
| `devel_u26.04_cu13.4.1_num2` | nvidia/cuda:13.4.1-devel-ubuntu26.04 | 13.4.1 | 2.x (2.2.6 / 2.4.6) | 2.14.0 | 3.14 (multi-arch)¹ |
| `devel_u22.04_cu12.5.1_num1` | nvidia/cuda:12.5.1-devel-ubuntu22.04 | 12.5.1 | 1.26.4 | 2.14.0 | 3.10 (multi-arch) |
| `devel_u22.04_py310-314_cu12.5.1_num2` | nvidia/cuda:12.5.1-devel-ubuntu22.04 | 12.5.1 | 2.x (2.2.6 / 2.4.6) | 2.14.0 | 3.10-3.14 (multi-arch) |
| `devel_u26.04_py310-314_cu13.4.1_num2` | nvidia/cuda:13.4.1-devel-ubuntu26.04 | 13.4.1 | 2.x (2.2.6 / 2.4.6) | 2.14.0 | 3.10-3.14 (multi-arch)¹ |

The NumPy 1 image uses CuPy 13.6.0, the newest release compatible with NumPy
1.26. The NumPy 2 images use CuPy 14.2.0.

PyTorch 2.14.0 and torchvision 0.29.0 use the `cu126` and `cu130` wheel indexes.
NumPy 2.2.6 is retained for Python 3.10; Python 3.11+ uses NumPy 2.4.6.

¹ The CUDA 13.4 / Ubuntu 26.04 devel images are built with `INSTALL_NSIGHT_COMPUTE=1`,
which adds the Nsight Compute (`ncu`) and Nsight Systems (`nsys`) CLIs for kernel/timeline
profiling (the `num2` 3.14 image is also the CI `TestBenchmarks` runner). The CUDA 12.5
devel images leave the arg at its `0` default to stay lean (Nsight Compute alone is
~1.5-2.5 GB).

**Key Features:**
- **Python Versions:** 3.10, 3.11, 3.12, 3.13, 3.14
- **Development Tools:** CMake 3.31.12, build-essential, clang-14 (Ubuntu 22.04), clang-18 (Ubuntu 26.04), ninja-build
- **Compilers:** GCC 10-13 (Ubuntu 22.04), GCC 11-15 (Ubuntu 26.04)
- **Profiling (CUDA 13.4 devel images):** Nsight Compute (`ncu`), Nsight Systems (`nsys`)
- **Testing:** Google Test/Mock, pytest
- **ML Frameworks:** PyTorch, CuPy (CUDA-specific versions)
- **Documentation:** Doxygen, Sphinx ecosystem
- **Version Control:** git, git-lfs, pre-commit

### Version Management

All pinned Python package versions (cupy, numpy, torchvision, nvimgcodec, etc.) are defined
in **`versions.env`** at the repository root — the single source of truth.

To update a version:
1. Edit `versions.env`
2. Run `bash generate_requirements.sh`
3. Run `python3 docker/generate_sys_python_lock.py` (requires `uv`) to refresh the
   hashed system-Python build/docs lock, `docker/requirements.sys_python.lock`
4. Commit `versions.env` and the regenerated tracked files together

Most requirements files under `tests/`, `bench/`, and `samples/` are **auto-generated** from
`versions.env` and carry an `AUTO-GENERATED` header. Do not edit them directly.

The generated dependency groups include:

| File | Purpose |
|------|---------|
| `docker/requirements.build.sys_python.txt` | System Python: build, packaging, and linting tools |
| `docs/requirements.docs.txt` | System Python: Sphinx documentation tools |
| `docker/requirements.build.all_pythons.txt` | All Python versions: nanobind for CMake find_package |
| `tests/requirements.tests.common.txt` | All Python versions: pytest and typing-extensions |

Both images enforce the system-Python lock with pip's `--require-hashes`.
The image build and pre-commit hook reject stale locks. When updating the pip
bootstrap in `Dockerfile.devel.deps`, update `GET_PIP_COMMIT` and `GET_PIP_SHA256`
together, including when overriding these build arguments.

### Build Script

**`build_dockers.sh`** - Main orchestration script for building all Docker images.

#### Usage
```bash
# Build locally for native architecture only (default)
./build_dockers.sh

# Explicitly force local build mode (native architecture only)
./build_dockers.sh "" local

# Build and push multi-arch images (x86_64 + aarch64) to registry
./build_dockers.sh $REGISTRY_PREFIX multiarch
```
where $REGISTRY_PREFIX should be set to your remote registry.

**Modes:**
- `local` - Build for native architecture only, load into local Docker (default when no registry)
- `multiarch` - Build for both x86_64 and aarch64, push to registry (default when registry provided)

#### Incremental Builds and Disk Usage

For routine rebuilds, leave `NO_CACHE` unset. The script imports each image's
versioned registry cache and exports inline cache with every push. BuildKit
compares the actual Dockerfile, build arguments, input files, and base images;
unchanged layers are reused, rather than treating an existing tag as proof that
the image is current. A cache-resolution/export pass still runs for each image,
and evicted data may need downloading again, but cached `RUN` steps do not rerun.

The dedicated builder is retained across invocations. Unused cache is pruned
before the first image and immediately after each successful push or local load,
instead of accumulating all nine images' build state until the end. Successful
Buildx history records are removed; a failed build's record and cache remain
available for diagnosis and retry. Concurrent script invocations using the same
builder are rejected with an advisory lock.

| Environment Variable | Default | Purpose |
|----------------------|---------|---------|
| `CACHE_MAX_USED_SPACE` | `20GB` | Target maximum retained builder cache after pruning |
| `CACHE_MIN_FREE_SPACE` | `40GB` | Target free space on the builder's filesystem |
| `BUILD_MAX_PARALLELISM` | `2` | Maximum concurrent BuildKit execution steps on newly created builders |

Space settings accept whole `MB`, `GB`, or `TB` values. The maximum must be
positive; the free-space target may be zero. Pruning retains a minimum of 1 MB.
New builders also receive automatic garbage-collection settings using these
limits. Existing builders keep their creation-time GC and parallelism settings,
but per-image pruning always uses the current space settings. To change a
builder's creation-time settings, remove it while idle and rerun the script;
this discards its local cache, not the registry cache.

These are **best-effort cache targets, not hard limits on peak disk usage**.
Active layers and retained build results cannot always be pruned; both
architectures of a large image can need substantially more space while building
and exporting. Pruning affects only the selected builder, never unrelated Docker
data. In `local` mode, images loaded into Docker's image store remain on disk and
are outside this cache budget. Prefer `multiarch` mode for registry publication
without retaining those additional local image copies.

The host needs Python 3, `flock`, and a Docker Buildx version supporting
`history rm` and the `prune --max-used-space`, `--min-free-space`, and
`--reserved-space` options. The script checks these prerequisites before building.

```bash
CACHE_MAX_USED_SPACE=12GB CACHE_MIN_FREE_SPACE=40GB \
  ./docker/build_dockers.sh "$REGISTRY_PREFIX" multiarch
```

### Using Development Images
```bash
# Run development container (automatically selects correct architecture)
docker run -it --gpus all devel_u22.04_cu12.5.1_num1:v19

# Mount source code for development
docker run -it --gpus all \
  -v /path/to/cvcuda:/workspace \
  devel_u22.04_cu12.5.1_num1:v19
```

### Using Builder Images for Package Creation
```bash
# Use builder for creating wheels (automatically selects correct architecture)
docker run -it --gpus all \
  -v /path/to/cvcuda:/workspace \
  builder_cu12.5.1_gcc10:v19
```

## Maintenance Notes

### Updating image Versions

Increment `VERSION` variable in `build_dockers.sh` when changing Dockerfiles.
Run build script to create new image versions

### Adding New CUDA Versions
1. Create new `Dockerfile.cuda{version}.deps` with architecture detection logic (see existing files for pattern)
   - Use `dpkg --print-architecture` to detect amd64 vs arm64
   - Download appropriate CUDA installer (`linux.run` for x86_64, `linux_sbsa.run` for aarch64)
2. Add corresponding sections in `build_dockers.sh`
3. Update development image variants as needed

### Adding New Python Versions

For builder images, Python versions available come directly from the base ManyLinux.

For development images, update the build arguments to docker buildx in `build_dockers.sh`: `--build-arg "PYTHON_VERSIONS=3.10 3.11 3.12 3.13 3.14"`


## Troubleshooting

### Build Failures
- Check Docker buildx is installed and available
- Ensure sufficient disk space for multi-stage builds
- Verify network connectivity for downloading CUDA installers

### ARM64 Emulation and ldconfig

Under QEMU, `ldconfig` can intermittently segfault during process startup,
before it reads any libraries. A failure immediately after Python's successful
`ensurepip` output can therefore come from the following `ldconfig` command,
not Python itself.

The Dockerfiles scope `QEMU_RESERVED_VA=0x100000000` to each explicit `ldconfig`
invocation. This reserves 4 GiB of guest virtual address space for that command
to avoid the observed startup failure. It does not allocate 4 GiB of physical
memory or change the host's emulator registration. Do not turn it into a global
Docker `ENV`: Python, compilers, and other tools must retain their normal address
space. This mitigation does not establish that every QEMU segmentation fault
has the same cause.

### ARM64 Emulation and tar

On Ubuntu 26.04, `tar: Cannot open: Invalid argument` after a successful archive
checksum check can indicate a host-emulator incompatibility. The registered
QEMU 9.2.2 reproduced this with the verified ccache 4.14 archive: `openat2`
returned `EINVAL`. Updating only the host's ARM64 registration to the tested
QEMU 10.2.3 resolved it, including in an uncached build through the same builder.

Check the host's registered emulator rather than assuming BuildKit's bundled
QEMU is used. Update the ARM64 registration only while builds are idle; this
does not require changing the archive checksum, recreating the builder, or
clearing its cache. The scoped `ldconfig` workaround addresses a separate
startup failure and remains necessary for the tested emulation setup.

### Cache Issues

Set `NO_CACHE=1` when invoking `build_dockers.sh` to pass `--no-cache --pull`
to every image build and skip registry-cache imports. Cache exports remain
enabled for subsequent builds. This still pushes images in `multiarch` mode:

```bash
NO_CACHE=1 VERSION=19 ./docker/build_dockers.sh <REGISTRY_PREFIX> multiarch
```

For a completely fresh start, including package-download cache mounts, first
remove the relevant idle builder with `docker buildx rm cvcuda_multiarch_builder`
(or `cvcuda_builder_x86_64`/`cvcuda_builder_aarch64` for local builds), without
`--keep-state`. The script recreates it. Do not remove a builder while it is
building, or prune unrelated Docker data. Removing the local builder alone does
not prevent registry-cache reuse; use `NO_CACHE=1` for the next build as well.

### Registry Authentication
- Ensure proper authentication to registry before using `REGISTRY_PREFIX`
- Use `docker login` for private registries
