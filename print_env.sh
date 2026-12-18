#!/usr/bin/env bash

# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

# Usage:
# "./print_env.sh" - prints to stdout
# "./print_env.sh > env.txt" - prints to file "env.txt"

driver_env_file=""
if [ "$#" -gt 0 ]; then
    if [ "$#" -ne 2 ] || [ "$1" != "--driver-env-file" ]; then
        echo "Usage: $0 [--driver-env-file PATH]" >&2
        exit 2
    fi
    driver_env_file="$2"
    if [ -e "$driver_env_file" ] || [ -L "$driver_env_file" ]; then
        echo "Driver environment output must not already exist" >&2
        exit 2
    fi
fi

print_env() {
echo "**git***"
if [ "$(git rev-parse --is-inside-work-tree 2>/dev/null)" == "true" ]; then
git log --decorate -n 1
echo "**git submodules***"
git submodule status --recursive
else
echo "Not inside a git repository"
fi
echo

echo "***OS Information***"
cat /etc/*-release
uname -a
echo

echo "***Docker Image***"
echo "${DOCKER_IMAGE_FULL:-(unset; not running in CI container?)}"
echo

echo "***GPU Information***"
nvidia-smi
echo

echo "***Driver Stack***"
if [ -r /proc/driver/nvidia/version ]; then
    awk '/NVRM version/{sub(/^[^:]+:[[:space:]]+/,""); print "Kernel NVRM module:      " $0; exit}' /proc/driver/nvidia/version
else
    echo "Kernel NVRM module:      (not readable from container)"
fi
ud=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)
echo "Userspace driver (smi):  ${ud:-unknown}"
libcuda_path=$(ldconfig -p 2>/dev/null | awk '/libcuda\.so\.1 /{print $NF; exit}')
echo "libcuda.so.1 (ldconfig): ${libcuda_path:-not found}"
if [ -n "$libcuda_path" ]; then
    libcuda_real=$(readlink -f "$libcuda_path" 2>/dev/null)
    [ -n "$libcuda_real" ] && [ "$libcuda_real" != "$libcuda_path" ] && echo "libcuda.so.1 (resolved): $libcuda_real"
fi

# Container Toolkit / CDI injection probe
host_libcuda_files=$(find /usr/lib /lib /opt -maxdepth 6 -name 'libcuda.so.[0-9]*' \
    -not -path '*/compat/*' 2>/dev/null | sort -u)
compat_libcuda_files=$(find /usr/local -maxdepth 6 -path '*/compat/libcuda.so.[0-9]*' 2>/dev/null | sort -u)
libnv_count=$(find /usr/lib /lib -maxdepth 4 -name 'libnvidia-*.so.[0-9]*' \
    -not -path '*/compat/*' 2>/dev/null | wc -l)

echo "Non-compat libcuda.so.* visible (provenance not inferred):"
if [ -z "$host_libcuda_files" ]; then
    echo "  (none)"
else
    echo "$host_libcuda_files" | sed 's/^/  /'
fi
echo "Compat libcuda.so.* (container-bundled forward-compat shim):"
if [ -z "$compat_libcuda_files" ]; then
    echo "  (none)"
else
    echo "$compat_libcuda_files" | sed 's/^/  /'
fi
echo "libnvidia-*.so.* in /usr/lib (toolkit normally injects 15+): ${libnv_count}"

echo "ld.so.conf.d entries (informational; runtime loading is checked by the smoke test):"
if [ -d /etc/ld.so.conf.d ]; then
    ls -1 /etc/ld.so.conf.d 2>/dev/null | sed 's/^/  /'
else
    echo "  (no /etc/ld.so.conf.d directory)"
fi

ld_pick_real=""
if [ -n "$libcuda_path" ]; then
    ld_pick_real=$(readlink -f "$libcuda_path" 2>/dev/null || echo "$libcuda_path")
fi
echo "Driver cache observation (not actual process loading): ${ld_pick_real:-unknown}"
echo "Version differences and compat paths require runtime verification, not automatic rejection."
echo

echo "***CPU***"
lscpu
echo

echo "***CMake***"
which cmake && cmake --version
echo

echo "***g++***"
which g++ && g++ --version
echo

echo "***nvcc***"
which nvcc && nvcc --version
echo

echo "***Python***"
which python3 && python3 --version
echo

echo "***Environment Variables***"

printf '%-32s: %s\n' PATH $PATH

printf '%-32s: %s\n' LD_LIBRARY_PATH $LD_LIBRARY_PATH

printf '%-32s: %s\n' NUMBAPRO_NVVM $NUMBAPRO_NVVM

printf '%-32s: %s\n' NUMBAPRO_LIBDEVICE $NUMBAPRO_LIBDEVICE

printf '%-32s: %s\n' CONDA_PREFIX $CONDA_PREFIX

printf '%-32s: %s\n' PYTHON_PATH $PYTHON_PATH

echo


# Print conda packages if conda exists
if type "conda" &> /dev/null; then
echo '***conda packages***'
which conda && conda list
echo
# Print pip packages using system python
elif type "python3" &> /dev/null; then
echo "conda not found"
echo "***pip packages***"
which pip && python3 -m pip list
echo
else
echo "conda not found"
echo "pip not found"
fi
}

echo "<details><summary>Click here to see environment details</summary><pre>"
echo "     "
print_env | while read -r line; do
    echo "     $line"
done
echo "</pre></details>"

print_smoke_diagnostics() {
    local reason="$1"
    local kernel cached
    kernel=$(awk '/NVRM version/{print; exit}' /proc/driver/nvidia/version 2>/dev/null)
    cached=$(ldconfig -p 2>/dev/null | awk '/libcuda\.so\.1 /{print $NF; exit}')
    echo
    echo "================== CUDA ENVIRONMENT FAILURE =================="
    echo "REASON:   ${reason}"
    echo "WHEN:     $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
    echo "NODE:     ${K8S_NODE_NAME:-unknown}"
    echo "POD:      ${POD_NAME:-${HOSTNAME:-unknown}}"
    echo "BUILD:    ${BUILD_URL:-N/A}"
    echo "KERNEL:   ${kernel:-unknown}"
    echo "CACHE:    ${cached:-unknown} (not loaded-path proof)"
    echo "EVIDENCE: Smoke process libcuda mappings and numeric CUDA errors above."
    echo "ACTION:   Compare package ownership and container mounts with the pristine image"
    echo "          and host installation; repair stale host userspace/CDI/runtime injection."
    echo "          Do not remove supported compat libraries based on version differences alone."
    echo "=============================================================="
    echo
}

if which nvcc &> /dev/null; then
    CUDA_TEST=$(mktemp /tmp/cuda_check_XXXXXX.cu)
    cat > "$CUDA_TEST" << 'EOF2'
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cuda_runtime.h>
int main() {
    int dev = -1, count = 0, failures = 0;
    cudaError_t err;
    err = cudaGetDeviceCount(&count);
    printf("cudaGetDeviceCount: %s (error=%d, %d devices)\n", cudaGetErrorString(err), static_cast<int>(err), count);
    if (err != cudaSuccess || count == 0) failures++;
    err = cudaGetDevice(&dev);
    printf("cudaGetDevice:      %s (error=%d, device %d)\n", cudaGetErrorString(err), static_cast<int>(err), dev);
    if (err != cudaSuccess) failures++;
    void *ptr = 0;
    err = cudaMalloc(&ptr, 256);
    printf("cudaMalloc(256):    %s (error=%d, ptr=%p)\n", cudaGetErrorString(err), static_cast<int>(err), ptr);
    if (err != cudaSuccess) failures++;
    if (ptr) cudaFree(ptr);
    cudaStream_t stream = 0;
    err = cudaStreamCreate(&stream);
    printf("cudaStreamCreate:   %s (error=%d)\n", cudaGetErrorString(err), static_cast<int>(err));
    if (err != cudaSuccess) failures++;
    if (stream) cudaStreamDestroy(stream);
    FILE *maps = fopen("/proc/self/maps", "r");
    const char *expected = getenv("CVCUDA_EXPECTED_LIBCUDA");
    bool foundDriver = false;
    if (maps) {
        char mapping[4096];
        while (fgets(mapping, sizeof(mapping), maps)) {
            if (strstr(mapping, "libcuda.so")) {
                printf("Mapped libcuda: %s", mapping);
                foundDriver = true;
                char *path = strchr(mapping, '/');
                if (path) path[strcspn(path, "\n")] = '\0';
                if (expected && (!path || strcmp(path, expected) != 0)) failures++;
            }
        }
        fclose(maps);
    }
    if (expected && !foundDriver) failures++;
    return failures > 0 ? 1 : 0;
}
EOF2
    CUDA_BIN=$(mktemp /tmp/cuda_check_XXXXXX)
    NVCC_ERR=$(mktemp /tmp/cuda_nvcc_err_XXXXXX)
    if ! nvcc -o "$CUDA_BIN" "$CUDA_TEST" -cudart shared -Xlinker -rpath,/usr/local/cuda/lib64 2>"$NVCC_ERR"; then
        echo "ERROR: Failed to compile CUDA smoke test ($CUDA_TEST -> $CUDA_BIN)"
        nvcc_stderr=$(cat "$NVCC_ERR")
        echo "nvcc stderr:"
        echo "$nvcc_stderr"
        print_smoke_diagnostics "nvcc failed to compile smoke test" "$nvcc_stderr"
        rm -f "$CUDA_TEST" "$CUDA_BIN" "$NVCC_ERR"
        exit 1
    fi
    rm -f "$NVCC_ERR"
    smoke_out=$("$CUDA_BIN" 2>&1)
    smoke_rc=$?
    echo "$smoke_out"
    if [ $smoke_rc -ne 0 ]; then
        print_smoke_diagnostics "cuda runtime call failed (driver/userspace mismatch likely)" "$smoke_out"
        echo "ERROR: CUDA compute smoke test failed on this node. Check GPU/driver compatibility."
        rm -f "$CUDA_TEST" "$CUDA_BIN"
        exit 1
    fi
    rm -f "$CUDA_TEST" "$CUDA_BIN"
fi
