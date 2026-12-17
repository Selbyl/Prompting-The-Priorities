#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source /etc/os-release
[[ "$ID" == ubuntu && "$VERSION_ID" == 24.04 && "$(uname -m)" == x86_64 && $EUID != 0 ]] || {
    echo "Run as your regular sudo-enabled user on Ubuntu Server 24.04 LTS x86_64." >&2
    exit 1
}
sudo apt-get update
sudo apt-get install -y build-essential cmake ninja-build pkg-config python3-venv python3-dev \
    curl ca-certificates linux-firmware mesa-vulkan-drivers vulkan-tools libvulkan-dev \
    glslc glslang-tools spirv-tools spirv-headers libshaderc-dev pciutils tmux
if ! id -nG | tr ' ' '\n' | grep -qx render; then
    sudo usermod -aG render "$USER"
    echo "Log out completely and reconnect (or reboot), then rerun bash setup-ubuntu.sh."
    exit 1
fi
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
CMAKE_ARGS="-DGGML_VULKAN=ON -DGGML_CUDA=OFF -DGGML_HIP=OFF" CMAKE_BUILD_PARALLEL_LEVEL=4 \
    python -m pip install --no-cache-dir --force-reinstall --no-binary llama-cpp-python \
    "llama-cpp-python==0.3.25" "numpy>=1.26,<3"
python -m pip install -r requirements.txt
python -m pip check
bash run-radeon.sh check
