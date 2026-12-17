#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
mode=${1:-check}
if [[ "$mode" == download ]]; then
    mkdir -p models
    base=https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/bb5d59e06d9551d752d08b292a50eb208b07ab1f
    while read -r index digest; do
        name="qwen2.5-7b-instruct-q4_k_m-0000$index-of-00002.gguf"
        file="models/$name"
        if [[ ! -f "$file" ]]; then
            curl -fL --retry 3 -C - -o "$file.part" "$base/$name"
            echo "$digest  $file.part" | sha256sum -c -
            mv "$file.part" "$file"
        else
            echo "$digest  $file" | sha256sum -c -
        fi
    done <<'HASHES'
1 dfce12e3862a5283ccfb88221b48480e58745165de856439950d0f22590580db
2 539cf93f78e887edea1c04e2d7d8cdaca9d01dae9c9025bcb8accbe29df3d72a
HASHES
    exit 0
fi
source .venv/bin/activate
for icd in /usr/share/vulkan/icd.d/radeon_icd.x86_64.json /usr/share/vulkan/icd.d/radeon_icd.json; do
    if [[ -f "$icd" ]]; then
        export VK_DRIVER_FILES="$icd"
        break
    fi
done
[[ -f "$icd" ]] || { echo "Mesa RADV ICD missing" >&2; exit 1; }
export GGML_VK_VISIBLE_DEVICES=0,1
python dual_radeon.py
case "$mode" in
    check) python -c 'import llama_cpp as l; print("llama-cpp-python",l.__version__); raise SystemExit(0 if l.llama_supports_gpu_offload() else "GPU offload unavailable")'; exit ;;
    smoke) python dual_radeon.py --smoke; exit ;;
    prepare) extra=(--prepare-only) ;;
    pilot) extra=() ;;
    full) extra=(--full) ;;
    *) echo "Use check, download, smoke, prepare, pilot or full" >&2; exit 2 ;;
esac
exec python -u time_4090.py --config configs/dual-radeon.json --csv "${2:-LLM-QUERY-RESPONSES.csv}" "${extra[@]}"
