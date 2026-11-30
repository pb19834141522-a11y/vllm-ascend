#!/usr/bin/env bash
set -euo pipefail

# Run in an isolated Ascend container with the pinned Python dependencies.
root=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$root/../.." && pwd)
vllm_revision=c4df37dfcc7f72ca41cd43801a468526ecf99a2b
python=${TP8_PYTHON:-python3}
: "${VLLM_DIR:?Set VLLM_DIR to the pinned vLLM checkout}"
if [[ $(git -C "$VLLM_DIR" rev-parse HEAD) != "$vllm_revision" ]]; then
    echo "VLLM_DIR must be checked out at $vllm_revision" >&2
    exit 1
fi
source "$root/scripts/model_environment.sh"

(
    cd "$VLLM_DIR"
    # vLLM still needs the Rust frontend and tool parser from this revision.
    VLLM_TARGET_DEVICE=empty VLLM_REQUIRE_RUST_FRONTEND=1 \
        "$python" -m pip install -v -e . --no-deps --no-build-isolation
)
git -C "$repo" submodule update --init --recursive
(
    cd "$repo"
    COMPILE_CUSTOM_KERNELS=1 "$python" -m pip install -v -e . --no-deps --no-build-isolation
)
"$python" - <<'PY'
import torch
import vllm_ascend.utils

vllm_ascend.utils.enable_custom_op()
assert torch.ops._C_ascend.spec_k_fused_route_abi_version() == 1
print("Reserved-bucket fused routing ABI 1 is available")
PY
