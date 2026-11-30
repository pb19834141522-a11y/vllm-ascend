#!/usr/bin/env bash
# Source from the Ascend container before launching or exporting a profile.
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd "$root/../.." && pwd)

# CANN and ATB setup scripts reference unset optional variables.
case $- in
    *u*) set +u; restore_nounset=1 ;;
    *) restore_nounset=0 ;;
esac
source /usr/local/Ascend/ascend-toolkit/set_env.sh || return
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1 || return
if (( restore_nounset )); then
    set -u
fi
: "${VLLM_DIR:?Set VLLM_DIR to the pinned vLLM checkout}"
export PYTHONPATH="$root/runtime:$repo:$VLLM_DIR${PYTHONPATH:+:$PYTHONPATH}"
# The frozen run scoped chip detection to board 0. Enable the hook when needed.
if [[ ${TP8_USE_FROZEN_CHIP_HOOK:-0} == 1 ]]; then
    export PYTHONPATH="$root/runtime/configs/runtime_hook:$PYTHONPATH"
fi
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ENGINE_READY_TIMEOUT_S=36000
export OMP_NUM_THREADS=1
export HCCL_BUFFSIZE=1024
export HCCL_OP_EXPANSION_MODE=AIV
unset PROFILING_MODE
unset TORCH_DEVICE_BACKEND_AUTOLOAD
