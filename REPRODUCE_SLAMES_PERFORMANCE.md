# 复现 DSV4.1 SLaMES 常规版性能

DeepSWE v1.1 的多轮工具评测和独立 verifier 见 [DeepSWE 复现教程](REPRODUCE_DEEPSWE_V11.md)。

本文提供两项配对实验的完整操作。第一项用 ShareGPT 跑十波无 profiler 的端到端性能。第二项重放第 5 波，单独采集八卡纯 decode profiling。两项均使用原始专家布局、TP8 / EP8 / DP1、DSpark 固定 7 个 draft，沿用默认生成设置，客户端请求中省略 `repetition_penalty`。打开 Skip50 时，历史常规版的 `phase=both`，涵盖 prefill 和 target decode；Draft 和共享专家照常执行。

历史目标是复现同一主机、同一模型服务中的 **Baseline 对 Skip50** 差值。Baseline 也是 DSpark7，target 每层每 token 保留原生 6 条专家路由。每组逐波使用同样的提示词，两组之间保持工作进程、设备、调度和采集设置一致。

| 历史目标 | 协议和结果 |
| --- | --- |
| 2026-11-11 端到端 | 10 波 × 32 请求，每请求 2048 输出，100% 正常完成。无 profiler。[报告](repro/slames_tp8/normal_20261111/reference/END_TO_END_REPORT.md) · [逐波明细](repro/slames_tp8/normal_20261111/reference/e2e_wave_metrics.csv) |
| 2026-11-11 配对 profiling | 同一套服务配置，重放第 5 波。延迟 100 个 worker step，采 30 个 step。[报告](repro/slames_tp8/normal_20261111/reference/PHASE_OPTIMIZATION_REPORT.md) · [逐 rank 明细](repro/slames_tp8/normal_20261111/reference/profile_rank_means.csv) |
| 2026-11-27 三布局 profiling | TP8/EP8，C64/C256/C512，Skip50 仅 decode、prefix cache 关闭。复现这组实验直接使用原分支的脚本和配置。[三布局手册](REPRODUCE_SLAMES_TP8.md) |

## 1. 准备宿主机和独立容器

使用 ARM64 A3 主机，选 8 个健康、空闲的 64 GiB 逻辑设备。先在宿主机执行 `npu-smi info`、`free -h` 和 `df -h`，核对可用 HBM、主机 DDR 和落盘空间。INT8 Engram 在主机内存，压测时也应记录同机 CPU/DDR 占用。原实验使用 A3-22 的设备 8–15。新机可使用任一合适的八设备组，GPU/NPU 可见编号的顺序必须始终一致。

优先迁移原始镜像 `local/p00948912-slames-replica:20261109`，镜像 ID 为 `sha256:956195caec4d8bb5d2913f6f530c4f76a9242173a6b8a10416b5b2b5f6e23ca9`。它是本地镜像。已有镜像归档时直接 `docker load -i <archive.tar>`。有原主机访问权限时，也可以在原主机 `docker save -o <archive.tar> local/p00948912-slames-replica:20261109` 再传输。自行搭建时应核对以下依赖和 native 算子，镜像兼容性需要在目标机验收。

| 依赖 | 已实测版本 |
| --- | --- |
| Python 和系统 | Python 3.12.13，Linux aarch64 |
| Ascend | CANN 9.1.0，配套宿主驱动及 ATB ABI 1 |
| PyTorch / Ascend | `torch==2.10.0+cpu`、`torch-npu==2.10.0.post4`、`triton-ascend==3.2.2` |
| 其他 | `transformers==5.14.1`、`tokenizers==0.22.2`、`numpy==1.26.4` |
| 源码和工具链 | 固定 vLLM 提交，个人仓实验分支，Rust/Cargo、C/C++、CMake，以及 Catlass 子模块 |

以下是宿主机上的容器启动示例。将宿主的工作目录、模型目录和数据目录换成实际路径。模型目录若包含软链接，需使目标文件在容器内可见，或在迁移模型目录时复制实际文件。挂载路径示例均位于自有工作区。

```bash
export WORK=/home/p00948912/slames-repro
export WEIGHTS_HOST=/home/p00948912/models/dsv41-1017-runtime
export DATA_HOST=/home/p00948912/datasets
export IMAGE=local/p00948912-slames-replica:20261109
export CONTAINER=p00948912-slames-repro-normal
mkdir -p "$WORK"
test -f "$WEIGHTS_HOST/config.json"
test -f "$DATA_HOST/ShareGPT_V3_unfiltered_cleaned_split.json"

docker run -d --name "$CONTAINER" --network host --ipc host --privileged \
  --entrypoint /bin/bash \
  -v "$WORK:$WORK" \
  -v "$WEIGHTS_HOST:/models/dsv41-1017-runtime:ro" \
  -v "$DATA_HOST:/data:ro" \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -e "WORK=$WORK" -w "$WORK" "$IMAGE" -lc 'exec sleep infinity'
docker exec -it "$CONTAINER" bash
```

若模型的软链接指向 `/home/models`，给容器加上 `-v /home/models:/home/models:ro` 或将权重整理成自包含目录。历史模型为 **DeepSeek V4.1 Flash 1017 W4A8**，运行目录含 DSpark 权重、合并后的两张 INT8 Engram 表以及对应 scale。两组都用同一个运行目录。

## 2. 准备两套可编辑源码

在新容器内操作。使用同一个 Python 解释器来安装、启动和跑客户端。以下假定从宿主机进入容器后保留了上节的 `WORK`。

```bash
cd "$WORK"
git clone -b repro/dsv41-tp8-slames-skip50 \
  https://github.com/pb19834141522-a11y/vllm-ascend.git
git clone https://github.com/vllm-project/vllm.git
git -C "$WORK/vllm" checkout --detach c4df37dfcc7f72ca41cd43801a468526ecf99a2b
export VLLM_DIR="$WORK/vllm"

# 在独立 worktree 还原 11 月 11 日当时的 8 个运行源文件
git -C "$WORK/vllm-ascend" worktree add --detach "$WORK/ascend-normal" HEAD
cd "$WORK/ascend-normal"
export REPRO="$PWD/repro/slames_tp8"
export NORMAL="$REPRO/normal_20261111"
git apply --unidiff-zero --check "$NORMAL/runtime.patch"
git apply --unidiff-zero "$NORMAL/runtime.patch"
sha256sum -c "$NORMAL/runtime.sha256"
```

这个补丁由历史运行快照生成。三布局采集时加入了静态专家分布和逐专家的原生计数等变更，因此常规版使用独立 worktree 来还原当时的执行路径。vLLM 源码已经与固定提交核对一致。配置读取和权重校验沿用本分支的可迁移实现，允许模型换目录。若另外一位 agent 已经改过这八个文件，应从仓库分支建新的独立 worktree 完成复现。

### 检查已有安装并重新安装

先执行以下检查。如果 `pip show` 已指向预装 wheel 或其他源码 checkout，在新容器里先卸载这两个包，然后按顺序安装。若容器没有任何旧安装，直接执行安装脚本即可。

```bash
export TP8_PYTHON="$(command -v python3)"
"$TP8_PYTHON" --version
"$TP8_PYTHON" -m pip --version
"$TP8_PYTHON" -m pip show vllm vllm-ascend torch torch-npu triton-ascend

# 只在本节为实验创建的隔离容器内，清理旧 vLLM 发行包
"$TP8_PYTHON" -m pip uninstall -y vllm-ascend vllm

unset PYTHONPATH
bash "$REPRO/install.sh" 2>&1 | tee "$WORK/install-normal.log"
```

用 Bash 的 `set -o pipefail` 运行含 `tee` 的命令，可让编译错误直接返回非零。安装脚本先检查 vLLM 提交，进入 vLLM 源码执行 `VLLM_TARGET_DEVICE=empty VLLM_REQUIRE_RUST_FRONTEND=1 python3 -m pip install -v -e . --no-deps --no-build-isolation`。接着初始化 Ascend 的 Catlass 子模块，在 Ascend worktree 里执行 `COMPILE_CUSTOM_KERNELS=1 python3 -m pip install -v -e . --no-deps --no-build-isolation`，最后检查 fused route ABI 为 1。若基础镜像缺少编译依赖，用对应镜像版本的依赖修复后再装，保留 `--no-deps --no-build-isolation`。

两个版本都需要核对实际 import 路径。运行脚本中的 `PYTHONPATH` 会指向所选 checkout，因此除了确认 editable 安装，还要确认 C++ 扩展来自同一 Ascend 源码目录。

```bash
source "$REPRO/scripts/model_environment.sh"
"$TP8_PYTHON" - <<'PY'
import torch
import torch_npu
import vllm
import vllm_ascend
from vllm_ascend import utils

for module in (vllm, vllm_ascend, torch, torch_npu):
    print(module.__name__, getattr(module, "__version__", "?"), module.__file__)
assert utils.enable_custom_op()
import vllm_ascend.vllm_ascend_C as native
print(native.__file__)
assert torch.ops._C_ascend.spec_k_fused_route_abi_version() == 1
PY
```

原 11 月 11 日与三布局复现使用的 Ascend 扩展、CANN 自定义算子及 vLLM Rust 二进制的文件指纹一致。追求二进制一致时，可从原冻结运行副本拷回编译产物，文件清单和校验值见[三布局手册的环境部分](REPRODUCE_SLAMES_TP8.md#1-准备环境)。自行编译后使用的产物也要留 SHA-256；如出现 ABI 缺失、启动时找不到符号或加载到了镜像里的旧扩展，优先检查真实 import 路径和编译产物，勿用旧库继续采集。

## 3. 准备模型、阈值和 ShareGPT

`skip_50.json` 随仓库提供。校准集来自 GSM8K 训练集固定切分，这里只重建校验所需的输入。线上压测使用 **ShareGPT_V3_unfiltered_cleaned_split.json**，从原始文件按历史索引重建 **320 条正式请求和 32 条独立预热请求**。客户端直接走 `/v1/completions`，使用原始首轮文本，不额外套 chat template。不要重新抽题，因为历史收益会随提示词、投机接受长度和输出变化。

```bash
export MODEL_DIR=/models/dsv41-1017-runtime
export SHAREGPT_JSON=/data/ShareGPT_V3_unfiltered_cleaned_split.json
export TP8_INPUTS="$WORK/inputs"
export PROMPTS="$TP8_INPUTS/sharegpt_normal"
mkdir -p "$TP8_INPUTS"

printf '%s  %s\n' \
  35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4 \
  "$SHAREGPT_JSON" | sha256sum -c -
curl -fL --retry 3 \
  https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl \
  -o "$TP8_INPUTS/gsm8k_train.jsonl"

export PYTHONPATH="$REPRO/runtime${PYTHONPATH:+:$PYTHONPATH}"
"$TP8_PYTHON" "$REPRO/scripts/prepare_inputs.py" calibration \
  "$TP8_INPUTS/gsm8k_train.jsonl" "$MODEL_DIR" "$VLLM_DIR" "$TP8_INPUTS"
"$TP8_PYTHON" "$REPRO/scripts/prepare_inputs.py" weights \
  "$MODEL_DIR" "$TP8_INPUTS/verified_weights.json"
"$TP8_PYTHON" "$NORMAL/prepare_sharegpt.py" "$SHAREGPT_JSON" "$PROMPTS"
```

权重核验读取 90 个文件，共约 525.65 GB。请在服务所在容器运行核验，权重内容或目录改变后重新核验。校准数据已存在时可以复用通过哈希校验的文件，无需重新生成。

| 冻结输入 | SHA-256 |
| --- | --- |
| GSM8K train.jsonl | `17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465` |
| Skip50 JSON | `94c373e53d4f19483353320e092c537bcbb9468768847003df0fc1428944e8f2` |
| 320 条 `sample_manifest.json` | `bbc382d82524ea0081fbeae818ce9dd05fd696856b355325e8710706cf3ce877` |
| 32 条 `warmup_prompts.json` | `192950008a950e182596033ff2435042ba3ab8975578ba2e74b14e301215db84` |

如果数据目录还没有原文件，在宿主机下载对应的固定 revision，再按上表同样校验。目标目录需要可写。

```bash
curl -fL --retry 3 \
  https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/192ab2185289094fc556ec8ce5ce1e8e587154ca/ShareGPT_V3_unfiltered_cleaned_split.json \
  -o "$DATA_HOST/ShareGPT_V3_unfiltered_cleaned_split.json"
```

Git 中的 [提示词索引](repro/slames_tp8/normal_20261111/reference/frozen_prompts.json)保存原始行号、顺序、长度和哈希。重建脚本会重新校验 352 条提示词，并确认两个 JSON 与历史文件逐字节一致。输出根目录里含请求文本，请按本单位流程保存原始记录。

## 4. 启动常规版服务

相同的 server 进程可以先跑无 profiler 的正式性能，再跑独立 profiling。启动时准备 profiler 配置，只有在采集客户端发出 `/start_profile` 后才会采集。运行时 RPC 切换先等请求排空，再切 active 状态并重新捕获 Target 图。Draft 图和 8 个 worker PID 保持一致。

在服务终端执行

```bash
export TP8_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PORT=18911
export RUN="$WORK/results/normal-01"
export SERVICE="$RUN/service"
mkdir -p "$RUN"
# 若原镜像的 Triton 全局 npu-smi 查询卡住且板 0 芯片正常
# export TP8_USE_FROZEN_CHIP_HOOK=1
set -o pipefail
bash "$NORMAL/serve.sh" "$SERVICE" "$PORT" 2>&1 | tee "$RUN/server.log"
```

在新容器终端检查 `curl -fsS "http://127.0.0.1:$PORT/health"`。服务可能先加载 Engram、编译自定义算子并捕获图。记录 `server.log` 和 `$SERVICE/launch.args`。主要参数如下。

| 参数 | 常规版 |
| --- | --- |
| TP / EP / DP | 8 / 8 / 1 |
| 最大上下文 / 最大序列数 | 8192 / 128 |
| 最大批 token / 最大调度 token | 2048 / 2048 |
| 显存利用率 / block size / server seed | 0.85 / 128 / 0 |
| Graph 模式 | `FULL_DECODE_ONLY` |
| Graph capture sizes | `224,256,448,512,672,768,896,1024` |
| C32 图实际输入 | Target 256 行，Draft 224 行 |
| DSpark | 7 drafts，关闭自适应验证，`enforce_eager=false` |
| Prefix cache | 开启，每次 warmup 或测量前通过 `/reset_prefix_cache` 清空 |
| 运行选项 | 异步调度、Attention overlap、Fused‑MC2=1、CPU binding、FlashComm1、Engram CPU offload |
| 两组策略 | 同阈值加载，Baseline active=false，Skip50 active=true 且 `phase=both`。保持 Spec‑K 关闭 |

## 5. 十波无 profiler 端到端

同一隔离服务内先跑 Baseline，再跑 Skip50。每组预热 32 个独立请求、每个 256 输出。正式 10 波，每波 32 条同时开始，整波结束后才发下一波。每条请求 2048 输出，`ignore_eos=true`，`temperature=0`，客户端 seed 42，`min_tokens` 为默认 0。原始客户端使用 `vllm bench serve` 的 Python 入口注入固定清单，并通过 SSE 中的返回 token ID 记录实际 token 数，不对生成文本重新分词。

在宿主机另开终端启动资源记录。以下 `RUN`、`WORK`、`CONTAINER` 和设备号须和服务终端相同；宿主机通过共享挂载看到客户端状态。历史资源验收包含每波至少一次有效采样、所选设备没有外部 PID。采集结束后 watcher 根据状态文件自行退出。

```bash
python3 "$WORK/ascend-normal/repro/slames_tp8/normal_20261111/watch_resources.py" \
  --output "$RUN/e2e" --container "$CONTAINER" --devices 0,1,2,3,4,5,6,7
```

回到容器的客户端终端，使用与服务一致的 `WORK`、`TP8_PYTHON`、`VLLM_DIR`、`NORMAL`、`REPRO`、`TP8_INPUTS`、`MODEL_DIR`、`SHAREGPT_JSON`、`PROMPTS`、`RUN` 和 `PORT`。如果开了新 shell，先重新导出这些变量并 source 环境脚本。

```bash
source "$REPRO/scripts/model_environment.sh"
ulimit -n 8192
set -o pipefail
"$TP8_PYTHON" "$NORMAL/collect.py" --end-to-end \
  --output "$RUN/e2e" --port "$PORT" --inputs "$PROMPTS" \
  --model-dir "$MODEL_DIR" --dataset "$SHAREGPT_JSON" 2>&1 | tee "$RUN/e2e.log"

"$TP8_PYTHON" "$NORMAL/summarize_e2e.py" --output "$RUN/e2e"
```

原始文件按 `disabled/wave_01…10` 和 `skip50/wave_01…10` 分组。保留每波 `result.json`、真实 SSE 时间戳、路由统计、metrics 前后快照、提示词哈希、`resource_history.jsonl`。汇总写入 `e2e/analysis/`，包含均值、样本标准差和样本方差，并输出逐波 CSV。

- **整波输出吞吐** = 当波实际输出 token / benchmark 波次耗时。每组总输出应为 655,360 token。另列总 token / 各波时长之和。
- **请求 TPOT** 来自 benchmark 的单请求指标。**平台 TPOT** 从 32 条请求均观察到首 token 开始，到第一条请求末 token 之前。只用完整落在窗口内的相邻 SSE 到达间隔，计算 `间隔时长总和 / 对应实际返回 token 总数`。
- **平台吞吐** = 平台窗口内实际收到的 token / 平台时长。每波核对 `平台 TPOT × 该波同窗口平均返回长度 = SSE 平均间隔`，之后再对 10 波等权平均。
- **整波采信率** = 服务计数增量 `accepted / drafted_tokens`。**整波接受长度** = `1 + accepted / drafts`，含一个 target/bonus token。它的统计窗覆盖整波请求，平台返回长度和硬件周期各有独立时间窗。
- **平均路由专家数** = `6 - 跳过路由数 / 有效路由行数`。每波单独算，并列出 prefill/decode。共享专家单列为 1。关闭策略时，如果没有路由统计则按配置记录为 6。

### 历史参考值

下表取 10 波等权平均，± 为波间样本标准差。新机器先核对路径和口径，再对照性能量级、配对收益和波间波动。

| 指标 | Baseline | Skip50 | 变化 |
| --- | ---: | ---: | ---: |
| 整波输出吞吐，token/s | 1189.82 ± 166.39 | 1460.67 ± 224.57 | +22.76% |
| 平台期输出吞吐，token/s | 2028.52 ± 137.91 | 2565.83 ± 163.91 | +26.49% |
| 请求 TPOT，ms/token | 15.8583 ± 0.8847 | 12.6659 ± 0.7821 | −20.13% |
| 平台 TPOT，ms/token | 15.7803 ± 1.0672 | 12.4643 ± 0.8000 | −21.01% |
| 平台平均返回长度，含 bonus | 4.4808 ± 0.2950 | 5.2906 ± 0.3227 | +18.07% |
| 平台周期估算，ms | 70.4257 ± 0.2462 | 65.7120 ± 0.4720 | −6.69% |
| 整波 DSpark 采信率 | 47.79% ± 3.62 pp | 59.55% ± 4.38 pp | +11.76 pp |
| 整波平均接受长度，含 bonus | 4.3453 ± 0.2536 | 5.1687 ± 0.3064 | +18.95% |
| Decode 平均路由专家 | 6.0000 ± 0 | 3.3506 ± 0.0207 | −44.16% |

历史总 token / 总波次时间的吞吐是 1162.63 → 1426.25 token/s（+22.67%）。历史 Baseline 的 TTFT 第 6 波出现共同延迟，全部 10 波保留。两组同时去掉第 6 波的敏感性分析中，TTFT 为 687.80 → 715.28 ms。完整 TTFT 和逐波方差见[原始端到端报告](repro/slames_tp8/normal_20261111/reference/END_TO_END_REPORT.md)。

## 6. 独立采集第 5 波 profiling

继续用同一服务，确认性能客户端已结束且请求排空。给 profiling 单独输出目录，可以同样开宿主资源记录，把输出改为 `$RUN/profile`。客户端重新走 Baseline、Skip50 两组，在每组先做 32 条 × 256 token 预热，然后重放固定第 5 波的 32 条 × 2048 token。该轮由客户端自动发 `/start_profile` 和 `/stop_profile`。

```bash
"$TP8_PYTHON" "$NORMAL/collect.py" \
  --output "$RUN/profile" --port "$PORT" --inputs "$PROMPTS" \
  --model-dir "$MODEL_DIR" --dataset "$SHAREGPT_JSON" \
  --profile-raw "$SERVICE/profile_raw" 2>&1 | tee "$RUN/profile.log"
```

Torch‑NPU profiler 设置为 `delay_iterations=100`、`max_iterations=30`、record shapes 开启、stack 关闭、ignore frontend。历史 trace 记录了 CPU 与 NPU 活动，profiler level 为 Level1，AIC 指标为 PIPE_UTILIZATION。等待单位是 worker step。如果达到 100 个 step 时已经进入长尾，应按失败保留样本和日志，重新确认满 C32 的时间窗。历史两组都是纯 decode。每组应有 8 份 `*_ascend_pt`，脚本分别存入 `profile/profiles/disabled` 和 `profile/profiles/skip50`。保留这些原始目录以便后续用同版本导出。

在相同 CANN / torch-npu 环境离线执行

```bash
source "$REPRO/scripts/model_environment.sh"
"$TP8_PYTHON" "$NORMAL/analyze_profiles.py" --output "$RUN/profile"
```

已有 `ascend_pytorch_profiler_*.db` 和 `kernel_details.csv` 时，传 `--already-exported` 可只运行统计。输出为 `$RUN/profile/analysis/restored_profile_comparison.json`。用 MindStudio Insight 时先打开 rank 0 的 `ASCEND_PROFILER_OUTPUT/trace_view.json`（当 text 导出生成时），展开 **Ascend Hardware**。复算使用同 rank 的设备 DB 和 `kernel_details.csv`，其余 rank 也都要保留。设备时间以本卡时间戳计算。历史脚本根据 `TASK.modelId`、`MODEL_EXECUTE` 和融合 FFN 的数量定位 NPU 图及主流，切组后 stream ID 可能变化。

验收时检查 30 个完整 Target 图步、每 rank 29 个相邻 Target 起点周期，两个组各 8 个 rank。每步 Target 的 `DispatchFFNCombineW4A8` 为 40 次，Draft 为 3 次。Skip50 的 `_slames_route` 在 Target 图内，每步 40 次；Baseline 为 0。历史同样核验了 Target/Draft DynamicQuant 为 132/12 次、`_bias_kernel` 为 0，这些能帮助定位配置或图路径意外变化。

| 设备时间，ms/周期 | Baseline | Skip50 | 差值 |
| --- | ---: | ---: | ---: |
| 完整 Target-to-Target | 71.2450 | 66.9364 | −4.3086 |
| Target 图 | 58.8776 | 54.4507 | −4.4269 |
| Target 图外，含 Draft | 12.3674 | 12.4857 | +0.1183 |
| Draft 图 | 6.5457 | 6.5522 | +0.0065 |
| 两图之外 | 5.8217 | 5.9335 | +0.1118 |
| Target 融合 FFN 累计 | 24.2733 | 18.6080 | −5.6653 |
| Target 内筛选 `_slames_route` | 0 | 1.0342 | +1.0342 |

完整周期 = Target 图 + Draft 图 + 两图之外。FFN 与筛选均为 Target 图内子项。统计先在每 rank 的 29 个周期求均值，再对 8 个 rank 等权平均。图外包含原有准备、拷贝、采样和运行间隙。这组设备测量包含 profiler 开销，建议和无 profiler 的平台周期分别报告。FFN 累计降幅约 **23.34%**，完整硬件周期约缩短 **6.05%**。这两个百分比的分母不同。

## 7. 最终交付和故障定位

收尾时将时钟、设备号、镜像 ID、两个源码提交、历史补丁校验、native 算子版本、阈值哈希、模型清单哈希以及数据清单哈希一并保留。向用户提交两张表、逐波 CSV、逐 rank/逐周期 JSON、两组至少 rank 0 的 trace 路径，以及失败或降级项。测试结束后可在自有终端 Ctrl-C 退出该服务，待 profiler 刷盘和日志保存结束后再关闭本次容器。

| 现象 | 检查项 |
| --- | --- |
| import 到了旧包或找不到 SamplingParams | 检查同一 Python 的 `pip --version`、editable 路径、`PYTHONPATH` 和 `vllm.__file__`。使用独立容器按第 2 节重装。 |
| 缺 fused route ABI 或加载 native op 失败 | 检查 CANN、torch-npu、Ascend 扩展和整套 `_cann_ops_custom` 的来源。核验 ABI 1。 |
| 负载不足、OOM 或发生 preemption | 记录卡上 PID、可用 HBM、主机内存、最大序列数和调度槽数。发生调整时用新 run ID 在同一新配置下重跑两组，并单列与历史配置的差异。 |
| 图耗时变化大或看不到 `MODEL_EXECUTE` | 检查形状是否达 Target 256 / Draft 224，捕获模式、shape、运行时算子、Target 40/Draft 3 次融合 FFN 和图外活动均要同时确认。 |
| 20 波的结果只有部分请求成功 | 核对每波 32 条及每条 2048 真实返回 token、两组同编号 prompt hash、prefix reset 和服务 worker PID。修复后重新生成独立的配对结果。 |
| 首尾不能凑出 29 个完整硬件周期 | 看 worker 是否完整采到 30 次回放、是否进入请求长尾、profiler 是否已刷盘。先保留原始 trace，按完整配对重新采集。 |

原始档案入口供有源环境权限的 agent 回查。十波数据在 `topkv2_test/slames_text_v1/runs/slames_phase_e2e_20261111/a322_01`，最终配对采集在 `topkv2_test/slames_text_v1/runs/slames_restored_config_20261111/a322_phasecpu_safe_01`。本手册的参考值均取这两个 run，逐波和逐 rank 的参考表已经随仓发布。
