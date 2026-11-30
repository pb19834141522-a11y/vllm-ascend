# 复现 DeepSWE v1.1 的 Baseline 与 Skip50 评测

本教程对应「动态topkV2_Test-重新校准」会话中的本地配对协议。两组使用同一台 A3 主机上的同一个 DSV4.1 Flash 1017 W4A8 服务，使用原始专家布局，保持 TP8 / EP8 / DP1、固定 DSpark7。Baseline 保留 target 每个 token 的原生 6 条路由，Skip50 使用冻结逐层阈值，只在 target decode 跳过专家。Prefill、Draft 和共享专家照常执行。

任务集是 **DeepSWE v1.1 全量 113 题**。每题每组一次有效判分，按同一任务 ID 配对。使用 Pier、Mini‑SWE‑Agent 和独立 verifier。历史已验收的冒烟题 `abs-module-cache-flags` 两组均为 reward 1，F2P 20/20、P2P 3/3。23 个测试是这一道题内部的验收，最终准确率按解出的题数计算。完整评测请以 113 题的实际判分为准。[官方 v1.1 任务清单](https://deepswe.datacurve.ai/artifacts/v1.1/tasks.json)

## 1. 允许的环境和固定版本

| 组件 | 复现版本或设置 |
| --- | --- |
| 模型和权重 | DeepSeek V4.1 Flash 1017 W4A8、原模型 DSpark、两张 INT8 Engram 表放 Host DDR |
| vLLM | `c4df37dfcc7f72ca41cd43801a468526ecf99a2b` |
| vLLM Ascend | 个人仓本分支，应用 `normal_20261111/runtime.patch` 还原已核验的运行源码 |
| DeepSWE | `datacurve-ai/deep-swe@0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea` |
| Pier | `datacurve-ai/pier@0c802fc067a425345b24d1c69411aa98acf61a1d`，套用随仓的本地补丁 |
| Agent | Mini‑SWE‑Agent `2.4.6`，LiteLLM `1.83.0`，本地 OpenAI Chat Completions |
| 模型请求 | `temperature=0`、`top_p=0.95`、`seed=0`、thinking 开启、`reasoning_effort=max`，沿用默认 repetition penalty |
| 限制 | 上下文 524,288，单轮请求 `max_tokens=262144`，Agent 500 步 / 10,800 秒，HTTP 10,800 秒、SDK 自动重试 0，独立 verifier 1,800 秒 |
| 配对调度 | 冒烟并发 1；全量每批 9 题，组内并发 3，批内 Baseline 完成并排空后再切 Skip50 |

这是本地温度 0、单次有效判分的设置。若与模型卡或公开榜单比较，先核对权重、思考档、采样、上下文、每题运行次数和评分聚合方式。[模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)

### 角色与进程

- **模型侧**在匹配的 Ascend Docker 中持有 8 个 NPU，vLLM 通过 host 网络监听 `127.0.0.1:18931`。管理客户端从宿主机使用 `/health`、`/metrics` 和内部策略 RPC。
- **评测侧**在同一台 Docker 宿主机运行 Pier、网关和评测控制器。DeepSWE 官方任务镜像是 Linux amd64，Agent 和独立 verifier 由 Pier 启动，沿用题目原生的无网络隔离。Agent 仅通过容器内 loopback relay 和只读挂载的 Unix socket 请求 Chat Completions。
- **预检**需要可连续使用的 8 个 A3 逻辑设备，也要检查 `DockerRootDir` 的剩余空间和主机内存。AArch64 宿主机须已启用并验证 amd64 的 QEMU/binfmt。历史旧 Docker 18.09 使用 Docker CLI 20.10.24 和 Compose 2.20.3，并开启 tar 拷贝兼容。新系统先用本机 `docker compose version` 和单题 verifier 验证。

## 2. 安装推理环境、准备权重和阈值

按[常规性能复现手册第 1–2 节](REPRODUCE_SLAMES_PERFORMANCE.md#1-准备宿主机和独立容器)建隔离容器，挂载自有工作目录和模型。在独立 worktree 应用 `normal_20261111/runtime.patch` 并核对 8 个文件的 SHA-256。原 DeepSWE A3-22 服务的 Python 运行源码已与这个冻结副本逐项核对。模型仍用同一份 Skip50 和模型校验资料。

对于含预装 vLLM wheel 或指向其他 checkout 的容器，先在这个隔离容器用同一解释器执行 `python3 -m pip uninstall -y vllm-ascend vllm`，再运行 `bash "$REPRO/install.sh"`。它依次安装固定的 vLLM 和当前 Ascend worktree，使用 editable、`--no-deps --no-build-isolation`，并检查 reserved-bucket ABI 1。核对 import 路径和编译产物，避免在旧扩展上运行。

从[常规手册的输入准备部分](REPRODUCE_SLAMES_PERFORMANCE.md#3-准备模型阈值和-sharegpt)执行 **GSM8K 校准输入重建**与 **90 个权重文件核验**。DeepSWE 直接读取此仓的 `thresholds/skip_50.json`，SHA-256 为 `94c373e53d4f19483353320e092c537bcbb9468768847003df0fc1428944e8f2`。本节只重建校验所需的 GSM8K 输入。下一节准备 DeepSWE 题库。

## 3. 准备评测工作区

以下命令在 Docker 宿主机执行。假设 `WORK` 同时挂载到模型容器，且上一步的 Ascend worktree 为 `$WORK/ascend-normal`。用单独的结果目录保存每轮在途任务和原始评测文件。

```bash
export WORK=/home/p00948912/slames-repro
export REPRO="$WORK/ascend-normal/repro/slames_tp8"
export EVAL="$WORK/deepswe-v11-run01"
export DEEPSWE_MODEL_PORT=18931
mkdir "$EVAL"
cp -a "$REPRO/deepswe_v11/." "$EVAL/"
cd "$EVAL"
mkdir -p upstream bootstrap/wheelhouse-x86

git clone https://github.com/datacurve-ai/deep-swe.git upstream/deep-swe
git -C upstream/deep-swe checkout --detach 0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea
git clone https://github.com/datacurve-ai/pier.git upstream/pier
git -C upstream/pier checkout --detach 0c802fc067a425345b24d1c69411aa98acf61a1d
git -C upstream/pier apply --unidiff-zero --check "$EVAL/pier.patch"
git -C upstream/pier apply --unidiff-zero "$EVAL/pier.patch"

curl -fL --retry 3 https://deepswe.datacurve.ai/artifacts/v1.1/tasks.json \
  -o upstream/deepswe_v1.1_tasks.json
printf '%s  %s\n' \
  bae967f6472943564c3fc5232fba3c8e0ac465c1be5ccf9dd4895d4ee9df6242 \
  upstream/deepswe_v1.1_tasks.json | sha256sum -c -

UV_PROJECT_ENVIRONMENT="$EVAL/.venv" uv sync --project upstream/pier --python 3.12 --frozen --no-dev
.venv/bin/pier run --help
docker version
docker compose version
```

`pier.patch` 包含历史使用的上游 `dsh-minimal` 适配和本地改动。正式 Agent 请求由 Mini-SWE-Agent 驱动。本地改动负责离线 wheels、隔离 relay、旧 Docker 文件交换和并发任务镜像构建。该补丁已包含这些适配，应用一次即可。评测侧 Python 3.12 与推理侧 Python 是各自的环境。 [DeepSWE 固定源码](https://github.com/datacurve-ai/deep-swe/tree/0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea) · [Pier 固定源码](https://github.com/datacurve-ai/pier/tree/0c802fc067a425345b24d1c69411aa98acf61a1d)

如需置顶旧版 Docker CLI，可导出 `DEEPSWE_DOCKER_BIN_DIR`，并将该目录放到宿主机 `PATH` 最前面，供独立镜像准备命令使用。把 Compose 插件安装到该 CLI 使用的 `DOCKER_CONFIG/cli-plugins`。只有已确认宿主存在旧 Docker 文件复制兼容问题时才导出 `DEEPSWE_LEGACY_DOCKER_COPY=1`。Pier 只对自有任务运行 tar 兼容复制，verifier 仍由题目的独立镜像执行。

### 预置 amd64 Agent wheels 和官方任务镜像

```bash
cd "$EVAL"
.venv/bin/python prepare_wheels.py bootstrap/wheelhouse-x86
# 若已从原机复制 wheelhouse，使用同一哈希清单验证
.venv/bin/python prepare_wheels.py bootstrap/wheelhouse-x86 --verify-only

.venv/bin/python prepare_full_images.py prepare \
  --inventory reference/ecr_images.json --state attempts/images.json \
  --task abs-module-cache-flags --task ink-grid-box-layout --count 2 --min-free-gib 35
```

镜像清单固定 113 个任务的 ECR manifest digest、image ID 和压缩大小。镜像按 digest 拉取，验收 Linux amd64、Python 3.12.12、SOABI、libc 及关键 Python 文件指纹。全量会逐批拉取核验。原 A3-22 的 35 GiB 是预留底线，单题开拉前还需容纳约 4 倍压缩大小的解包空间及 Agent/Verifier 容器开销。有条件时指定更大的 `--min-free-gib`。若旧 daemon 无法直接访问 ECR，可在自己的联网主机按同一 digest 拉取、打官方 tag 并 `docker save`，目标机 `docker load` 后用相同命令加 `--probe-only` 复查。

目标机已启用 amd64 模拟的情况下，`prepare_full_images.py` 会直接在官方任务镜像里执行只读 Python ABI 检查。若遇到 `exec format error`，由目标机管理员按机器流程检查 binfmt 和 QEMU 后重试。若 PyPI 不再提供冻结 wheel，从原归档复制同名文件并运行 `--verify-only`。维持两组同一 Agent 依赖。

## 4. 启动单一模型服务及 Unix gateway

在 Ascend 容器内继续使用第 2 节准备的 `REPRO`、`VLLM_DIR`、`MODEL_DIR`、`TP8_INPUTS`、`TP8_PYTHON` 和挂载的 `WORK`。以下设备列表按当前健康空闲资源修改。

```bash
export TP8_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export DEEPSWE_MODEL_PORT=18931
export EVAL="$WORK/deepswe-v11-run01"
set -o pipefail
bash "$EVAL/serve.sh" "$EVAL/model-service" 2>&1 | tee "$EVAL/server.log"
```

专用入口使用 524,288 上下文、max sequences 128、批 token 2048、HBM 0.85、prefix cache 关闭、`FULL_DECODE_ONLY` 和历史 Target/Draft 图档。启用异步调度、Attention overlap、Fused‑MC2 和 DeepSeek 原生 reasoning/tool parser。启动时装载 Skip50，用 RPC 切成 Baseline 作为首臂。评测客户端常规运行期间不触发 profiler。

在宿主机单独终端启动网关。以下命令在 `$EVAL` 内创建本轮认证和 Unix socket。

```bash
cd "$EVAL"
umask 077
install -d -m 700 gateway
.venv/bin/python - <<'PY'
from pathlib import Path
from secrets import token_urlsafe

path = Path("gateway/api-key")
with path.open("x") as key:
    key.write(token_urlsafe(32) + "\n")
PY

.venv/bin/python -u inference_gateway.py --unix-socket gateway/inference.sock \
  --upstream-port "$DEEPSWE_MODEL_PORT" --key-file gateway/api-key
```

用新的评测工作区规避旧 socket 和密钥。若本轮正常停止后只需重启 gateway，可继续使用该轮的 key，并确认旧进程已经退出再清理本轮的 socket。任务容器里的 API 为 `http://127.0.0.1:18932/v1`，这个端口只在容器内部。宿主模型的管理 RPC 不经由 gateway。网关只转发认证后的非流式 Chat Completions，并在客户端断连后尝试取消上游连接。

在宿主机的评测终端做 readiness 检查。先切到 Baseline 并重新捕获 Target 图，确认 8 个 worker 与 decode-only 配置。

```bash
cd "$EVAL"
export DEEPSWE_MODEL_PORT=18931
curl -fsS "http://127.0.0.1:$DEEPSWE_MODEL_PORT/health"
.venv/bin/python model/model_control.py ready-baseline --wait-seconds 3600
```

保留 `model/provenance/service_ready_baseline.json`。其 rank/PID 将作为后续独占同一服务的校验。为避免影响同一服务的延迟和路由计数，运行配对期间应暂停其他客户端请求。

## 5. 从 nop 到已判分的配对冒烟

先跑 nop，确认原任务与 verifier 镜像、挂载和补丁传输可用。历史第一题 nop 得到 reward 0，P2P 3/3、F2P 0/20。出现 reward 0 是预期的已判分结果。

```bash
cd "$EVAL"
.venv/bin/python run_smoke.py nop \
  --out attempts/nop --task abs-module-cache-flags

.venv/bin/python run_smoke.py baseline \
  --out attempts/smoke/first_baseline --task abs-module-cache-flags
.venv/bin/python run_smoke.py skip50_decode \
  --out attempts/smoke/first_skip50_decode --task abs-module-cache-flags
```

验收两组的 `rewards.json` 都含该题的 0 或 1，`failures.json` 为空，`agent/*/verifier/reward.json` 和补丁已落盘。检查 trajectory 有真实模型回复，工具调用和工具结果能往返。控制器每臂先等待上一个请求结束，切换策略、做 32-token API 预检、再清零统计。检查 `routing_summary.json`，Baseline 跳过数为 0，Skip50 的 Prefill 跳过数为 0、Decode 跳过数大于 0。历史有效配对中，平均路由专家数 Prefill 为 6.00，两组 Decode 分别为 6.00 和约 3.43。

`ink-grid-box-layout` 可作为第二道验收题。使用同样的两组命令，将输出改到 `remaining_baseline` / `remaining_skip50_decode` 并传相应 `--task`。历史曾遇到长输出触达上限以及服务外部停机，相关尝试留在日志供排查。全量命令允许使用一题已完成配对作为准入证据，单题成绩独立于全量统计。

## 6. 运行全量 113×2

当两组至少一题有效配对且路由检查通过后，在同一服务执行以下命令。按排序后的固定任务 ID 分成 9 题批次。每批每臂最多并行 3 个任务，先 Baseline、后 Skip50。运行器会等待服务空闲、核对 8 个 worker PID，并在每臂导出路由与 HTTP 服务计数。

```bash
cd "$EVAL"
.venv/bin/python -u run_full.py \
  --out attempts/full --smoke attempts/smoke \
  --validated-smoke-task abs-module-cache-flags \
  --inventory reference/ecr_images.json --image-state attempts/images.json \
  --batch-size 9 --concurrency 3 --min-free-gib 35
```

磁盘紧张时，可在开始全量时加入 `--discard-finished-agent-images`。它在每批两臂记录齐备后清理本次完成任务的 Agent 派生镜像，任务镜像、补丁和判题结果保留。进度以 `attempts/full/progress.json` 为准，`summary.json` 和 `tasks.csv` 会随进度更新。已有在跑的进程时不要再开第二个控制器；锁会拒绝重复运行。

控制器对已明确标记的基础设施失败任务有一次补跑机会，包括缺失结果或判题异常、镜像/容器失败和推理传输失败。完整 reward=0 会保留为一次有效判分。Agent 超时和上下文耗尽在正式统计计为 0；步数耗尽根据 Agent 退出状态和独立 verifier 的结果归档。若主进程中途退出，且原服务和准入记录都仍有效，可在同一目录复用原参数继续，未完成尝试保存为新的 `attempt_*_resumeN`。服务重启、版本或参数变更时用新的配对运行目录，并记录旧目录的完成度。

## 7. 判分与交付

1. **首先核对覆盖。** `progress.json` 为 `complete`，`summary.json` 的 Baseline 和 Skip50 各计分 113 道，且 `paired_scored=113`。运行中的 `resolved_over_113` 只反映当前已通过数相对总题数。若有未判分任务，列出数量和原因。
2. **报告精度。** 两组分别列出解出数 / 113，Skip50 相对 Baseline 的百分点差，并从 `tasks.csv` 汇报 Baseline 对 → Skip50 错、Baseline 错 → Skip50 对的题数。任务的独立 verifier 二值 reward 是计分来源。F2P 与 P2P 的通过数只作题内诊断。
3. **报告执行量。** 可从各臂的 `routing_summary.json`、`routing.json` 提取有效路由行数、跳过次数和 Prefill/Decode 平均路由专家数。跨批汇总时将行数、跳过数分别求和，再算 `6 - 跳过总数 / 有效行总数`，另列保留的共享专家。DSpark 可从同一臂 `metrics_before.txt` 与 `metrics_after.txt` 的服务计数差求采信率和平均接受长度。使用 Agent 耗时或模型调用耗时时同时报告工具执行、生成长度、超时/补跑和并发，便于区别轨迹变化与推理变化。
4. **保留产物。** 每题目录保存 `agent/mini-swe-agent.trajectory.json`、`verifier/reward.json`、任务产生的 `model.patch`、执行日志与 `result.json`。交付附带 `config.json`、`model_admission.json`、`tasks.csv`、`summary.json`、源码版本、阈值与任务清单哈希。原始日志和 trajectory 可能含请求、代码与认证环境，发布前按本地实验数据规则审阅。

| 故障现象 | 排查 |
| --- | --- |
| 权重加载后 HCCL 初始化或 AllGather 出错 | 核对八设备持续空闲、物理卡健康、驱动和 CANN 版本。历史曾遇到间歇占卡，连同服务日志和设备错误记录，不把启动失败记为 0 分。 |
| 容器能启动但没有第一轮模型回复 | 先查 `gateway/inference.sock`、认证、模型名和宿主模型 readiness，再检查容器内 relay 与 Unix socket 挂载权限。Agent 应仍处于无网络隔离。 |
| 一轮请求在约 600 秒失败 | 核对生效的 LiteLLM 版本和 `agent.json` 的 10,800 秒 HTTP timeout、SDK 自动重试 0，以及网关的断连取消。 |
| Verifier 没有生成 reward | 核对模型 patch 是否写出并成功传给独立 verifier，检查题目镜像 digest、amd64 仿真和 verifier 日志。先用 nop 区分判题环境故障。 |
| 已生成很长但得分仍为 0 | 查看终止原因、工具调用和 patch 是否有效，再区分达到 token/步数/时间上限与基础设施中断。 |
| 两组 Prefill 路由数有差异 | 检查是否误用了性能手册的 `phase=both` 启动命令。DeepSWE 的 `serve.sh` 明确使用 `phase=decode`。 |

历史流程保存在 `topkv2_test/slames_text_v1/experiments/deepswe_v11_20261127`。A3-21 冒烟结果与 A3-22 正式运行是各自独立的档案。A3-21 配对冒烟作为流程验收，A3-22 的正式精度按自身两臂的 113 题计算。
