# A3 上的 DeepSeek-V4.1-Flash W4A8 Decode 对照测试

## 交给执行测试的 Codex

请在同一台 A3、同一组 8 张空闲逻辑卡上，对同一份 DeepSeek-V4.1-Flash-1017 W4A8 运行权重做一次配对测试。以这个目录所在的 Git 提交为准。保留原始日志、所有失败、两组原始 profiler、比较结果和中文报告。先确认正确性，再解释速度。遇到问题请记录首个错误、失败阶段和具体修复，两组对照保持一致。不要改写模型文件、接管其他服务或跨机器拼接结果。

要回答三个问题。

1. 预先整理专家权重能否缩短稳定 Decode 周期，收益从哪档并发开始出现，低并发是否回退？
2. 同一批请求下，Target 的 `DispatchFFNCombineW4A8` 墙钟、AIC MTE1、MTE2、MAC 分别变化多少？变化有多少传到了整步？
3. 收益与真实专家收行分布、首块和追加块有何关系？有热专家本身不能证明整步会变快。

### 改动和边界

GMM1 处理 Gate 和 Up，从 5120 投影到两份 2304。GMM2 将 2304 投影回 5120。第一版优化在加载时整理 INT4 权重，避免运行时在 L1 到 L0B 路径转置。第二版把 GMM1 和 GMM2 的每 256 个输出列各自排成一个连续面板，改变同一列块内相邻 K 段的读地址，减少小负载下的 MTE2 回退风险。详见[融合算子布局说明](../../csrc/mc2/dispatch_ffn_combine_w4_a8/README.md)。

| 组 | `enable_w4a8_weight_prepack` | 每卡 Gate/Up 的 INT32 视图 | 每卡 Down 的 INT32 视图 |
|---|---|---|---|
| stock | false | [48,5120,576] | [48,2304,640] |
| panel | true | [48,18,256,640] | [48,20,256,288] |

只比较原布局和第二版。两组共用包含新算子的同一镜像，`enable_fused_mc2=1`。加载时选择布局，重启进程切组。开关会影响 Target 的 Prefill 和 Decode，计时窗口仅取 Decode。保留原始路由和缩放，关闭专家跳过，Draft 不预排。保持内核原有 L2 策略。不要切换 MegaMoE、动态 EPLB、专家卸载、LoRA。Engram 的 CPU 卸载保持启用。

### 工作量和图尺寸

- 单机 TP8 / EP8 / DP1，40 层，每层 384 个路由专家，每卡 48 个，Top-6，不计共享专家。DSpark 固定 7 个候选，关闭自适应验证。每轮每请求 Target 验证 8 个位置，最终提交长度随接受情况变动。
- 使用离线 vLLM 批量生成，一次提交 C 条不同的文本请求。默认固定输出 1536 token，忽略 EOS，temperature=0，采样 seed=42，引擎 seed=0。四档各取同一池的前 C 条。关闭跨请求前缀缓存。4 条短探针单独输出 32 token。
- `max_model_len=8192`，`max_num_seqs=512`，`max_num_batched_tokens=8192`，`max_num_scheduled_tokens=5120`，block size 128，显存比例 0.90。`FULL_DECODE_ONLY`，异步调度。两组均用脚本内的同一组参数。

| 全服务 C | 每轮 Target 行数 | Draft 图行数 | 每层路由总数 | 平均每专家行数 |
|---:|---:|---:|---:|---:|
| 128 | 1024 | 896 | 6144 | 16 |
| 256 | 2048 | 1792 | 12288 | 32 |
| 384 | 3072 | 2688 | 18432 | 48 |
| 512 | 4096 | 3584 | 24576 | 64 |

## 1. 准备源码、设备、数据

宿主机用 Bash。`WORK` 指向本次新建的工作目录，`MODEL` 指向可运行的模型根目录，`POOL` 指向交接包中的 `sharegpt512.jsonl`，`PREFIX` 用个人容器名前缀。先按本机约定设置这四个变量。确保空间足够保存镜像、编译缓存和 64 个 rank 级 profiler 目录。每次启动前查占用、健康和 HBM，记录实际物理 ID，检查机器有足够宿主内存承载 Engram。仅使用已获授权且空闲的资源。

```bash
set -eo pipefail
: "${WORK:?set WORK}" "${MODEL:?set MODEL}" "${POOL:?set POOL}" "${PREFIX:?set PREFIX}"
mkdir -p "$WORK"
WORK=$(realpath "$WORK")
MODEL=$(realpath "$MODEL")
POOL=$(realpath "$POOL")
cd "$WORK"
npu-smi info | tee npu-before.txt
df -h "$WORK"
free -h
git clone --branch perf/a3-w4a8-prepack-l0b https://github.com/pb19834141522-a11y/vllm-ascend.git src
cd src
if [ -n "${PIN:-}" ]; then git checkout --detach "$PIN"; fi
git submodule update --init --recursive
git rev-parse HEAD | tee "$WORK/commit.txt"
git status --porcelain
VLLM_COMMIT=$(cat .github/vllm-main-verified.commit)
printf '%s\n' "$VLLM_COMMIT" | tee "$WORK/vllm-commit.txt"
sha256sum "$POOL" "$MODEL"/{config.json,tokenizer.json,model.safetensors.index.json} | tee "$WORK/input.sha256"
python3 - "$MODEL" <<'PY'
from pathlib import Path
import sys, json
p = Path(sys.argv[1])
files = sorted(set(json.loads((p/'model.safetensors.index.json').read_text())['weight_map'].values()))
bad = [f for f in files if not (p/f).is_file() or not (p/f).stat().st_size]
assert files and not bad, bad
print(len(files), 'nonempty indexed files')
PY
```

本轮的池文件 SHA256 为 `73b0158fb5ad04b15bd088777a8836a1aa22624c774dd6205627f73ff44470a9`，独立传递。原始完整 ShareGPT 池也可用，脚本只选择 `split=measurement`、`wave=1`、`index_in_wave=0..511`，检查每条 `prompt` 的 UTF-8 SHA256 与 `prompt_sha256` 一致，并检查去重。`prompt` 是直接送 tokenizer 的完整文本，不额外套聊天模板。替换数据后要标注新实验。确认运行权重包含 DSpark 和现成 INT8 Engram，校验可信模型清单及所有软链接。缺模型、缺数据或路径无法解析时不要生成替代结果。

## 2. 构建配套的 Docker 和算子

使用本提交的 `Dockerfile.a3` 和已验证的上游 vLLM 提交。该 Dockerfile 针对 A3，默认 `SOC_VERSION=ascend910_9391`，请核对目标设备。若使用内部镜像，需要重新构建同一提交的 Python 包、torch 扩展、CANN OPP 和 tiling，记录镜像 ID、驱动、固件、CANN、torch、torch_npu 和 vLLM 版本。旧镜像的 profiler、模型和 worker 接口可能不兼容。

```bash
IMAGE="$PREFIX-w4a8:$(git rev-parse --short HEAD)"
docker build -f Dockerfile.a3 --build-arg VLLM_COMMIT="$VLLM_COMMIT" \
  --build-arg COMPILE_CUSTOM_KERNELS=1 --build-arg MAX_JOBS=16 \
  --build-arg CARGO_BUILD_JOBS=16 -t "$IMAGE" . 2>&1 | tee "$WORK/build.log"
docker image inspect "$IMAGE" --format '{{.Id}}' | tee "$WORK/image.txt"
```

用本站已有的 Ascend Docker 启动方式，映射同一组卡、驱动、`npu-smi`、共享内存、模型和输入文件。以下示例适用于已配置 Ascend Docker Runtime 的宿主机。`CARDS` 填刚核验的八个逻辑设备号。若运行时已把选中设备重新编号，不要再按宿主 ID 二次筛选。对指向其他目录的模型软链接，在 `docker run` 增加相同绝对路径的只读挂载。不要把未编译的宿主源码覆盖到镜像安装目录。

```bash
: "${CARDS:?set CARDS to 8 free device IDs}"
npu-smi info
docker run -it --name "$PREFIX-w4a8-decode" --ipc=host --network=host \
  --runtime=ascend -e ASCEND_VISIBLE_DEVICES="$CARDS" \
  -v "$WORK:/work" -v "$MODEL:/weights:ro" -v "$POOL:/pool.jsonl:ro" \
  --entrypoint /bin/bash "$IMAGE"
```

## 3. 容器内预检

容器内执行下列命令。确认 `vllm_ascend.__file__` 指向本次构建路径。旧的 `vllm_ascend_C` 或 `libcust_opapi.so` 可能被 `LD_LIBRARY_PATH` 抢先加载。请保留实际路径和下列输出。

```bash
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1
export REPO=/vllm-workspace/vllm-ascend BENCH=/vllm-workspace/vllm-ascend/benchmarks/w4a8_decode
export MODEL=/weights POOL=/pool.jsonl OUT=/work/results-$(date +%Y%m%d_%H%M%S)
mkdir -p "$OUT"
cd "$OUT"
export PYTHONPATH="$BENCH${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ENGINE_READY_TIMEOUT_S=36000 VLLM_DISABLE_COMPILE_CACHE=1
export HCCL_BUFFSIZE=1024 HCCL_OP_EXPANSION_MODE=AIV OMP_NUM_THREADS=1
unset TORCH_DEVICE_BACKEND_AUTOLOAD PROFILING_MODE
python3 -m pip freeze > packages.txt
python3 - <<'PY' | tee preflight.log
import torch, torch_npu, vllm, vllm_ascend
from vllm_ascend.utils import bootstrap_custom_op_env
bootstrap_custom_op_env(include_vendor_lib=True)
import vllm_ascend.vllm_ascend_C
import decode_worker
print(vllm.__version__, torch.__version__, torch_npu.__version__)
print(vllm_ascend.__file__, vllm_ascend.vllm_ascend_C.__file__)
schema = str(torch.ops._C_ascend.dispatch_ffn_combine.default._schema)
print(schema)
assert 'prepacked_w4a8' in schema
assert torch.npu.device_count() == 8
PY
find "$REPO/vllm_ascend" -name 'libcust_opapi.so' -exec sha256sum {} + | tee op.sha256
find "$REPO/vllm_ascend" -name 'libcust_opapi.so' -exec nm -D {} \; | grep aclnnDispatchFFNCombineW4A8V2
for arm in stock panel; do
  python3 "$BENCH/run.py" --model "$MODEL" --pool "$POOL" --layout "$arm" \
    --out "$OUT/$arm" --repeat 3 > "$OUT/$arm.plan.json"
done
diff -u stock.plan.json panel.plan.json || test "$?" -eq 1
```

`diff` 应仅有布局开关一项不同。没有 `--execute` 时只检查模型配置文件存在、池文件和参数，不加载模型。先在配套测试环境做回归，尤其是新编译的算子。EP2 使用两张授权的空闲卡，按运行时映射选择，结束后恢复原八卡可见性。测试依赖按仓库的测试镜像或 CI 安装。

```bash
(
  cd "$REPO"
  python3 -m pytest -q tests/ut/quantization/methods/w4a8/test_w4a8.py \
    tests/ut/config/test_ascend_config.py -k 'panel_load or weight_prepack or TestAscendW4A8DynamicFusedMoEMethod'
  python3 -m pytest -q tests/e2e/nightly/single_node/ops/multicard_ops_a3/test_dispatch_ffn_combine_w4a8.py
) 2>&1 | tee "$OUT/tests.log"
```

确认 EP2 测试实际执行，输出和收行计数与原布局一致。若硬件标记导致跳过，明确记录。EP2 只验证算子，无法替代下面的整模型测试。

## 4. 配对运行

两次独立进程串行执行。每组只加载一次，先跑全部无 profiler 的计时，再跑四档 profiler。运行期间监控宿主 `npu-smi info`，有其他进程争用的窗口单列，释放后重新配对。每组会产生 12 个计时批次和 4 个 profiler 批次。用 `--repeat 1` 可试跑全流程，正式数据另开新目录。

```bash
run_layout() {
  local arm="$1"
  test ! -e "$OUT/$arm" || return 1
  export VLLM_CACHE_ROOT="$OUT/cache-$arm/vllm"
  export TORCHINDUCTOR_CACHE_DIR="$OUT/cache-$arm/inductor"
  export ASCEND_CACHE_PATH="$OUT/cache-$arm/ascend"
  export ASCEND_PROCESS_LOG_PATH="$OUT/logs-$arm"
  npu-smi info | tee "$OUT/$arm.devices"
  python3 -u "$BENCH/run.py" --model "$MODEL" --pool "$POOL" --layout "$arm" \
    --out "$OUT/$arm" --repeat 3 --execute 2>&1 | tee "$OUT/$arm.log"
}
run_layout stock
# 确认原进程已退出，八张卡已释放，核查设备和磁盘后再启动下一组。
run_layout panel
python3 "$BENCH/compare.py" "$OUT" > "$OUT/comparison.json"
```

### 窗口验收

- 在连续稳定的 Decode 区间先跳过 100 个调度周期，随后采集 30 步。每步请求集合相同，恰好 C 条，每请求 8 个 Target 位置和 7 个 draft 候选，无新请求、结束、抢占和未完成的 Prompt。最大每轮提交 8 个 token，1536 个输出 token 约需要至少 192 轮。早到的请求可能在最后一条 Prompt 入场前已生成多轮。试跑 1152 时 C384 在预热后仅剩 26 步，因此增加输出长度留出余量。长短 Prompt 分布和抢占仍可能缩短稳定区间。
- 每步验证实际调用顺序和图描述符，必须恰有 Target `8C` 和 Draft `7C` 两个 FULL 图。使用下一次执行入口封闭最后一个周期。8 个 rank 的窗口逐步一致才接收。Worker 在加载后验证全部 40 层以及权重视图，profile 窗口按层保留原生专家计数缓冲区。计时窗口不复制计数。
- `stock/manifest.json` 和 `panel/manifest.json` 除布局外必须一致。`probe.json` 及正式批次每个输出 token ID 均比较。出现差异时比较同布局重复生成、首次分叉位置、图尺寸、路由和 DSpark 轨迹，保留失败样本。不要将不同输出的耗时差直接归为布局收益。
- `time0/c128/rank0/window.json` 示范每个窗口的元数据。`cycle_ms` 是同 rank 两个相邻 worker 执行入口的 NPU Event 时间，覆盖图回放及其间的调度间隙。逐 rank 先对 30 步取均值，8 个 rank 取中位数，3 次重复再取中位数。`cycle_variance_ms2` 为三次重复的总体方差。保留所有 rank 值，单看最快 rank 会低估拖尾。
- `wave_tokens_per_sec` 为整波输出数除以离线生成总墙钟，包含 Prefill、尾部和调度。`wave_acceptance` 为累计 accepted / proposed 增量之比，缺失记为 N/A。此口径不能替代在线 TTFT、逐 token ITL 或平台期 TPOT。
- `profile/c128/global_counts.npy` 维度 [30,40,384]，先按各 rank 的专家映射合并，逐步逐层检查收行数和为 `48C`。令某专家收行数为 m，首块数为 `int(m>0)`，追加块数为 `ceil(m/64)-int(m>0)`。对每步每层先求全局总数，再取均值。阈值 q 的任务占比为 `sum(m for m>=q)/sum(m)`。报告 q=96、256、320。它们是拆解负载的观察点，不是所有专家或整机的固定瓶颈切换点。

## 5. 解析 profiler 和区分耗时

脚本启用 torch_npu Level1、PipeUtilization、CPU 与 NPU，`analyse_flag=False`。先完成两组采集再解析。下面先解析一个 rank，确认输出格式和剩余磁盘，然后顺序处理其他目录。解析会生成较大的 trace，保留原始数据。

```bash
python3 - "$OUT" <<'PY'
from pathlib import Path
from torch_npu.profiler.profiler import analyse
import sys
p = Path(sys.argv[1])/'stock/profile/c128/rank0/profile'
assert p.is_dir()
analyse(str(p), max_process_number=1)
PY
find "$OUT/stock/profile/c128/rank0" -type f \( -name '*kernel_details*' -o -name 'trace_view.json' -o -name '*op_summary*' \)
```

```bash
python3 - "$OUT" <<'PY'
from pathlib import Path
from torch_npu.profiler.profiler import analyse
import sys
paths = sorted(Path(sys.argv[1]).glob('*/profile/c*/rank*/profile'))
assert len(paths) == 64, len(paths)
for path in paths:
    if not list(path.rglob('trace_view.json')):
        print(path, flush=True)
        analyse(str(path), max_process_number=1)
PY
```

1. 先看 `trace_view.json` 和 kernel 明细。在 CPU 侧找 `w4a8/target/1` 至 `w4a8/target/30` 和对应 `draft` 标记，借助 launch 关联、graph ID、stream、时间戳把事件定位到设备图。CPU 标记本身不能计为 NPU 图墙钟。task ID 会重复，需要联合 rank、时间窗口、流和图确定。
2. 逐 rank 每个 Target 期望 40 次 `DispatchFFNCombineW4A8`。排除 Draft、预热、混入窗口的异步尾部及重复记录。每档每 rank 核对 30×40=1200 次，再报告每调用均值、中位数、P95 和每步 40 层之和。缺失 PMU 字段写 N/A，检查 `op_summary` 或 `kernel_details` 的列名和单位。零值不替代缺失。
3. 逐调用取墙钟、AIC MTE1、AIC MTE2、Cube MAC 的独立活动时间。若只有比例，先明确分母是否是 AIC 平均执行时间。三条流水可能重叠，不能相加，也不能由最长一条直接断言瓶颈。比较同一层同一路由负载下的变化，检查最慢 rank 和跨卡等待。多设备绝对时间戳未经时钟校准不能直接做差。
4. 相邻两次 Target 设备图开始之差为 Target-to-Target。30 个起点最多给出 29 个完整间隔，与无 profiler 的 30 个 Event 周期分栏。按同一批 29 个间隔统计 Target 图墙钟、Draft 图墙钟、两图外时间。图外用区间并集求补集。比较 Target 内 FFN 和其余部分时确认算子没有重叠，否则另报重叠量。不要把每步 FFN 求和当作可独立叠加的端到端收益。
5. 周期节省率取 `100 × (1 - panel / stock)`，吞吐提升率取 `100 × (panel / stock - 1)`。列出每次重复及离散程度。低于重复间波动的差异按不确定处理。若能拿到同一窗口每轮实际提交 token 数，可报告 `窗口时间 / 每请求平均提交 token 总数`，不要固定用 8 或整波接受率代替平台期接受长度。

## 6. 失败处置与交付

| 现象 | 下一步 |
|---|---|
| 找不到 profiler 接口、配置键或模型类 | 核查上游提交、插件路径、torch_npu 和容器的 PYTHONPATH。不要用旧服务的 .so 搭配新加载器 |
| 无 V2 符号、布局异常、收行数为零 | 检查 OPP 顺序、实际生效的二进制、MC2 路径、权重形状、每层独立计数地址和图回放。停止错误组 |
| 缺少 100+30 连续窗口 | 先看 status.json、request 集合、抢占、图回退、Draft 行数。若有必要两组同步增加 `--output-tokens`，另建运行目录。比较脚本从 manifest 读取长度 |
| OOM 或磁盘不足 | 保存设备状态和失败日志。先确认外部占用及图容量，不能单边减小 batch 或截短窗口。改参数后两组重测，明确未通过的档位 |
| 输出或专家分布明显不同 | 先对照同布局重复结果及 EP2 数值，定位首处分叉。保留不同轨迹的统计，不归因于纯布局 |
| PMU 下降而墙钟无改善 | 复查并行掩盖、通信等待、负载不均和图外变化，按实际结果报告 |

最终交付 `comparison.json`、原始目录清单、两组环境和输入指纹、全部失败及差异记录、代表性 trace 路径、中文汇总和以下两张表。逐档给出 stock、panel 的原值。表格中的活动时间和整步时间分别注明口径。

| C | 周期3次和中位数 ms | 方差 ms² | 节省率 | 整波 tok/s | DSpark 接受率 | 不同输出条数 | ≥96 / ≥256 / ≥320 任务占比 |
|---|---|---|---|---|---|---|---|
| 128 / 256 / 384 / 512 分行 | | | | | | | |

| C / rank | 首块 / 追加块 | FFN μs/次 | MTE1 / MTE2 / MAC μs/次 | FFN ms/步 | Target / Draft / 两图外 ms | Target-to-Target ms | 样本数 |
|---|---|---|---|---|---|---|---|
| 每档逐 rank，另列最慢 rank | | | | | | | |

完成后退出本次容器，核对自有进程和 NPU 释放情况，保留日志和结果。若暂时无法运行，写明停在哪一项以及已有的可复查证据。不要预填任何性能结论。
