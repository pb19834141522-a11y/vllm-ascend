# 复现 DeepSeek V4.1 Flash TP8 SLaMES Skip50 实验

ShareGPT 十波端到端与常规参数的配对 profiling 见[常规版性能复现手册](REPRODUCE_SLAMES_PERFORMANCE.md)。本文面向三种专家布局的 C64/C256/C512 采集。

本分支对应 A3-22 的完整三布局实验。使用 DeepSeek V4.1 Flash 1017 W4A8、8 个 A3 设备、TP8 / EP8 / DP1、Model Runner V2、固定 7 个 DSpark draft，以及 target 和 draft 的 decode 图。Baseline 保留每 token 的 6 条路由。Skip50 使用逐层阈值裁剪 decode 路由，prefill 保持全 6。**Skip50 是冻结策略的名称。实测裁剪比例随请求和层变化。**

## 1. 准备环境

| 组件 | 实验版本 |
| --- | --- |
| vLLM | `c4df37dfcc7f72ca41cd43801a468526ecf99a2b` |
| vLLM Ascend | 本分支，基于个人仓 `f700d705c97503da55faad246d86b49f204966a9` |
| 容器 | 原实验镜像 `local/p00948912-slames-replica:20261109`，镜像 ID `sha256:956195caec4d8bb5d2913f6f530c4f76a9242173a6b8a10416b5b2b5f6e23ca9` |
| 依赖 | Python 3.12.13、CANN 9.1.0、PyTorch 2.10.0+cpu、torch-npu 2.10.0.post4、triton-ascend 3.2.2、transformers 5.14.1、tokenizers 0.22.2、NumPy 1.26.4 |
| 硬件 | 8 个空闲且健康的 64 GiB A3 设备，主机 DDR 用于 INT8 Engram |

要复现同一镜像，按镜像 ID 在原主机执行 `docker save`，将归档传到新主机后执行 `docker load`。该镜像在实验主机以本地标签保存。官方 `quay.io/ascend/vllm-ascend:deepseek-v4.1-flash-a3` 可以作为自行搭建的基础，先核对上表依赖和 CANN 工具链。启动容器时挂载 Ascend 驱动、`npu-smi`、实验工作目录和模型目录，确保容器里能枚举八个设备。原实验使用 host IPC 和 host 网络。

在隔离的 Ascend 容器内安装。需要匹配的构建依赖、Rust 工具链及访问 Catlass 子模块的网络。

```bash
git clone -b repro/dsv41-tp8-slames-skip50 \
  https://github.com/pb19834141522-a11y/vllm-ascend.git
git clone https://github.com/vllm-project/vllm.git
git -C vllm checkout --detach c4df37dfcc7f72ca41cd43801a468526ecf99a2b

export VLLM_DIR="$(realpath vllm)"
cd vllm-ascend
export REPRO="$PWD/repro/slames_tp8"
bash "$REPRO/install.sh"
```

安装脚本以 editable 方式构建两个项目，使用 `--no-deps --no-build-isolation`，并检查融合路由的 reserved-bucket ABI。重建生成的二进制可能有差异。需要复用实测二进制时，从冻结运行副本的 `runtime/src` 备份下表文件，在同架构和相同依赖镜像中、安装完成后放回对应包目录。CANN 自定义算子目录也需要一并复制。

| 冻结运行副本相对路径 | SHA-256 |
| --- | --- |
| `vllm/vllm-rs` | `75857e5da5c4ece3a6b404efd5d67d5e90a123bc3d1abf821763d4101ba21150` |
| `vllm/_rust_tool_parser.abi3.so` | `7a1b40e09436944ace802995d291e7d89b2296184e32fa28bd11b459392f2178` |
| `vllm_ascend/vllm_ascend_C.cpython-312-aarch64-linux-gnu.so` | `3751e2239cb924491ebf3c9b5ccdd9026bb428888bddf10f15a280589a12f0ad` |
| `vllm_ascend/libvllm_ascend_kernels.so` | `1c4181fc67854025772eb826bd1ee2154ba1fa0e0424d23639f434f8bbeb9a5b` |
| `vllm_ascend/_cann_ops_custom/` | `870cfb3521525b10755980fef333a27a98cdf160e53686588c1aac4349ac38d7`，从 `runtime/src` 按 `find vllm_ascend/_cann_ops_custom -type f -print0 \| LC_ALL=C sort -z \| xargs -0 sha256sum \| sha256sum` 计算 |

## 2. 准备模型和请求集

- `MODEL_DIR` 指向实验使用的 **1017 W4A8 运行权重目录**，包括 DSpark 权重、已合并的两张 INT8 Engram 表及 scale。可以从源机器复制同一目录。若源目录含软链，迁移时要保留同样的目标挂载或复制软链指向的实际文件。模型清单列出 90 个权重文件的大小和哈希，总计约 525.65 GB。脚本按内容验证，模型目录可以换位置。
- `SHAREGPT_JSON` 指向 `ShareGPT_V3_unfiltered_cleaned_split.json`。数据 SHA-256 为 `35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4`。C64、C256、C512 分别使用冻结 wave 1 的前 64、256、512 条，两个实验组使用同样的请求文本。
- Skip50 阈值保存在 [thresholds/skip_50.json](repro/slames_tp8/thresholds/skip_50.json)。SHA-256 为 `94c373e53d4f19483353320e092c537bcbb9468768847003df0fc1428944e8f2`。它来自 GSM8K 校准，以下命令只重建校验所需的输入，直接使用已有阈值。

```bash
export MODEL_DIR=/models/dsv41-1017-runtime
export SHAREGPT_JSON=/data/ShareGPT_V3_unfiltered_cleaned_split.json
export TP8_INPUTS="$REPRO/inputs"
export TP8_OUTPUT_ROOT="$REPRO/sessions"
mkdir -p "$TP8_INPUTS"
export PYTHONPATH="$REPRO/runtime${PYTHONPATH:+:$PYTHONPATH}"

curl -fL https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl \
  -o "$TP8_INPUTS/gsm8k_train.jsonl"
python3 "$REPRO/scripts/prepare_inputs.py" calibration \
  "$TP8_INPUTS/gsm8k_train.jsonl" "$MODEL_DIR" "$VLLM_DIR" "$TP8_INPUTS"
python3 "$REPRO/scripts/prepare_inputs.py" sharegpt \
  "$SHAREGPT_JSON" "$TP8_INPUTS/sharegpt_wave1.jsonl"
python3 "$REPRO/scripts/prepare_inputs.py" weights \
  "$MODEL_DIR" "$TP8_INPUTS/verified_weights.json"
```

权重验证会读取整套模型。请在运行服务的容器中执行一次。文件改变或权重路径移动后重新验证。若已复制原始 `sharegpt_pool.jsonl`，可设置 `TP8_SHAREGPT_POOL` 指向该文件，脚本也会校验完整池的冻结哈希。

## 3. 采集三种布局

```bash
export TP8_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
bash "$REPRO/run_suite.sh" run01 64 256 512
```

- `identity` 保留原始连续专家布局，`balanced` 按历史负载分散高频专家，`hotspot24` 集中高频专家。三套映射均来自实测版本，每层每卡仍放 48 个专家。布局在权重加载时确定，每种布局启动一个服务。
- 每个服务先采三个并发的 Baseline，请求清空后原地切换到 Skip50，再采同样三个并发。每组在满并发纯 decode 平台期等待 20 个 step，采 30 个 step。请求输出上限为 2048，`ignore_eos=true`，`temperature=0`，seed 42。服务保持 `max-num-seqs=512` 和相同的图覆盖尺寸 `448,512,1792,2048,3584,4096`。
- 默认用 `19038` 的环回端口，可用 `TP8_PORT` 调整。每组保存 `server.log`、`launch.json`、路由计数、逐 rank 的 Torch-NPU trace 和导出结果。实验脚本会在每种布局开始前检查设备。
- 可先用 `TP8_STATIC_LAYOUTS=identity bash "$REPRO/run_suite.sh" smoke01 64` 检查环境。若新机器的 Triton 芯片识别会卡在全机 `npu-smi info`，并且板 0 的芯片 0 健康，设置 `TP8_USE_FROZEN_CHIP_HOOK=1` 可启用原实验的芯片识别范围。它只拦截 Triton 的芯片识别查询。
- 默认采完每种布局后导出。设置 `TP8_PROF_EXPORT=0` 可以先保留 raw profile，释放卡以后统一解析。

## 4. 导出和画图

若采集时跳过导出，在同一 CANN / torch-npu 环境中执行

```bash
source "$REPRO/scripts/model_environment.sh"
for layout in identity hotspot24 balanced; do
  capture="$TP8_OUTPUT_ROOT/run01_$layout/capture"
  python3 "$REPRO/scripts/export_profiles.py" --session "$capture"
  python3 "$REPRO/scripts/analyze.py" --session "$capture"
done
```

分析要求三种布局都采完 C64、C256、C512。装有 Matplotlib 的 Python 环境可以直接读取导出的 CSV。

```bash
python3 "$REPRO/plot_results.py" --sessions "$TP8_OUTPUT_ROOT" \
  --case-id run01 --output "$TP8_OUTPUT_ROOT/run01_figures"
```

图表使用逐层、逐步、逐 rank 匹配的路由计数与 `kernel_details.csv` 硬件时间戳。每个实验组有 29 × 40 个八卡完整观测。负载偏斜为最忙卡路由数除以八卡平均值。8 卡平均和最长融合算子耗时均从各卡本地时间戳计算。最长本地算子耗时与跨卡最早开始至最晚结束的跨度是两个指标。
