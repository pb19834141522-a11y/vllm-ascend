# Phase 改造与最终 profiling 复测，2026-11-11

最终复测已消除动态组 phase 准备中的 aclrtSynchronizeStream。A3-22 同服务 baseline 与 skip50 的完整周期分别为 71.2450 ms 和 66.9364 ms，周期缩短 6.05%。

运行使用 A3-22 的物理设备 8–15，Docker 为 p00948912-slames-replica-20261109。TP8/EP8、DSpark7、异步调度、Attention 多流重叠、FULL_DECODE_ONLY、原冻结逐层 skip50 阈值、phase=both。两组在同一常驻服务内切换并重新捕获 Target 图，使用同一批 worker、ShareGPT 第 5 波的 32 条请求、2048 输出 token、temperature=0、ignore_eos=true。Prefix cache 在各波前重置。

每组采集 30 步，每 rank 取 29 个完整 Target-to-Target 周期，再对 8 个 rank 求平均。Target 边界包含原主流任务中的等待和 EVENT_RESET。以下时间包含 profiler 开销，属于本次窗口观测。

| 项目，ms/周期 | Baseline | skip50 | 动态减基线 |
|---|---:|---:|---:|
| 完整 Target-to-Target | 71.2450 | 66.9364 | -4.3086 |
| Target 图 | 58.8776 | 54.4507 | -4.4269 |
| Target 图外，含 Draft | 12.3674 | 12.4857 | +0.1183 |
| Draft 图 | 6.5457 | 6.5522 | +0.0065 |
| 两图之外 | 5.8217 | 5.9335 | +0.1118 |
| Target DispatchFFNCombineW4A8 | 24.2733 | 18.6080 | -5.6653 |
| Target 内融合筛选 `_slames_route` | 0 | 1.0342 | +1.0342 |

FFN 累计节省 5.6653 ms，降幅 23.34%。筛选 kernel 占用 1.0342 ms，约消耗 FFN 节省的 18.25%。最终完整周期保留了约 76.05% 的 FFN 时间节省。该比例是窗口时间的算术分解，其他算子时长、通信重叠和等待变化共同影响结果。

| Phase 与执行路径检查 | 改造前动态组 | 最终动态组 |
|---|---:|---:|
| 8 rank 的 phase 内 stream sync | 240 次 | 0 次 |
| phase CPU 跨度均值 | 48.8731 ms | 0.5207 ms |
| Target 图外均值 | 21.0836 ms | 12.4857 ms |
| Target FFN | 40 次/周期 | 40 次/周期 |
| Draft FFN | 3 次/周期 | 3 次/周期 |
| 动态 Target 筛选 kernel | 40 次/周期 | 40 次/周期 |

改造前数值取同一 A3-22 上先前配对运行 a322_01，用于定位变化。最终收益百分比使用本轮同服务的 baseline 计算。之前约 49 ms 的 CPU phase 跨度含等待已提交设备工作的时间，不能与图耗时直接相加。当前 0.52 ms 左右的 phase 跨度从尾部 zero_ 调用到最后 copy_ 返回，衡量主机提交时间，异步 DMA 可以与其他工作重叠。

生产路径现在从调度器的 CPU query_start_loc、num_computed_tokens 和原始 Prompt 长度生成 phase，padding 设为零，再通过原生 async_tensor_h2d 拷贝到固定 NPU 地址。每步使用独立 NumPy 源数组，由原生 helper 创建 pinned staging 并管理异步生命周期。窗口内被移除的 phase 向量 lt、where 和整数 masked_fill_ 均为零。采样器自身的 lt 以及正常 sampling event wait 继续存在。

剩余主要额外开销在 Target 图内，为 40 次融合筛选及同 kernel 内的专家统计。图外保留一次 phase H2D 和尾部清零，256 token 窗口中的 phase 数据为 1 KiB/步/rank，实际图外净增约 0.1183 ms。算子时间差中 SparseFlashMla、其 metadata 等也有小幅变化，这些数值受生成轨迹和执行重叠影响。

| 整轮采集请求平均路由专家数 | Baseline | skip50 |
|---|---:|---:|
| Prefill | 6 | 3.1728 |
| Decode/验证 | 6 | 3.3516 |
| 合计 | 6 | 3.3392 |

专家均值覆盖整轮采集请求，另有 1 个共享专家。各层保留各自阈值和 Top-1 保护规则。专家数统计保留在融合 kernel 的紧凑 counters 中。

真实生成验收覆盖 8 条请求，TP0 上核对 2914 个 Prefill 和 1384 个 Decode/验证位置，含 1211 个 draft 候选。基于 NPU 实际 positions/is_padding 的逐位置对照中，phase mismatch 和 padding 非零均为 0。8 个 rank 均确认 draft MoE 没有 Target 掩码。诊断钩子在 profiling 前移除。单元与回归检查 13 passed，Ruff 通过。

两组各有 8 份 trace，所有 rank 均通过算子计数核验。Target/Draft DynamicQuant 为 132/12 次，_bias_kernel 为 0。资源监控 21 次观测中外部进程观测为 0，worker PID 在两臂间一致，最终健康检查通过。

早期 a322_phasefix_01 和 a322_phasecpu_01 因远端副本误加载旧 online.py，已排除出改造效果判断。a322_phasecpu_real_01 的一次输出路径不匹配采集单独保存在 invalid_output_profile_raw_20261111_1409，随后正确采集的结果仅作为初步对照。本文使用 a322_phasecpu_safe_01 的最终数据，online.py SHA256 为 f941f7331a75c4ab95099d5b9870531b0073bc6ae7782589e6fd367776cae7b9。

完整 10 轮无 profiler 端到端性能尚待后续单独测量，本轮没有新的准确率结论。

最终原始 trace 位于 A3-22 的以下路径。

```text
/home/p00948912/topkv2_test/slames_text_v1/runs/slames_restored_config_20261111/a322_phasecpu_safe_01/profiles/disabled
/home/p00948912/topkv2_test/slames_text_v1/runs/slames_restored_config_20261111/a322_phasecpu_safe_01/profiles/skip50
```

分析 JSON、逐 rank/逐周期明细和 phase 审计已经同步到 A3-21 的同路径 analysis 目录。真实生成检查保存在 phase_acceptance 中。21 与 22 工作源码已同步。

[逐 rank 均值 CSV](profile_rank_means.csv)
