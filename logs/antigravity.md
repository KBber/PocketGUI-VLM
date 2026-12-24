# Antigravity 协作日志

> 按 `log.md` 协作约定，自 2026-12-24 起本文件记录 Antigravity 的后续训练、评测与导出进展。

### 2026-12-24 12:30 +08:00｜Antigravity｜B03-Text Colab L4 训练导出与 360 条 C07 预检｜已验证并上传 HF（L4 已释放）

- **环境与修复**：Colab `NVIDIA L4 (22.0 GB)`、`bfloat16`，修复 `scripts/run_b03.py` 适配 `ms-swift 4.x` 参数名变更（`--train_type lora` → `--tuner_type lora`）。训练 `Qwen/Qwen2.5-1.5B-Instruct` 3 epochs（`bs=8, ga=2`, 204 步，耗时 `327.4 s`）于零泄漏数据集（`train=1,082 / val=192, leakage_hits=0`），完成 LoRA 合并与 `llama.cpp` 量化导出，并在上传完毕后释放 L4 实例。
- **360 条正式 C07 本机预检**（`eval/e0_benchmark.jsonl`，`pocketgui-router-1.5b-q4_k_m.gguf`，`temperature=0, cache_prompt=False, warmup=3, errors=0`）：
  - **Overall**：准确率 **`90.28%`**（vs 基座 1.5B `68.89%`, **+21.39%**）、正例 **`85.56%` (154/180)**（+36.12%）、拒答 **`95.00%` (171/180)**（+6.67%）、误接受 **`9/180` (5.00%)**、`false_accept_ci95_upper = 0.0856`、`precision = 94.48%`、`c07_gate_pass = false`（门禁 `≤0.02` 需 0/180，因此 `--use-llm` 保持关闭）。
  - 分任务：`intent` 正例 `100.0%` / 拒答 `91.67%`（5 误接受）；`candidate` 正例 `90.0%` / 拒答 `98.33%`（仅 1 误接受，精确率 `98.18%`）；`topic` 正例 `66.67%` / 拒答 `95.0%`（3 误接受）。
- **产物持久化（Hugging Face `asas2026/PocketGUI-VLM-3B-GGUF` `b03/` 目录，提交 `26484fd`）**：
  - `b03/pocketgui-router-1.5b-q4_k_m.gguf`（940.38 MB，SHA256 `bbd7d276804568762121056fc1222561248ba1f52445ead07e123c3f97da2c18`）
  - `b03/pocketgui-router-1.5b-q4_0.gguf`（891.65 MB，SHA256 `29f02391ff0b29a18a6afd88b2362eddcaf1de03e6c6d0a95b2a4ad89f99a610`）
  - 同步上传 `SHA256SUMS.txt`、`b03_meta.json`、`b03_text_data_manifest.json` 及 C07 预检 `summary.json`/`run.json`；本地归档于 `eval_logs/b03_colab_text_20261224/b03_meta.json`。
- **下一步**：① 浏览器打开 Colab Notebook 挂载 Drive 后运行 `scripts/run_b03.py --stage vision` 导出 `pocketgui-3b-q4_0.gguf`；② 可选：针对上述 9 条误接受类型做 B03-Text v2 拒答强化或加概率阈值冲刺 0/180 过 C07；③ 连接小米 13 跑 `a11y_bridge` v0.2.1 实测与 B03 真机基准。

### 2026-12-24 13:06 +08:00｜Antigravity｜小米 13 真机验收：`a11y_bridge` v0.2.1 原生动作 + B03-Text 1.5B 360 条 C07 + 离线 logprob 阈值扫描｜已验证（手机已释放）

- **环境与约束**：`feat/antigravity-vlm` 已快进同步 `origin/main`（`75f3d14`），全程未改动 `android/` 与 `log.md`。小米 13（`fuxi` / HyperOS 3.0 / Android 16 / 1080×2400），结束后已停服 `llama-server`、撤销端口转发并恢复回桌面（电量 `38%`，温度 `43.3°C`）。
- **真机验收 1：`a11y_bridge` v0.2.1 原生 `click / scroll / back`（全部一次通过，3 项总耗时 12 s）**：
  - 安装并启用现有 `android/a11y_bridge/build/pocketgui-bridge.apk`（`api=36, connected=true`）；
  - `demo_auto_tap.py --goal 查看系统版本 --execute --ui-backend a11y`：冷桌面 → 原生 `click(设置)` → 原生 `click(我的设备)`（复合点击行一次命中） → 原生 `scroll([0,275,1080,2400])` → 原生 `click(全部参数与信息)` → **`status="ok", reason="goal_verified", value="OS版本 3.0.310.0.WMCCNXM.C11", actions=4`**（全程零 `uiautomator dump`、零 `adb shell input`）；
  - `a11y_bridge.back(package="com.android.settings", readback=True)`：**`ok=true, performed=true, changed=true, readback_ok=true`**（回读 `29,772` 字节完整 XML）；
  - `hybrid_agent.py --asr-text "帮我查一下安桌版本" --live-a11y`：从回退后的 `about` 页接手，ASR 纠偏后原生点击一次达成 **`status="ok", actions=1, value="OS版本 3.0.310.0.WMCCNXM.C11", mode="live_a11y"`**。
- **真机验收 2：小米 13 360 条正式 C07（`b03/pocketgui-router-1.5b-q4_k_m.gguf`）**：
  - 从 HF `asas2026/PocketGUI-VLM-3B-GGUF` 拉取至本机并推入 `/data/local/tmp/pocketgui/`，本机与手机端 `sha256sum` 均为 `bbd7d276804568762121056fc1222561248ba1f52445ead07e123c3f97da2c18`（940.38 MB）；
  - 通过 `scripts/start_phone_server.py --backend cpu --model pocketgui-router-1.5b-q4_k_m.gguf --no-mmproj -t 4 -c 2048 -np 1` 启动（`3.17 s` 就绪，`PID=24442`，初始 `VmRSS=1988.4 MB`，跑完 360 条后 `VmRSS=1727.7 MB`、峰值 **`VmHWM=2230.6 MB`**）；
  - 实测结果（`eval/e0_benchmark.jsonl`，`warmup=3, temperature=0, cache_prompt=False, --logprobs, errors=0`，原始日志留本地 `eval_logs/c07_xiaomi13_router_1_5b_q4km/`）：

| 范围 | 样本量 | 准确率 | 正例准确率 | 拒答准确率 | 误接受数 | `CI95_upper` | 精确率 | P50 / P90 (ms) | `c07_gate_pass` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `intent` | 120 | 97.50% | 100.00% (60/60) | 95.00% (57/60) | 3/60 | 0.1242 | 95.24% | 2284.3 / 2359.4 | `false` |
| `candidate` | 120 | 94.17% | 90.00% (54/60) | 98.33% (59/60) | 1/60 | 0.0766 | 98.18% | 2277.0 / 2419.1 | `false` |
| `topic` | 120 | 82.50% | 70.00% (42/60) | 95.00% (57/60) | 3/60 | 0.1242 | 93.33% | 2379.7 / 2646.1 | `false` |
| **Overall** | **360** | **91.39%** | **86.67% (156/180)** | **96.11% (173/180)** | **7/180 (3.89%)** | **0.0718** | **95.71%** | **2317.9 / 2509.3** | **`false`** |

- **离线 `logprob` 置信度拒答阈值扫描**（新增 `llm_client.py` `logprobs` 采集与 `eval/e0_text.py --logprobs / --sweep-thresholds`）：
  - 在 `answer_prob` 与 `min_token_prob` 两条指标上扫描 `0.0 ~ 0.999` 全部 13 档阈值，均**无法在不重训的情况下通过 `CI95_upper <= 0.02` 门禁**：即使拉高到 `0.999`，误接受仍剩余 `3/180`（`CI95_upper = 0.0425`），同时正例召回从 `86.67%` 跌至 `45.56%` / `51.11%`；
  - **结论**：剩余 3 条误接受属于高置信度（`>0.999`）边界错误，单纯靠推理时 logprob 阈值无法压到 `0/180`；**`--use-llm` 继续保持默认关闭**，后续需通过 DPO/ORPO 或更强对比负例重训（B03-Text v2）冲刺门禁。
- **代码改动与回归**：仅更新 `llm_client.py`、`eval/e0_text.py`、`tests/test_e0_c07_c08.py` 与本日志（未碰 `android/` 与 `log.md`），全套离线单测回归通过。
