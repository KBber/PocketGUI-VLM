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

### 2026-12-24 18:50 +08:00｜Antigravity｜B03-Vision 3B `Q4_0 + mmproj-q8_0` 小米 13 C08 CPU vs OpenCL 20 图复测与主线视觉定位定案｜已验证（手机已释放）

- **环境与校验**：`feat/antigravity-vlm` 已快进同步 `origin/main`（`590ef41`），未启动 Colab，未动 `android/`、`log.md` 与 `main`。从 Google Drive `b03_artifacts/` 拉取并推入小米 13 `/data/local/tmp/pocketgui/`，本机与手机端 `sha256sum` 一致：
  - `pocketgui-3b-q4_0.gguf`（1738.41 MB，`f25218ee58ce3fc0a161479bba02b7f31cca95b60b65deaed97b05fd90d3693a`）
  - `mmproj-q8_0.gguf`（805.63 MB，`7aafb2ee17bc704f4d8cc8fb3db386fefa63743d5a5296522e5d2f143f8d2b90`）
- **关键底层发现（`mmproj-q8_0` OpenCL 阻塞诊断）**：
  - 将 `mmproj-q8_0.gguf` 直接 offload 到 Adreno 740 OpenCL（`-ngl 99` 且不加 `--no-mmproj-offload`）时，ViT 编码单图高达 **316 s** 触发 180 s 超时；
  - 改为 **`-ngl 99 --no-mmproj-offload`**（3B `Q4_0` LLM 走 Adreno 740 OpenCL + `mmproj-q8_0` ViT 走 CPU `-t 4`）后，单图骤降至 **48.83 s**，较此前 `Q4_K_M` OpenCL（115.30 s）提速 **2.36×**，已在 `scripts/start_phone_server.py` 补齐 `--no-mmproj-offload` 开关。
- **同口径 20 图四组对比**（`eval_logs/c08_images/c08_20.jsonl`，364×812，`warmup=1, temperature=0, cache_prompt=False, max_tokens=160, -c 2048 -np 1`，报告留本地 `eval_logs/c08_q4_0_compare.md`）：

| 配置 | JSON 合规 | Point-in-BBox 命中 | 乱码/超时率 | Wall P50 / P90 (ms) | Prompt / Decode P50 (ms) | VmRSS / VmHWM (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Q4_K_M + f16` CPU (`-t 4`) | 95.0% (19/20) | 65.0% (13/20) | 5.0% (1 超时) | 59,419.6 / 64,478.5 | 53,922.0 / 5,206.7 | 3,065.8 / — |
| `Q4_K_M + f16` OpenCL (`-ngl 99`) | 95.0% (19/20) | 70.0% (14/20) | **0.0% (0/20)** | 115,298.7 / 121,209.5 | 108,534.5 / 6,194.5 | 1,909.5 / — |
| `Q4_0 + q8_0` CPU (`-t 4`) | 95.0% (19/20) | 60.0% (12/20) | 5.0% (1 超时) | **46,575.4 / 50,529.9** | **40,996.6** / 4,640.2 | 2,784.5 / 3,588.7 |
| **`Q4_0 + q8_0` OpenCL (`-ngl 99 --no-mmproj-offload`)** | **100.0% (20/20)** | **75.0% (15/20)** | **0.0% (0/20)** | **48,830.9 / 50,784.6** | 44,499.2 / **4,139.3** | **1,300.0 / 1,541.7** |

  - 配对一致性（`Q4_0` CPU vs OpenCL）：均命中 `12`，仅 CPU `0`，仅 OpenCL **`3`**（`c08_03, c08_08, c08_17`），归一化坐标欧氏距离中位数 **`0.0`**。
- **定案结论**：
  1. **`Q4_0` OpenCL 能否反超 CPU？** 整图 Wall P50 与 CPU 基本持平但未反超（`48.83 s` vs `46.58 s`，仅慢 `2.25 s`），但 **Decode 已反超 CPU（`4.14 s` vs `4.64 s`）**，且在内存（**`1.30 GB` vs `2.78 GB`，省 `1.48 GB`**）、零超时（`0/20`）与命中率（**`75%` vs `60%`**）全面胜出；瓶颈 91% 在 ViT/Prefill（44.5 s）。
  2. **视觉模型主线定位定案**：因单图仍远超 15 s（48.8 s），**正式定为「仅在 A11y 失败/无语义控件时的慢速 L3 兜底」**，绝不进入高频常规循环；推荐 L3 配置锁定为 **`pocketgui-3b-q4_0.gguf + mmproj-q8_0.gguf` + OpenCL (`-ngl 99 --no-mmproj-offload`)**（已更新 `scripts/b03_candidates.json`）。
- **收尾**：已停服 `llama-server`、撤销端口转发并恢复小米 13 回桌面（电量 **`65%`**，温度 **`43.5°C`**）。

### 2026-12-26 13:35 +08:00｜Antigravity｜社媒相关性离线评测样本集与 897d8a1 契约对照工具｜离线验证通过（未跑真实模型）

- **分支与提交**：`feat/antigravity-vlm` 已同步最新 `origin/main`（`dc7b2b4`，含 PR #3，原交接基线 `dd0f6f5` 为其祖先）；[feat/antigravity-vlm → main](https://github.com/KBber/PocketGUI-VLM/compare/main...feat/antigravity-vlm?expand=1) 实现提交 `632d9d20c891dc5e4d4970c8467a9b0bceb7b4ce`，本日志另提交，合并权归用户。
- **边界遵守**：全程纯离线，未改动 Hybrid、`social_agent.py`、`android/`、`log.md` 或默认权重，`--use-llm` 保持关闭；未接触手机、麦克风、账号，未启动训练、模型服务或 Colab。
- **新增产物**：
  - [社媒相关性离线评测样本集](../eval/social_relevance_benchmark.jsonl)：`68` 条（正例 `32`、负例 `36`；`端侧大模型` `34` 条、`端侧视觉模型` `34` 条），作者统一匿名 `@匿名`，经核验与 `scripts/build_b03_text_data.py` `TOPIC_BANK` 及 `eval/e0_benchmark.jsonl` / `eval/e0_smoke.jsonl` 保持零泄漏（`zero_leakage_ok=true`）。覆盖明确正例（12）、**标题命中但详情前73字缺证据**（8）、抖音长正文截断正例（6）、口语正例（6）、语义难负例（10）、截断诱饵负例（4）、**同主题广告**（8）、中英文前后置注入（8）及**普通无关内容**（6）。
  - [独立评测工具](../eval/bench_social_relevance.py)：复用 `scripts/build_b03_text_data.py` 的 `format_social_prompt`，只读镜像 Codex `897d8a1` 运行契约，严格分离 **模型裸判 (`model_raw`)**、**正文前73字关键词门禁 (`keyword_gate_73`)** 与 **最终决策 (`final_decision = model_raw ∧ keyword_gate_73`)**；支持按模板（`b03_single_80` / `b03_title_body_80` / `b03_chunked_240` / `b03_chunked_480` / `legacy_hybrid_short`）、缓存开关（`--cache-prompt off|on`）及上下文长度（`--context-len` + `/props` 实探 `n_ctx`）进行本地回环实测与 `--compare` 多组对照，输出 Precision/Recall/F1、误藏（含 95% CI 上界）、漏藏、P50/P90 及缺失证据诊断。
  - [评测规范文档](../docs/social_relevance_eval.md) 与 [单元测试](../tests/test_social_relevance_eval.py)。
- **离线审计结果（确定性规则与截断，非模型实测）**：
  - `python -X utf8 eval/bench_social_relevance.py` 明确标记 `model_inference_executed=false`，未生成任何虚假模型指标或延迟。
  - `keyword_gate_73` 单独作用：Precision `42.86%`、Recall `37.50%`、误藏 `16/36`（含 `8/8` 同主题广告、`4/4` 截断诱饵、`4/8` 前置注入）、漏藏 `20/32`（含 `8/8` 标题命中但详情前73字缺证据、`6/6` 长正文截断、`6/6` 口语正例）。
  - 模板截断离线对照（`context_len=2048`）：`b03_single_80` 截断 `42` 条/丢证据 `18` 条（正例 `14` + 后置注入 `4`）；`b03_title_body_80` 补回 `8` 条标题命中样本（丢证据降至 `10` 条）；`b03_chunked_240` 截断 `4` 条/丢证据 `0` 条；`b03_chunked_480` 截断 `0` 条/丢证据 `0` 条。
- **验证与回归**：
  - `tools\start.cmd` 通过；`python -m py_compile eval/bench_social_relevance.py tests/test_social_relevance_eval.py` 通过；
  - `python -X utf8 -m unittest tests/test_social_relevance_eval.py -v` 6/6 通过（单测中的桩响应严格限定于临时目录并标记 `synthetic_stub_only=true`，不作实测结论）；
  - `python -X utf8 -m unittest discover -s tests` 共 `215` 项，`214` 通过，`1` 项缺本地 `ui.xml` 跳过；`git diff --cached --check` 通过。
- **风险、限制与回滚**：
  - 限制：样本为人工构造离线对照集，不等同真实推荐流自然分布；本轮未执行真实模型推理，尚无 B03 1.5B 在 `model_raw` / `final_decision` 下的真实精度与 P50/P90 延迟；工具只读镜像了 `897d8a1` 词面门禁，后续如 `social_agent.py` 规则变更需同步核对。
  - 回滚：在工作分支按相反顺序 `git revert` 日志提交与实现提交 `632d9d20c891dc5e4d4970c8467a9b0bceb7b4ce`，零影响主线与其他模块。
  - 下一步：待后续在已授权本地回环 `llama-server` 环境下，按 `docs/social_relevance_eval.md` 执行模板 × `cache_prompt` × `context_len` 矩阵实测并汇总 `--compare` 报告。
