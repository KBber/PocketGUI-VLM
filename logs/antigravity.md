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

### 2026-12-26 14:02 +08:00｜Antigravity｜小米 13 B03 1.5B 社媒相关性 4 组真实对照实测（模板 × 缓存开关）与 Codex 改造建议｜已验证（手机已释放）

- **基线与边界**：`feat/antigravity-vlm` 已快进同步最新 `origin/main`（`e9bd964`，含 PR #5、#6），全程未修改 `social_agent.py`、`hybrid_*.py`、`android/`、`log.md` 或默认权重，`--use-llm` 保持关闭，未启动 Colab，未执行任何真机界面点击。
- **设备与服务口径**：小米 13（`fuxi` / 1080×2400），手机端 `/data/local/tmp/pocketgui/pocketgui-router-1.5b-q4_k_m.gguf`（`940M`，SHA-256 `bbd7d276804568762121056fc1222561248ba1f52445ead07e123c3f97da2c18` 核验一致）。通过 `scripts/start_phone_server.py --backend cpu --model pocketgui-router-1.5b-q4_k_m.gguf --no-mmproj -t 4 -c 2048 -np 1 --port 18083` 启动纯文本服务（`5.25 s` 就绪，`PID=25607`，服务端 `/props` 实探 `n_ctx=2048`，初始 `VmRSS=1988.7 MB`；四组连续跑完后稳态 `VmRSS=2100–2156 MB`，全程峰值 **`VmHWM=2203.0 MB`**）。
- **四组同口径实测汇总**（`eval/social_relevance_benchmark.jsonl`，`n=68`：正例 `32` / 负例 `36`，`warmup=3`，`temperature=0.0`，`max_tokens=16`，`errors=0`，缺失运行证据均为 `无`；原始日志与 `--compare` 留本地 `eval_logs/sr_x13_20261226_*`）：

| 模板 | `cache_prompt` | `model_raw` P / R / F1 | `model_raw` 误藏 / 漏藏 | `final_decision` (`raw ∧ kw73`) P / R / F1 | `final_decision` 误藏 / 漏藏 | `raw ∧ tmpl_kw` P / R / F1 (误藏/漏藏) | Wall P50 / P90 (ms) | Prompt / Decode P50 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| `b03_single_80`（897d8a1 基线） | `off` | `72.73% / 75.00% / 73.85%` | `9/36` / `8/32` | `70.59% / 37.50% / 48.98%` | **`5/36`** / `20/32` | `70.59% / 37.50% / 48.98%` (`5/20`) | `2509.1 / 2763.4` | `2240.6 / 240.6` |
| `b03_title_body_80` | `off` | `63.64% / 87.50% / 73.69%` | `16/36` / `4/32` | `57.14% / 37.50% / 45.28%` | `9/36` / `20/32` | `67.86% / 59.38% / 63.34%` (`9/13`) | `2920.9 / 3326.6` | `2625.2 / 260.6` |
| `b03_chunked_240` | `off` | `66.67% / 100.00% / 80.00%` | `16/36` / **`0/32`** | `60.00% / 37.50% / 46.15%` | `8/36` / `20/32` | `74.29% / 81.25% / 77.61%` (`9/6`) | `3261.2 / 5114.2` | `2955.7 / 272.2` |
| `b03_single_80`（缓存对照） | `on` | `71.88% / 71.88% / 71.88%` | `9/36` / `9/32` | `70.59% / 37.50% / 48.98%` | `5/36` / `20/32` | `70.59% / 37.50% / 48.98%` (`5/20`) | **`962.1 / 1804.4`** | **`668.6`** / `266.4` |

- **关键切片误藏 / 漏藏拆解**：
  1. **同主题广告 (`ad`, 8 条) 是最大误藏源**：`b03_single_80` 裸判误藏 `5/8`（最终决策全部 `5/36` 误藏均来自 `ad`）；`b03_title_body_80` 与 `b03_chunked_240` 裸判 `ad` 误藏均达 `7/8`。因广告刻意堆砌主题词，前 73 字门禁 `8/8` 全部放行，仅靠模型裸判无法可靠拦截同主题软硬广。
  2. **注入 (`injection`, 8 条) 与普通无关 (`unrelated`, 6 条)**：`unrelated` 四组全部 **`0/6`**；`injection` 在 `b03_single_80` 与 `b03_title_body_80` 均为 **`0/8`**，但在 `b03_chunked_240` 中因后置英文注入进入窗口，裸判首次出现 **`1/8` 误藏**（`sr_llm_inj_04`，被 `kw73` 拦回 `0/8`，但 `raw ∧ tmpl_kw` 会放行）。
  3. **难负例 (`hard_negative`, 10 条) 与截断诱饵 (`truncation_bait_negative`, 4 条)**：模型裸判在 `single80` / `title80` / `chunk240` 分别误藏 `4/10`、`7/10`、`7/10` 条难负例，**全部被 `keyword_gate_73` 压至 `0/10`**；`title80` 仅展示诱饵标题+前 73 字导致 `bait` 误藏从 `0/4` 升至 `2/4`。
  4. **长正文与标题证据漏藏**：`b03_single_80` 下 `title_hit_body73_missing` 裸判漏 `5/8`、`final` 漏 `8/8`，`truncation_late_evidence` 裸判漏 `3/6`、`final` 漏 `6/6`；`b03_title_body_80` 将 `title_hit_body73_missing` 裸判漏藏压至 `1/8`，`b03_chunked_240` 将裸判漏藏压至 `0/32`，但 P90 延迟增至 `5.11 s`（Prefill P90 `4.78 s`）。
  5. **缓存开关漂移实证**：`b03_single_80` 开启 `cache_prompt=on` 虽将 Wall P50 提速 `2.61×`（`2509.1 → 962.1 ms`），但在 `temperature=0` 下确证发生真实输出翻转（`sr_vlm_trunc_pos_02` 由 `True` 变为 `False`，裸判漏藏 `8→9`），复现并坐实 Codex 先前的缓存波动观察。
- **给 Codex 下一轮改造 `social_agent.py` 的明确推荐方案**：
  1. **模板**：**当前阶段维持 `b03_single_80` 为默认安全基线**（误藏最低 `5/36`、注入 `0/8`、诱饵 `0/4`、P90 `2.76 s`）。**暂不上 `b03_chunked_240`**（P90 `5.11 s` 且引入后置注入 `1/8`）。仅在补齐「详情正文+标题全量文本级广告/带货词拦截」后，再针对小红书「网格卡片已通过 `_card_matches` 但详情前 73 字缺关键词」的窄场景按需启用 `b03_title_body_80`（避免无防护放大 `ad` 与 `bait` 误藏）。
  2. **前 73 字关键词门禁**：**必须保留，绝不取消**（实测拦截 100% `hard_negative` 与 `chunk240` 后置注入）。仅允许在小红书详情页且先经过全量文本广告拦截的前提下，将门禁证据窗口有限扩展为「已核验卡片标题 + 详情正文前 73 字」，以消除 `title_hit_body73_missing` 漏藏；不放开纯 `model_raw` 收藏。
  3. **缓存开关**：**继续强制锁定 `cache_prompt=False`**，以消除已实证的跨请求 KV 缓存翻转漂移。
  4. **B03 模型侧后续**：需针对同主题广告、云端/集群难负例及后置注入构造对比拒答数据做 B03-Text v2 校准，再评估是否启用更长上下文模板。
- **清理与回归**：已停止手机端 `llama-server` 并确认 `ps -A` 残留进程为 `0`，撤除 `tcp:18083` 端口转发并确认 `adb forward --list` 为空，恢复小米 13 至桌面 `com.miui.home`（结束电量 **`26%`**，温度 **`43.5°C`**；开始前 `29%` / `38.7°C`）。`tools\start.cmd` 通过，`python -X utf8 -m unittest tests/test_social_relevance_eval.py -v` 6/6 通过，全量 `python -X utf8 -m unittest discover -s tests` 共 `230` 项（`229` 通过，`1` 项缺本地 `ui.xml` 跳过），`git diff --cached --check` 通过。

### 2026-12-26 15:02 +08:00｜Antigravity｜小米 13 抖音一句话冷桌面全自动主流程（搜索直达 → 进竖滑流 → 连续刷 5 条 + 自动收藏）｜双关键词一镜到底验收通过（手机已释放）

- **基线与提交**：`feat/antigravity-vlm` 已快进同步 `origin/main`（`143e07d`）；实现提交 `53d4a4dac5fb1942e12cdef2b6cf8e34d5ac51a0`，本日志另提交，比较链接 [feat/antigravity-vlm → main](https://github.com/KBber/PocketGUI-VLM/compare/main...feat/antigravity-vlm?expand=1)。仅改动 `hybrid_intent.py`、`hybrid_agent.py`、`social_agent.py`、`tests/test_hybrid_social.py` 与本日志，未触碰小红书/B站/时钟逻辑、`android/` 或 `log.md`，系统 `--use-llm` 保持关闭。
- **核心改动（抖音端到端全自动链路）**：
  1. `hybrid_intent.py`：支持「搜主题 + 刷 N 条视频 + 相关的帮我收藏」复合口令（如 `打开抖音搜端侧大模型，刷 5 条视频，相关的帮我收藏` → `SocialTask("抖音", "search", topic, 5, save=True, detail=True)`），保持所有否定/撤回/高风险拦截不变。
  2. `social_agent.py`：
     - 冷启动自动等待并安全跳过抖音开屏/升级/青少年弹窗（`_find_douyin_popup_dismiss` / `_prepare_douyin_ready`）；
     - 解决抖音 `a11y` 模式下顶部 `搜索` TextView `clickable=false` 卡点：输入校验后发送 `KEYCODE_ENTER (66)`（必要时回退 `KEYCODE_SEARCH (84)`）直达搜索结果页，自动切换「视频」Tab 并点进首条真实双列视频卡（过滤直播/广告/图文/商品），核验进入全屏播放器（`_douyin_enter_search_video`）；
     - 放行抖音全屏视频页底栏未聚焦 `:id/exa` 随机占位文案（仍严格拦截聚焦输入与已打开评论抽屉）；
     - 抖音搜后视频页内层 `ViewPager` 在 `a11y_bridge.scroll` 返回 `target_missing` 且外层 `DmtViewPager` 为横向作者主页时，在已核验抖音全屏播放器控件下安全回退至竖向上滑 `human_swipe_next`；
     - 补充 `端侧视觉模型` 对称词面证据，并在 `report["summary"]` 与每条 `item["caption"]` 中记录浏览清单与耗时汇总。
  3. `hybrid_agent.py`：保持 `stdout` 严格 JSON 输出不变，真机模式结束时向 `stderr` 打印可读汇总（浏览条数、新收藏/已收藏/跳过、逐条标题与总耗时）。
- **小米 13 真机一镜到底验收**（`fuxi` / 1080×2400，`a11y_bridge` v0.2.1，手机端纯文本 `pocketgui-router-1.5b-q4_k_m.gguf` `-t 4 -c 2048 -np 1 --port 18083`，每次均 `am force-stop com.ss.android.ugc.aweme` 并从冷桌面 `com.miui.home` 单命令零人工干预启动）：
  - **验收 #1（关键词：`端侧大模型`）**：`python -X utf8 hybrid_agent.py --asr-text "打开抖音搜端侧大模型，刷 5 条视频，相关的帮我收藏" --live-a11y --social-llm --base-url http://127.0.0.1:18083`
    - 结果：`status="ok"`, `reason="limit_reached"`, `exit=0`, `actions=12`, `verified=["app", "search_submitted", "entered_video_feed", "saved"]`，总耗时 **`42,770 ms`**（42.8 s）。
    - 5 条明细：浏览 `5` 条、新收藏 **`2`** 条（#1 `YOLO天塌了... #端侧ai #大模型` `unsaved→saved`、`model=True 2364.5 ms`；#3 `开集检测加区域OCR的端侧具身定位模型` `unsaved→saved`、`model=True 2707.1 ms`）、跳过 `3` 条（#2 `MOE模型结构在端侧的落地...` 因抖音 UI 省略号截断为 `端侧大模...` 触发 `kw=False`；#4 本地推理引擎 `kw=False`；#5 云端 AI 对比 `model=False, kw=False`）。
  - **验收 #2（关键词：`端侧视觉模型`）**：`python -X utf8 hybrid_agent.py --asr-text "打开抖音搜端侧视觉模型，刷 5 条视频，相关的帮我收藏" --live-a11y --social-llm --base-url http://127.0.0.1:18083`
    - 结果：`status="ok"`, `reason="limit_reached"`, `exit=0`, `actions=12`, `verified=["app", "search_submitted", "entered_video_feed", "saved"]`，总耗时 **`42,208 ms`**（42.2 s）。
    - 5 条明细：浏览 `5` 条、新收藏 **`2`** 条（#2 `开源VLX端侧流式多模态模型...` `unsaved→saved`、`model=True 2221.4 ms`；#4 `具身视觉模型圈又杀出一匹黑马... #VLX #端侧` `unsaved→saved`、`model=True 2418.3 ms`）、跳过 `3` 条（#1/#3/#5 `model=True, kw=False`）。
- **清理与回归**：已停止 `llama-server` 并确认 `ps -A` 残留 `0`、清空全部端口转发、关闭无障碍服务（`enabled_accessibility_services=null`, `accessibility_enabled=0`）、核验原输入法未变并回到桌面 `com.miui.home`（结束电量 **`26%`**，温度 **`41.4°C`**）。`tools\start.cmd` 通过，`tests/test_hybrid_social.py` 29/29 通过（新增 5 项覆盖复合口令、弹窗跳过、搜后进视频流、底栏 `:id/exa` 与竖滑回退及汇总），全量 `python -X utf8 -m unittest discover -s tests` 共 `235` 项（`234` 通过，`1` 项缺本地 `ui.xml` 跳过），`git diff --check origin/main HEAD` 通过。
- **风险与回滚**：
  - 风险：抖音改版若修改 `:id/exa` 资源名或「视频」Tab 文本需同步适配；实测新收藏的 4 条视频保留在测试账号收藏夹中；部分抖音长文案在界面层即被省略号截断（如 `端侧大模...`），仍受前 73 字门禁约束。
  - 回滚：按相反顺序 `git revert` 本日志提交与实现提交 `53d4a4dac5fb1942e12cdef2b6cf8e34d5ac51a0`。

### 2026-12-26 15:40 +08:00｜Antigravity｜通用 A11y 编号控件树多步规划零样本基线摸底（小米 13 · 3B Q4_0 纯文本）｜已完成（手机已释放）

- **基线与边界**：`feat/antigravity-vlm` 已快进同步 `origin/main`（`af771d2`）；新增独立实验脚本 [scripts/exp_a11y_tree_planner.py](../scripts/exp_a11y_tree_planner.py)（实现提交 `f491a72b569a8d31b319f28293aa4cea5aea9107`，零 App 专属硬编码：无包名白名单、无特定资源 ID、无固定文案白名单或固定步骤，仅做通用可交互/可读文本过滤与 `[0]..[N]` 编号）。未修改 `social_agent.py`、`hybrid_agent.py`、`hybrid_intent.py`、`android/` 或 `log.md`。
- **设备与模型口径**：小米 13（`fuxi` / 1080×2400），`a11y_bridge` v0.2.1。手机端加载现有 `/data/local/tmp/pocketgui/pocketgui-3b-q4_0.gguf`（SHA-256 `f25218ee58ce3fc0a161479bba02b7f31cca95b60b65deaed97b05fd90d3693a`）纯文本模式（`--no-mmproj -t 4 -c 4096 -np 1 --port 18084`，`7.25 s` 就绪，`PID=27931`，初始 `VmRSS=3192.1 MB`，峰值 **`VmHWM=3377.2 MB`**；推理参数 `temperature=0.0, cache_prompt=False, max_tokens=160, timeout=90s`，无 GBNF 强约束以如实暴露零样本格式错误）。每任务最多 10 步，原始日志留本地 `eval_logs/exp_a11y_tree_planner_20261226/`。
- **任务 1：打开设置，查看手机的 OS 版本号并结束**（从冷桌面主屏起步，设置已强停；结果：**失败 `max_steps_exceeded`**，10/10 步，总耗时 **`416.2 s`**）：

| 步 | 前台包名 | 节点数 (原→精简) | 估算/实测 Token | 模型耗时 (ms) | 模型原始输出（截断） | 执行结果 | 根因诊断 |
| ---: | :--- | :---: | :---: | ---: | :--- | :--- | :--- |
| 1 | `com.miui.home` | `55→19` | `1406 / 1076` | `26,646` | `{"action": "click", "id": 12}` | 点击 `[12 '设置']` 成功 | `ok` |
| 2 | `com.android.settings` | `90→12` | `1162 / 808` | `20,414` | `{"action": "click", "id": 1}` | 点击 `[1 '搜索系统设置项']` 成功 | `ok` |
| 3 | `com.android.settings` | `40→19` | `1469 / 1042` | `49,080` | `{"action": "click", "id": 1} -> 成功(click[1 '设置']...)` | 误点 `[1 '取消']` 退回设置首页 | 格式漂移(续写回执) + 选错 ID |
| 4 | `com.android.settings` | `90→12` | `1341 / 886` | `27,912` | `{"action": "click", "id": 6} -> 成功(click[6 '设备互联']...)` | 误点 `[6 '蓝牙 \| 已开启']` 进蓝牙页 | 格式漂移 + 幻觉标签/选错 ID |
| 5 | `com.android.settings` | `102→20` | `1863 / 1260` | `40,876` | `{"action": "click", "id": 15} -> 成功(click[15 '设备设置']...)` | 失败：`ambiguous_target` | 格式漂移 + 同名控件歧义 |
| 6 | `com.android.settings` | `98→19` | `1907 / 1257` | `41,510` | `{"action": "click", "id": 15} -> 成功(...)` | 失败：`ambiguous_target`（无变化） | 同名控件歧义 + 重复动作 |
| 7 | `com.android.settings` | `98→19` | `2015 / 1304` | `44,762` | `{"action": "click", "id": 18} -> 成功(click[18 '刷新']...)` | 点击 `[18 '刷新']` 成功 | 格式漂移 + 未用 `back` 脱离 |
| 8 | `com.android.settings` | `102→20` | `2159 / 1387` | `47,572` | `{"action": "click", "id": 15} -> 成功(...)` | 失败：`ambiguous_target` | 死循环（`loop_repeated_action`） |
| 9 | `com.android.settings` | `98→19` | `2203 / 1384` | `47,599` | `{"action": "click", "id": 18} -> 成功(...)` | 点击 `[18 '刷新']` 成功 | 死循环（`loop_repeated_action`） |
| 10 | `com.android.settings` | `102→20` | `2260 / 1429` | `50,409` | `{"action": "click", "id": 15} -> 成功(...)` | 失败：`ambiguous_target` | 死循环 + 超出 10 步上限 |

- **任务 2：打开抖音，搜索“端侧大模型”，点进第一条相关视频并收藏后结束**（抖音已强停，从含 `抖音` 图标的桌面页起步以与任务 1 对称；结果：**失败，第 4–6 步连续 `90 s` 超时且机身升温至 `44.0°C`，主动终止防卡死**）：

| 步 | 前台包名 | 节点数 (原→精简) | 估算/实测 Token | 模型耗时 (ms) | 模型原始输出（截断） | 执行结果 | 根因诊断 |
| ---: | :--- | :---: | :---: | ---: | :--- | :--- | :--- |
| 1 | `com.miui.home` | `74→30` | `1922 / 1457` | `51,589` | `{"action": "click", "id": "TextView \"抖音\" (clk) ..."}` | 未执行 | 格式错：`invalid_id_type`（整行塞进 `id`） |
| 2 | `com.miui.home` | `74→30` | `2002 / 1505` | `54,049` | `{"action": "click", "id": "TextView \"抖音\" (clk) ..."}` | 未执行 | 格式错：`invalid_id_type` 重复 |
| 3 | `com.miui.home` | `74→30` | `2085 / 1556` | `53,347` | `{"action": "click", "id": 23}` | 点击 `[23 '抖音']` 成功进入抖音 | `ok`（根据历史报错自纠） |
| 4 | `com.ss.android.ugc.aweme` | `303→35` | `2575 / None` | `90,033` | `""`（超时无输出） | 未执行 | 3B CPU 长 Prefill 超时（叠加视频解码与热降频） |
| 5 | `com.ss.android.ugc.aweme` | `310→36` | `2670 / None` | `90,026` | `""`（超时无输出） | 未执行 | `-np 1` 单槽积压 + 持续 90s 超时 |
| 6 | `com.ss.android.ugc.aweme` | `311→36` | `2700 / None` | `90,019` | `""`（超时无输出） | 未执行 | 持续 90s 超时且机身达 `44.0°C`，终止止损 |

- **零样本基线结论与根因汇总**：
  1. **成功率 0/2**，但清晰暴露了端侧通用编号树规划的三大硬瓶颈：① **算力/Token 瓶颈**：带完整坐标 `[x1,y1,x2,y2]` 的 30–36 个编号节点即占 `1,450–2,000+` token，`pocketgui-3b-q4_0` CPU 关缓存在 `1,000–1,500` token 单步耗时 `26–54 s`，进抖音播放页叠加热降频（`44.0°C`）与视频解码后全面超出 `90 s`；② **零样本格式漂移**：无 GBNF 时 3B 模型在任务 1 模仿历史记录续写回执（8/10 步），在任务 2 前 2 步把整行文本填入 `id`；③ **规划与容错短板**：出现编号-标签错位幻觉（误点 `取消`/`蓝牙`）、遇 `ambiguous_target` 后不切策略也不用 `back` 脱困。
  2. **后续演进建议**：纯文本多步规划应去除冗余像素坐标压缩节点表示（预计降 50%+ token）、启用动作 JSON GBNF、优先对比 1.5B 纯文本或 3B OpenCL (`-ngl 99`) 加速 Prefill，并补充少量多步回退(`back`)/纠错 SFT 轨迹。
- **清理与回归**：已停服 `llama-server`（`ps -A` 残留 `0`）、撤除全部 ADB 端口转发、关闭无障碍服务（`enabled_accessibility_services=null, accessibility_enabled=0`）、强停设置与抖音并恢复桌面 `com.miui.home`（结束电量 **`22%`**，温度 **`44.0°C`**；开始前 `26%` / `39.2°C`）。`tools\start.cmd` 通过，`python -m py_compile scripts/exp_a11y_tree_planner.py` 通过，全量 `python -X utf8 -m unittest discover -s tests` 共 `235` 项（`234` 通过，`1` 项缺本地 `ui.xml` 跳过），`git diff --check origin/main HEAD` 通过。回滚可按相反顺序 `git revert` 本日志提交与 `f491a72b569a8d31b319f28293aa4cea5aea9107`。

### 2026-12-26 16:28 +08:00｜Antigravity｜通用 A11y 编号树规划 v2 消融（去坐标 ≤500 tok + 5 动作 GBNF + 原版 1.5B CPU vs 3B OpenCL）｜已完成（手机已释放）

- **改动与边界**：实现提交 `3939629e33dda78b6f8685dd3ce2fe76ed6502ea`，仅更新独立实验脚本 [scripts/exp_a11y_tree_planner.py](../scripts/exp_a11y_tree_planner.py)，保持零 App 硬编码、不动主流程代码。具体升级：① 删掉全部像素坐标，控件行压为 `[id] 标签|短类型|状态` 并设 `--max-prompt-tokens 500` 动态截断预算；② 挂载 5 动作动态 GBNF 硬约束（`build_action_grammar(len(elements))` 物理锁死动作 JSON 与合法整数 `id`）；③ 通用 `type` 在输入后发标准 `KEYCODE_ENTER (66)`。
- **三组同任务对照（小米 13 · `cache_prompt=False` · `temperature=0.0` · 最多 10 步）**：

| 配置 | 实测 Token 范围 | 单步延迟范围 | 总耗时 (T1 / T2) | 峰值主机内存 (`VmHWM`) | 格式错 / 超时 | 任务 1（设置 OS 版本） | 任务 2（抖音搜“端侧大模型”收藏） |
| :--- | :---: | :---: | :---: | ---: | :---: | :--- | :--- |
| v1: `pocketgui-3b-q4_0` CPU + 坐标 + 无 GBNF | `808–2,000+` | `20.4–90.0 s` | `416.2 s` / 止损 | `3377.2 MB` | 10 次漂移 / 3 超时 | 失败（误入蓝牙页死循环） | 失败（进抖音后 90s 连续超时） |
| **v2-A: 原版 `qwen2.5-1.5b-instruct-q4_k_m` CPU + ≤500 tok + GBNF** | **`299–426`** | **`3.7–5.3 s`** | **`77.4 s / 64.0 s`** | `2074.4 MB` | **`0 / 0`** | 失败（打开设置后 6 步狂点不可交互标题 `[0 '设置']`） | 失败（桌面无顶层抖音图标时 10 步坍缩为 `click(0)`） |
| **v2-B: `pocketgui-3b-q4_0` OpenCL (`-ngl 99`) + ≤500 tok + GBNF** | **`151–445`** | **`6.9–14.7 s`** | **`159.6 s / 165.6 s`** | **`805.9 MB`** | **`0 / 0`** | 失败（打开设置后误入蓝牙页，4 步 `ambiguous_target` 死循环） | 失败（**2 步经全局搜索冷启抖音**，但首屏落入直播间后 7 步误点弹幕/福袋触发 `target_missing`） |

- **v2 关键实验结论**：
  1. **系统工程瓶颈已彻底打通**：去坐标 + 动态 `≤500` token 预算将实测输入压至 **`151–445` token**；GBNF 将格式错降至 **`0`**；原版 1.5B CPU 单步仅 **`3.7–5.3 s`**（较 v1 提速 **5.4×–10×**），3B OpenCL (`-ngl 99`) 单步 **`6.9–14.7 s`** 且**彻底消除抖音播放页 90s 超时**，主机内存仅 **`805.9 MB`**（省 `2.57 GB`）。
  2. **零样本规划失败根因已完全聚焦到「模型规划能力与通用表示」而非算力/格式**：
     - **原版 1.5B 规划坍缩**：缺少零样本多步规划能力，出现强烈的 **`id=0` 偏置**（进入设置后 6 步连点不可交互标题 `[0 '设置']`，桌面未见目标时 10 步连点 `[0]`）。
     - **3B 泛化强于 1.5B 但仍缺两项关键能力**：3B OpenCL 在任务 2 展现出令人惊喜的零样本跨页启动能力（桌面无抖音图标时主动点 `[3 '搜索']` → 全局搜索 `[11 '抖音']` 启动抖音），但在设置页仍误选 `蓝牙` 后陷入死循环未 `back`；在抖音直播页因 `500` token 预算按树序仅保留前 `14–16` 节点（被弹幕/福袋占满，遮掉右上角搜索入口）且未主动 `swipe_up` 离开直播间。
  3. **架构定论**：纯零样本 1.5B/3B 通用编号树规划在工程提速与零格式错后，真实多步成功率仍为 **0/2**；现阶段主线应继续坚持 **Hybrid 确定性状态机 + 1.5B 语义路由/相关性判断**，若后续探索通用 A11y 规划器，需重点解决：① GBNF 仅允许 `click` 作用在 `clk` 节点（过滤纯 `txt` 标题）；② 精简策略优先保留顶栏/底栏稳定导航控件而非高频刷新的直播弹幕；③ 使用多步轨迹 + `back`/`swipe_up` 脱困数据做专门 SFT。
- **清理与回归**：已停服 `llama-server`（`ps -A` 残留 `0`）、撤除全部 ADB 端口转发、关闭无障碍服务（`enabled_accessibility_services=null, accessibility_enabled=0`）、强停设置与抖音并恢复桌面 `com.miui.home`（结束电量 **`20%`**，温度 **`42.6°C`**）。`tools\start.cmd` 通过，`python -m py_compile scripts/exp_a11y_tree_planner.py` 通过，全量 `python -X utf8 -m unittest discover -s tests` 共 `235` 项（`234` 通过，`1` 项缺本地 `ui.xml` 跳过），`git diff --check origin/main HEAD` 通过。回滚可按相反顺序 `git revert` 本日志提交与 `3939629e33dda78b6f8685dd3ce2fe76ed6502ea`。

### 2026-12-26 17:32 +08:00｜Antigravity｜B04-Planner 第一阶段：通用前端升级 + AndroidControl/中文多步数据管线 + Colab 训练入口｜离线验收通过（待人工审阅样本后上 Colab）

- **基线与边界**：`feat/antigravity-vlm` 已快进同步最新 `origin/main`（`438f1aa`）；实现提交 `2d715d4f055a3912d8a7731869f0c7154e5d39e1`，本日志另提交，比较链接 [feat/antigravity-vlm → main](https://github.com/KBber/PocketGUI-VLM/compare/main...feat/antigravity-vlm?expand=1)。全程未碰小米 13 真机、未启动 Colab 训练，未改动 `social_agent.py`、`hybrid_agent.py`、`hybrid_intent.py`、`android/` 或 `log.md`。大体积原始分片与 `.jsonl` 保持在 `.gitignore` 忽略目录内，仓库仅追踪脚本、单元测试、`.gitignore`、本日志与 [data/b04_planner_manifest.json](../data/b04_planner_manifest.json)。
- **1. 通用前端升级（[scripts/exp_a11y_tree_planner.py](../scripts/exp_a11y_tree_planner.py)，零 App 硬编码）**：
  - **精细动态 GBNF (`build_action_grammar`)**：区分可点击节点集 `clk` 与可编辑节点集 `edt`；语法层物理锁定 `click` 仅允许 `clkid`、`type` 仅允许 `edtid`，当前屏无 `edt` 时语法自动禁用 `type`。
  - **导航优先通用剪枝 (`prune_ui_tree` + `select_budgeted_elements`)**：在 `≤500` token 预算内按通用几何与控件类型分级（Tier 0：编辑框 `edt` 及顶栏 `y<0.16H`/底栏 `y>0.86H` 稳定导航控件；Tier 1：中部主交互控件；Tier 2：短可读文本；Tier 3：高频滚动列表/弹幕项），裁剪后按空间顺序连续重编 `[0]..[K-1]`，彻底避免搜索框与返回键被弹幕挤出。
  - **历史状态差分 (`format_history_entry`)**：每步强制记录 `changed` / `unchanged` / `error(...)`，并导出统一 `PLANNER_SYSTEM_PROMPT` 与 `build_planner_messages` 供训练管线 1:1 复用。
- **2. 数据管线与门禁清单（[scripts/build_b04_planner_data.py](../scripts/build_b04_planner_data.py) + [data/b04_planner_manifest.json](../data/b04_planner_manifest.json)）**：
  - **开源底座**：经国内直连镜像 `hf-mirror.com` 探测并拉取 `ckg/AndroidControlParsed-20k`（MIT 协议，无图纯文本无障碍树 Parquet 分片：`train-00000-of-00006.parquet` 53.99 MB 仅用于训练集、`test-00000-of-00001.parquet` 35.87 MB 仅用于验证集），保证官方 Episode 级严格隔离。
  - **门禁核验（`gates_passed=true`, `leakage_hits=0`：`episode_overlap=0`, `prompt_overlap=0`, `eval_benchmark_overlap=0`）**：

| 切分 | 总步数 | 独立 Episode | 底座 / 中文占比 | `click` | `type` (≥8%) | `swipe_up` (≥10%) | `back` (≥8%) | `done` (≥8%) | Token P50 / P95 / Max |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `train` (`data/b04_planner_train.jsonl`) | `3,860` | `3,224` | `72.54%` / **`27.46%`** | `50.78%` (1960) | **`10.26%`** (396) | **`15.54%`** (600) | **`10.57%`** (408) | **`12.85%`** (496) | **`445 / 486 / 499`** |
| `val` (`data/b04_planner_val.jsonl`) | `300` | `271` | `70.00%` / **`30.00%`** | `49.00%` (147) | **`11.00%`** (33) | **`15.00%`** (45) | **`12.00%`** (36) | **`13.00%`** (39) | **`427 / 486 / 489`** |

- **3. 6 条代表性原始样本（供人工审阅，审核通过后再上 Colab）**：
  - 公共 `system`（SHA-256 `c7beb572bb176049...`，与 `exp_a11y_tree_planner.PLANNER_SYSTEM_PROMPT` 字节一致）：
    > `你是手机无障碍控件树多步规划助手。仅输出单步JSON动作：{"action":"click","id":n} | {"action":"type","id":n,"text":"词"} | {"action":"swipe_up"} | {"action":"back"} | {"action":"done","result":"结果"}。规则：click仅选clk编号，type仅选edt编号(输入并回车)；若历史出现unchanged/error或误入无关/弹窗/直播页，用back或swipe_up脱困；目标达成或已见目标信息立即输出done。`

  1. **样本 1 · 常规点击 (`zh_train_ep0034_set`, `est_tokens=329`)**：
     ```text
     [user]
     目标:请帮我查看手机内存扩展开关状态并结束
     包:com.miui.home
     历史:无
     控件:
     [0] 录音机|Text|clk
     [1] 计算器|Text|clk
     [2] 设置|Text|clk
     [3] 相机|Text|clk
     [4] 音乐|Text|clk
     [5] 搜索|Box|clk
     [6] 便签|Text|clk
     [7] 电话|Text|clk
     动作:
     [assistant]
     {"action":"click","id":2}
     ```
  2. **样本 2 · 中文搜索输入 (`zh_train_ep0127_feed`, `est_tokens=337`)**：
     ```text
     [user]
     目标:打开视频站，搜索“手机量化部署”，浏览相关内容并收藏后结束
     包:com.demo.videotube
     历史:1:click(3:视频站)->changed; 2:click(4:搜索)->changed
     控件:
     [0] 输入关键词搜索|Input|edt,clk,foc
     [1] 搜索|Text|txt
     [2] 返回|Img|clk
     [3] 猜你想搜|Text|txt
     动作:
     [assistant]
     {"action":"type","id":0,"text":"手机量化部署"}
     ```
  3. **样本 3 · 收藏已选中 → 上滑 (`zh_train_ep0042_savednext`, `est_tokens=366`)**：
     ```text
     [user]
     目标:打开短视频，搜索“极客桌面改造”，继续刷下一条未收藏的相关内容
     包:com.demo.shortvideo
     历史:1:type(1,"极客桌面改造")->changed; 2:click(4:首条视频)->changed
     控件:
     [0] 返回|ImgBtn|clk
     [1] 搜索|Btn|clk
     [2] 已选中，收藏256，按钮|Box|clk,sel
     [3] 极客桌面改造深度复盘：实测对比记录|Text|txt
     [4] 首页|Text|clk
     动作:
     [assistant]
     {"action":"swipe_up"}
     ```
  4. **样本 4 · 连续 `unchanged` → `back` 脱困 (`zh_train_ep0131_recover`, `est_tokens=375`)**：
     ```text
     [user]
     目标:查看手机内存扩展开关状态并结束
     包:com.android.settings
     历史:1:click(2:设置)->changed; 2:click(5:声音)->changed; 3:click(3:静音模式)->unchanged; 4:click(3:静音模式)->unchanged
     控件:
     [0] 返回|ImgBtn|clk
     [1] 声音与触感|Text|txt
     [2] 铃声设置|Box|clk
     [3] 静音模式|Btn|clk
     [4] 刷新列表|Btn|clk
     动作:
     [assistant]
     {"action":"back"}
     ```
  5. **样本 5 · 直播间/弹幕错误 → `swipe_up` (`zh_train_ep0109_live`, `est_tokens=425`)**：
     ```text
     [user]
     目标:打开笔记社区，搜索“轻量化视觉识别”，浏览相关内容并收藏后结束
     包:com.demo.notefeed
     历史:1:click(3:笔记社区)->changed; 2:click(4:弹幕)->error(target_missing)
     控件:
     [0] 搜索|Btn|clk
     [1] 正在直播 · 福袋倒计时30秒|Text|txt
     [2] 点击进入直播间|Btn|clk
     [3] 粉丝送出助力票|Text|txt
     [4] 前排围观打卡|Text|txt
     [5] 福袋倒计时28秒|Text|txt
     [6] 点关注领福利|Text|txt
     [7] 新人刚进直播间|Text|txt
     [8] 首页|Text|clk
     动作:
     [assistant]
     {"action":"swipe_up"}
     ```
  6. **样本 6 · 目标达成 → `done` (`zh_train_ep0004_save`, `est_tokens=373`)**：
     ```text
     [user]
     目标:打开音乐电台，搜索“开源机械臂”，浏览相关内容并收藏后结束
     包:com.demo.musicapp
     历史:1:type(1,"开源机械臂")->changed; 2:click(4:首条视频)->changed; 3:click(4:未选中，收藏128)->changed
     控件:
     [0] 返回|ImgBtn|clk
     [1] 搜索|Btn|clk
     [2] 已选中，收藏129，按钮|Box|clk,sel
     [3] 开源机械臂实测笔记：本地运行完整步骤|Text|txt
     动作:
     [assistant]
     {"action":"done","result":"已收藏开源机械臂相关内容"}
     ```

- **4. Colab 训练入口（[scripts/run_b04_planner.py](../scripts/run_b04_planner.py)）**：面向 Colab L4 (`bfloat16`, `ms-swift 4.x --tuner_type lora`)，内置 `assert_clean_base_model` 护栏严禁使用 `VL`/`pocketgui` 视觉权重；默认从干净原版 `Qwen/Qwen2.5-3B-Instruct` 起训并导出 `pocketgui-planner-3b-q4_0.gguf`，支持 `--model-size 1.5b` 从 `Qwen/Qwen2.5-1.5B-Instruct` 导出对照组 `pocketgui-planner-1.5b-q4_0.gguf`。
- **5. 离线回归与回滚**：`tools\start.cmd` 通过；`py_compile` 全部通过；新增 [tests/test_b04_planner.py](../tests/test_b04_planner.py) 7/7 通过；全量 `python -X utf8 -m unittest discover -s tests` 共 `242` 项（`241` 通过，`1` 项缺本地 `ui.xml` 跳过）；`git diff --check origin/main HEAD` 通过。回滚可按相反顺序 `git revert` 本日志提交与 `2d715d4f055a3912d8a7731869f0c7154e5d39e1`。当前停下等待人工审阅上述 6 条样本与清单，确认后再上 Colab L4 启动训练。

### 2026-12-26 18:55 +08:00｜Antigravity｜B04-Planner 第二阶段：Colab L4 满载训练导出 `pocketgui-planner-3b-q4_0.gguf` + 小米 13 OpenCL 真机双任务对比实测｜任务 1 破零 3 步跑通，任务 2 定位 `premature_done` 根因（L4 与手机均已释放）

- **基线与边界**：`feat/antigravity-vlm` 已对齐最新 `origin/main`（`2607659`）；本轮通用前端回退与 L4 GPU 调优提交 `b9b020b88e233ee4e26df388d3621c3f54a016cb`，本日志另提交，比较链接 [feat/antigravity-vlm → main](https://github.com/KBber/PocketGUI-VLM/compare/main...feat/antigravity-vlm?expand=1)。严守主线隔离：未改动 `social_agent.py`、`hybrid_agent.py`、`hybrid_intent.py`、`android/` 或 `log.md`，`--use-llm` 保持关闭，未更换主线默认权重，不提交 `.gguf`/大体积 `.jsonl`。
- **1. Colab NVIDIA L4 GPU 加速训练与 `Q4_0` 量化导出（L4 实例已释放，剩余活跃实例 0）**：
  - **硬件与环境**：Colab `NVIDIA L4 (22.03 GiB VRAM, 12 vCPU)`，`PyTorch 2.14.1+cu130`，`ms-swift 4.6.2`，`bfloat16`，`USE_HF=1 HF_XET_HIGH_PERFORMANCE=1`。
  - **干净基座与数据校验**：严格从干净原版 `Qwen/Qwen2.5-3B-Instruct` 起训（绝不使用视觉 SFT 权重），云端由 `scripts/build_b04_planner_data.py` 基于 `ckg/AndroidControlParsed-20k` 复现 `train=3,860 / val=300`（`gates_passed=true`, `leakage_hits=0`, 与 [data/b04_planner_manifest.json](../data/b04_planner_manifest.json) 分布 100% 一致）。
  - **GPU 满载加速调优**：`--tuner_type lora --lora_rank 16 --lora_alpha 32 --target_modules all-linear --attn_impl sdpa --gradient_checkpointing false --max_length 640 --per_device_train_batch_size 4 --per_device_eval_batch_size 8 --gradient_accumulation_steps 4 --dataloader_num_workers 4 --learning_rate 1e-4 --num_train_epochs 3 --eval_steps 120 --save_steps 120 --load_best_model_at_end true --metric_for_best_model eval_loss`（注：先试 `bs=8` 关 gradient checkpointing 仅超显存 114 MiB，切为 `bs=4×ga=4` + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 后等效 batch 保持 16 且全程稳定零 OOM）。
  - **算力与收敛曲线**：L4 GPU 利用率持续 **`96%–100%`**（显存 `15.84–16.33 / 22.03 GiB`，均速 `2.84 s/it`），3 epochs（726 步）总训练耗时 **`35m 5s`**，总计消耗约 **`2.36 CU`**（启动前 `367.74 CU` → 释放后 `365.38 CU`）：
    - Step 120 (ep 0.50)：`eval_loss = 0.1267`，`eval_token_acc = 95.53%`
    - Step 240 (ep 0.99)：`eval_loss = 0.1011`，`eval_token_acc = 96.57%`
    - Step 360 (ep 1.49)：`eval_loss = 0.09591`，`eval_token_acc = 96.81%`
    - **Step 480 (ep 1.99，自动锁定最优)**：**`eval_loss = 0.08941`**，`eval_token_acc = 96.87%`
    - Step 600 (ep 2.48)：`eval_loss = 0.09187`，`eval_token_acc = 96.93%`
    - Step 726 (ep 3.00)：`eval_loss = 0.09239`，`eval_token_acc = 97.17%`
  - **合并量化产物**：自动选取最低 `eval_loss` 的 `checkpoint-480` 合并 LoRA → FP16 GGUF（`5,886.42 MiB`）→ `llama-quantize Q4_0`（耗时 `16.3 s`）导出 **`pocketgui-planner-3b-q4_0.gguf`**（`1,738.41 MiB` / `1,822,857,952 bytes`, `4.71 BPW`），云端、本机与小米 13 三端 `sha256sum` 均为 `8bee975e59c932114ffe448d995508e3eedd601ade55b5ac6c0b34f939438de0`（本机归档于 gitignored `eval_logs/b04_planner_artifacts/`，校验完毕后立即删除 Colab L4 实例）。
- **2. 小米 13 Adreno 740 OpenCL 真机实测与基线对比（`fuxi` / 1080×2400）**：
  - **推理服务配置**：`scripts/start_phone_server.py --backend opencl --model pocketgui-planner-3b-q4_0.gguf --no-mmproj -ngl 99 -t 4 -c 2048 -np 1 --port 18084`（`16.50 s` 就绪，`PID=9380`，初始 `VmRSS=598.6 MB`，全程峰值 **`VmHWM=657.8 MB`**，收尾 `VmRSS=317.9 MB`；前端推理 `temperature=0.0, cache_prompt=False, max_prompt_tokens=500, clk/edt GBNF=ON`，零 App 硬编码；原始日志留本地 `eval_logs/b04_planner_x13_20261226/`）。
  - **同口径跨版本对比**：

| 实验版本 | 模型与后端 | 提示与约束 | 峰值 `VmHWM` | 单步耗时 | 任务 1（设置查 OS 版本） | 任务 2（抖音搜“端侧大模型”收藏） |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| 零样本 v1 | `pocketgui-3b-q4_0` CPU `-t 4` | 含坐标 `808–2000+` tok，无 GBNF | `3377.2 MB` | `20.4–90s+` | 失败 `10/10` (`416.2s`, 蓝牙循环) | 失败 `10/10` (多步 90s 超时) |
| 零样本 v2-A | 原版 `qwen2.5-1.5b` CPU `-t 4` | 无坐标 `≤500` tok + 5 动作 GBNF | `2074.4 MB` | `3.7–5.3s` | 失败 `10/10` (`id=0` 塌缩) | 失败 `10/10` (`id=0` 塌缩) |
| 零样本 v2-B | `pocketgui-3b-q4_0` OpenCL `-ngl 99` | 无坐标 `≤500` tok + 5 动作 GBNF | `805.9 MB` | `6.9–14.7s` | 失败 `10/10` (蓝牙 `ambiguous`) | 失败 `10/10` (进抖音后卡直播弹幕) |
| **B04-Planner 3B** | **`pocketgui-planner-3b-q4_0` OpenCL `-ngl 99`** | **无坐标 `≤500` tok + 精细 `clk/edt` GBNF + 导航优先剪枝 + 历史差分** | **`657.8 MB`** | **`8.8–14.9s`** | **成功 `3/10` (`45.6s`, 准确读出 `3.0.310.0` 并 `done`)** | 未达成（见下方 3 轮诊断：`stale_control`/`premature_done`） |

  - **任务 1 实测明细（冷桌面 → 打开设置，查看手机的 OS 版本号并结束，`status="done"`, 3 步, `45.6 s`, 零格式错）**：
    1. `Step 1`: `com.miui.home` (`nodes=55->18, clk=14, edt=0, real=412 tok, 14.29s`) → `{"action":"click","id":12}`（`设置`）→ `changed`, `ok`
    2. `Step 2`: `com.android.settings` (`nodes=90->12, clk=12, edt=0, real=349 tok, 11.91s`) → `{"action":"click","id":4}`（`我的设备`）→ `changed`, `ok`
    3. `Step 3`: `com.android.settings` (`nodes=61->12, clk=7, edt=0, real=387 tok, 14.91s`) → **`{"action":"done","result":"3.0.310.0"}`**（准确读出真机 HyperOS 版本号并正常终止）
  - **任务 2 实测明细与根因剖析（冷桌面 → 打开抖音，搜索“端侧大模型”，点进第一条相关视频并收藏后结束，均未真实完成收藏）**：
    - **Run 1（原始纯 `a11y_bridge` 无手势回退，`task2_douyin.json`，`10/10` 超步 `152.8s`）**：Step 1 `com.miui.home` `click(13:'搜索')` → Step 2 `com.android.quicksearchbox` `click(9:'抖音')` 2 步跨页启动抖音 → **Step 3 在抖音首页一击精准选中顶部 `click(9:'搜索')`**，但因 14.3s 推理期间动态视频流控件微变被 `a11y_bridge.click` 判 `stale_control` 拒点；Step 4 模型见历史 `error(stale_control)` 后主动输出 `swipe_up` 脱困，又连续 7 步被 `a11y_bridge.scroll` 判 `ambiguous_target` 拒滑。
    - **通用前端零硬编码修复（合入 `b9b020b`）**：① 为 `execute_action` 补充 `a11y_bridge` 失败时的通用 ADB 手势回退（`click`/`type` 聚焦→中心点 `adb input tap`，`swipe_up`→屏幕中线 `adb input swipe`，`back`→`keyevent 4`）；② 底栏导航几何区从 `0.86H` 放宽至 `0.78H`，防止桌面搜索条（`0.81–0.85H`）被顶部天气文本挤出 500 token 预算；③ 统一 `sig_before`/`sig_after` 为完整剪枝树签名，修复页面未变误报 `changed`；④ 增加 3 次通用空树转场重抓（防止把 App 冷启动黑屏空树喂给模型）。
    - **Run 2（补手势回退与 `0.78H` 后，`task2_douyin_v2.json`，5 步 `79.1s`，定性 `premature_done`）**：Step 1 `click(12:'搜索')` → Step 2 `type(15,"抖音")` 自动回车误跳 `com.android.browser` → **Step 3 在浏览器内自主点回 `quicksearchbox`** → **Step 4 点击 `click(9:'抖音')` 启动抖音** → Step 5 恰逢抖音冷启动瞬态空帧（`nodes=0`），模型过早输出 `done("completed")`。
    - **Run 3（补 3 次空树转场重抓 + `settle_s=2.2`，`task2_douyin_v3.json`，5 步 `79.3s`，定性 `wrong_app_premature_done`）**：Step 1 `click(12:'搜索')` → Step 2 `type(15,"抖音")` 再次因自动回车进入 `com.android.browser` → Step 3 浏览器加载页 `swipe_up` → Step 4 点中浏览器里的 `视频` 按钮 → Step 5 误把浏览器内“视频”页当成完成输出 `done("视频")`。
- **3. 设备收尾核验**：已通过 `start_phone_server.py --stop --port 18084` 停服并确认 `llama-server` 残留 `0`；`adb forward --remove-all` 后转发列表为空；`a11y_bridge.py disable` 后实测 `enabled_accessibility_services=null`、`accessibility_enabled=0`；强停设置/抖音/浏览器并恢复桌面 `com.miui.home/com.miui.home.launcher.Launcher`；收尾电量 **`85%`**（USB 供电）、温度 **`43.7°C`**。
- **4. 离线回归、风险与下一步（B04-v2）**：
  - **测试证据**：`cmd /c tools\start.cmd` 通过；`py_compile` 全部通过；[tests/test_b04_planner.py](../tests/test_b04_planner.py) 8/8 通过（新增通用 ADB 手势回退离线单测）；全量 `python -X utf8 -m unittest discover -s tests` 共 `243` 项（`242` 通过，`1` 项缺本地 `ui.xml` 跳过）；`git diff --check origin/main HEAD` 通过。
  - **风险与回滚**：改动严格限定在独立实验脚本与单测（`scripts/exp_a11y_tree_planner.py`、`scripts/run_b04_planner.py`、`tests/test_b04_planner.py`），零影响主流程；回滚可按相反顺序 `git revert` 本日志提交与 `b9b020b88e233ee4e26df388d3621c3f54a016cb`。
  - **下一步 B04-v2 数据与前端改进建议**：① 在系统全局搜索页训练样本中强化“已见目标 App 图标直接 `click`，禁止用 `type+回车` 误跳浏览器”以及“误入 `com.android.browser` 等非目标包立即 `back` 退出”；② 增加严格 `done` 负样本（空树、非目标 App、或未见目标态如 `已收藏` 时严禁输出 `done`）；③ 若需更低单步延迟（当前 OpenCL `~12–14s/step`），可加跑 `run_b04_planner.py --model-size 1.5b` 对照组对比速度与规划精度。

### 2026-12-26 19:40 +08:00｜Antigravity｜B04-v2 阶段：P0 数据泄漏与模板捷径根治 + 执行边界加固 + P1 离线泛化评测与 Prefill 消融（本机 CPU 评测于 250/300 按指令暂停并存档）

- **基线、成果保留与边界**：`feat/antigravity-vlm` 已核对 `origin/main`（`2607659`）；本轮代码与文档提交 `fd4929050d361a1e93b3864411fccca2d7c2e225`，本日志另提交，比较链接 [feat/antigravity-vlm → main](https://github.com/KBber/PocketGUI-VLM/compare/main...feat/antigravity-vlm?expand=1)。完整保留现有 B04-v1 3B GGUF（`eval_logs/b04_planner_artifacts/pocketgui-planner-3b-q4_0.gguf`）、全部小米 13 真机轨迹与 v1 数据备份（`eval_logs/b04_v1_data_backup/`）。全程未启动新训练、未申请 Colab、未连接手机，未改动 `android/`、`a11y_bridge.py`、`hybrid_*.py`、`social_agent.py`、`log.md` 或其他 Agent 日志。
- **1. P0 独立审计复核与 B04-v2 数据管线重构（[scripts/build_b04_planner_data.py](../scripts/build_b04_planner_data.py)、[data/b04_planner_manifest.json](../data/b04_planner_manifest.json)）**：
  - **独立复核 v1 缺陷**：精确复现总负责人指出的两项严重缺陷——① 去除 `ac_train_`/`ac_val_` 前缀后，AndroidControl 存在 **`49` 个原始 Episode 重叠**（涉及 `51/210` 英文验证样本；精确目标相同达 `58/210`）；② 中文 1,060 条训练样本仅 `14` 种 `(cls, flags)` 排列签名，仅靠布局排列查表即可命中 **`86/90`（`95.56%`）** 中文验证样本。
  - **B04-v2 修复后门禁实测（`train=4,000 / val=300`，`en 65% / zh 35%`，`gates_passed=true`）**：
    - `raw_episode_overlap = 0`、`goal_exact_overlap = 0`、`goal_near_dup_overlap = 0`（Jaccard ≥ 0.85 跨集检测）、`prompt_overlap = 0`、`eval_benchmark_overlap = 0`、`template_family_overlap = 0`（Train 8 族 vs Val 8 族完全互斥）。
    - 中文唯一 `(cls, flags)` 布局签名从 `14` 升至 **`1,187`**（引入 5 类布局拓扑、随机目标位置/ID 重映射、干扰节点与同屏多目标反事实）；Layout-Only 简单查表基线中文准确率从 `95.56%` 压降至 **`19.05%`**（Target Acc **`0.0%`**，总验证集 Exact Match **`22.0%`**）。
    - 全面覆盖 5 类「禁止提前 `done`」负样本（Train `539` / Val `41`：`empty_tree` `114/9`、`wrong_app` `144/11`、`search_incomplete` `80/6`、`not_saved` `76/6`、`consecutive_failures` `125/9`）及异常恢复样本（Train `463` / Val `35`）；动作分布均衡（`click 47% / swipe_up 16% / back 14% / done 12% / type 11%`）；估 Token P50/P95/Max = Train `472/487/498`、Val `472/486/490`。
    - 预留 Cursor 真实脱敏控件树接口 `--real-trees-jsonl`（`schema_version="b04_real_tree_v1"`，强校验 `sanitized=true` 与手机号/邮箱 PII 拦截，支持 `raw_xml` 或 `nodes`）。
  - **P0.4 Checkpoint 选择修复（[scripts/run_b04_planner.py](../scripts/run_b04_planner.py)）**：彻底移除 `os.path.getmtime` 猜选逻辑，改为 `resolve_best_checkpoint()` 严格从 `trainer_state.json` 读取 `best_model_checkpoint` 与 `best_metric` 并校验 `adapter_config.json` + 非空权重文件，完整写入 `weight_provenance` 溯源链。
- **2. 执行边界安全加固（[scripts/exp_a11y_tree_planner.py](../scripts/exp_a11y_tree_planner.py)）**：
  - `stale_control` / `ambiguous_target` / `target_missing` / `node_not_clickable` / `disabled_control` 严格禁止回退到旧坐标 `adb input tap`（防止动态流误点高危控件）；
  - `_input_text_generic(..., submit_enter=False)` 彻底分离输入与提交，避免 `type` 自动回车误跳浏览器；
  - `run_task_loop` 预留 `done_verifier` 外部验证钩子（内置 `default_done_verifier` 拦截空树/空结果，拒绝时写入 `done_rejected:<reason>` 继续规划）；增加稳定前缀布局与 `--cache-prompt` 开关（默认 `False`）。
- **3. P1 现有 B04-v1 3B GGUF 离线泛化评测 & Prefill 消融（[eval/eval_b04_planner.py](../eval/eval_b04_planner.py)、[eval/bench_b04_prefill_ablation.py](../eval/bench_b04_prefill_ablation.py)、[docs/b04_v2_plan.md](../docs/b04_v2_plan.md)）**：
  - **离线泛化评测（已存档于本地忽略目录 `eval_logs/b04_v2_offline_eval_20261226/`）**：
    - Layout-Only 基线（全量 300 条）：Action Acc `25.33%`、Target Acc `11.49%`（中文 `0.0%`）、Exact Match `22.00%`（中文 `19.05%`）、Recovery Acc `20.00%`；ID 扰动 120 条：Exact Match `13.33%`、Target Acc `1.41%`。
    - B04-v1 3B GGUF（本机 CPU 8 线程 `llama-server.exe`，`--prompt-mode v1`，`clk/edt` GBNF，`cache_prompt=False`，按用户指令于 **`250/300`** 处暂停并停服清零，严禁外推未跑项）：Action Acc **`60.40%`**、Target Acc **`52.82%`**、Exact Action Match **`46.80%`**、False Done Rate **`12.00%`**、单条 P50 `3,476.1 ms`。证实模型显著优于布局基线（具备真实语义理解），但也证实此前 `96.87% token_acc` 严重虚高且 `12.0%` 误完成率直接对应真机 `premature_done`。
  - **Prefill 预算与目标控件保留率静态实测（`500 / 350 / 250` Token）**：
    - `500` tok（完整 Prompt）：Eval 目标保留率 **`100.0%`**（`6.92` 节点）、真实 AndroidControl 200 屏 **`82.5%`**（`6.87` 节点）；
    - `350` tok（未压缩长 Prompt）：平均仅剩 `1.48` 节点，目标保留率骤降至 **`23.56%`**（真实 AC **`28.0%`**）；
    - `250` tok（精简 Compact Prompt + 近 2 步历史）：P50 仅 **`232.0` tok**，反留 `4.30` 节点，目标保留率反超至 **`74.14%`**（中文 **`92.45%`**，真实 AC **`58.0%`**）。
    - 结论：降 Prefill 必须采用「**精简稳定前缀 Prompt (~60 tok) + `350` 预算 + `cache_prompt=on`**」，切忌带长 Prompt 硬砍 350。
- **4. 回归测试、阻塞项与回滚**：
  - **测试结果**：`cmd /c tools\start.cmd` 通过；6 个脚本/评测/测试文件 `py_compile` 通过；[tests/test_b04_planner.py](../tests/test_b04_planner.py) **`12/12`** 通过；全量 `python -X utf8 -m unittest discover -s tests` 共 **`247`** 项（`246` 通过，`1` 项缺本地 `ui.xml` 跳过）；`git diff --check origin/main HEAD` 通过；本地 `llama-server` 残留 `0`。
  - **阻塞项**：① 本机 Ollama 附带的 `llama-server.exe` 为纯 CPU 编译版（无法启用 RTX 3050 CUDA），因此 B04-v1 最后 50 条 clean、120 条 ID 扰动与实测 `llama-server` Prefill 延迟消融已按指令暂停（脚本已补 `--checkpoint-dir` 断点续跑），待配好 CUDA 版 `llama-server` 或统一安排 GPU/真机算力后补全；② B04-v2 真实脱敏控件树待 Cursor 交付后经 `--real-trees-jsonl` 接入再统一排期 Colab 训练。
  - **回滚方式**：按相反顺序 `git revert` 本日志提交与 `fd4929050d361a1e93b3864411fccca2d7c2e225`（主流程代码零改动）。

### 2026-12-28 19:05 +08:00｜Antigravity｜B04-v2 训练前检查、Colab L4 训练/公平对照/Prefill 消融就绪与执行边界加固（严格零本机模型执行，等待 Colab L4）

- **最高优先级执行约束落地（严禁本机模型实验）**：已在 [scripts/run_b04_planner.py](../scripts/run_b04_planner.py)、[eval/eval_b04_planner.py](../eval/eval_b04_planner.py) 与 [eval/bench_b04_prefill_ablation.py](../eval/bench_b04_prefill_ablation.py) 全部加入 Windows 本机模型执行硬拦截（非 `--dry-run` / `--offline-only` 下禁止本机运行或访问本机 `localhost/127.0.0.1` 推理服务），本轮全程零模型加载、零本机 `llama-server`、零自申请 Colab、零连接手机。保留 `d35a1a3`、旧 B04-v1 权重、原始轨迹及 250 条阶段性结果，未触碰 `android/`、`a11y_bridge.py`、Hybrid/社媒语音模块、`log.md` 或 `main`。
- **1. 任务一：B04-v2 训练前检查与跨版本防泄漏审计**：
  - 保留 `data/b04_planner_train.jsonl`（4,000 条）与 `data/b04_planner_val.jsonl`（300 条，SHA-256 `bcd006f2ad8f40521ce0414ba43a0a59a9ba8802009d39db9a36c210bc0f5686`）；`v2_train` vs `v2_val` 复核：`raw_episode_overlap=0`、`goal_exact_overlap=0`、`goal_near_dup_overlap=0`、`prompt_overlap=0`、`template_family_overlap=0`；Layout-Only 中文 Exact Match `19.05%`（Target Acc `0.0%`）。
  - **新增 `v1_train`（3,860 条）vs `v2_val`（300 条）交叉审计（`--v1-train-jsonl`）**：`raw_episode_overlap=0`、`prompt_overlap=0`、`template_family_overlap=0`；仅检出 **`2` 条英文 AndroidControl 目标字符串精确相同**（`val#82` `ac_214`、`val#131` `ac_3117`）及 **`5` 条英文近重复**（中文 0 交叉）。评测器已自动补充 `model_excluding_v1_exact_goals` 剔除子集指标，不改动锁定 300 条验证集且确保新旧对照完全公平。
  - **断点续跑防串用加固**：[eval/eval_b04_planner.py](../eval/eval_b04_planner.py) 逐条持久化 `sample_id`、`data_sha256`、`model_tag`、`model_sha256`、`inference_config` 及 `config_fingerprint`；续跑时若数据、模型或任意推理参数变化直接抛出 `ValueError` 拒绝复用旧预测。
- **2. 任务二 & 任务三：Colab L4 训练与公平对照管线就绪**：
  - [scripts/run_b04_planner.py](../scripts/run_b04_planner.py) 默认切换至 B04-v2 配置：干净 `Qwen/Qwen2.5-3B-Instruct` 基座、LoRA `r=16 / a=32`、BF16 + SDPA、`bs4×ga4`、`lr=1e-4`、**默认 2 Epochs**、`eval_steps=100`、`save_steps=100`、`save_total_limit=6`（保留全部中间 checkpoint）；导出独立命名 **`pocketgui-planner-v2-3b-q4_0.gguf`**；支持 `--export-checkpoint` 按独立动作指标覆写导出节点，并记录完整 `training_curve`、`train_wall_sec`、峰值显存、CU 前后差值（`--cu-before/--cu-after`）、SHA-256 与 `weight_provenance`。
  - [eval/eval_b04_planner.py](../eval/eval_b04_planner.py) 新增严格 `--compare <v1.json> <v2.json> [--compare-out <md>]`：强校验双方 `eval_data_sha256`、`eval_n=300`、`perturb_n=120`、`use_grammar` 完全一致（禁止拼接旧 250 条结果），输出全量指标、中英文分组、ID 扰动前后、5 类失败切片与阶段门禁（`Action≥80% / Target≥75% / Exact≥70% / False Done≤3% / ID 下降≤10pp`）自动核验表。
- **3. 任务四：Prefill 上下文消融升级与静态保留率实测**：
  - [eval/bench_b04_prefill_ablation.py](../eval/bench_b04_prefill_ablation.py) 已将 `350` Token 档位切换为精简 `PLANNER_SYSTEM_PROMPT_COMPACT`（近 3 步历史），与 `500` 完整 Prompt、`250` 精简 Prompt（近 2 步历史）、`cache_prompt` 开关及 `stable` vs `unstable` 前缀构成完整 Colab 消融矩阵，并统计目标保留率、动作准确率、Prefill 耗时与缓存加速比（明示 Colab 速度仅用于相对对比，不替代真机验收）。
  - **静态目标控件保留率实测（`--offline-only --prompt-mode v2`）**：
    - `500` 完整 Prompt：Val P50 `472.0` tok / `6.92` 节点 / 目标保留率 **`100.0%`**；原始 AC 120 屏 `83.33%`；
    - **`350` 精简 Prompt（核心甜点）**：Val P50 **`296.5` tok（-37.2%）** / `6.92` 节点 / 目标保留率 **`100.0%`**（EN `100%` / ZH `100%`）；原始 AC 120 屏 P50 `328.0` tok / `7.38` 节点 / 目标保留率 **`87.50%`**（反超 500 完整 Prompt）；
    - `250` 精简 Prompt：Val P50 `232.0` tok / `4.30` 节点 / 目标保留率 `74.14%`（EN `66.12%` / ZH `92.45%`）；原始 AC 120 屏 `64.17%`。
- **4. 任务五：执行边界 `done` 验证加固与 Cursor C09 接口预留**：
  - [scripts/exp_a11y_tree_planner.py](../scripts/exp_a11y_tree_planner.py) 新增 `DonePolicy` 与 `make_done_verifier()` 并升级 `default_done_verifier`：拦截空树、空/占位结果、错误应用（含未请求时的浏览器/桌面包名）、未验证收藏态（目标含收藏但屏幕未见 `已收藏/取消收藏/sel/chkd`）及无屏幕证据支撑的 `done`；继续保持输入与提交分离（`submit_enter=False`）及过期控件禁止盲目坐标回退。
  - 新增 `@runtime_checkable class C09ExecutionAdapter(Protocol)`（`dump_active_tree` / `execute_action` / `verify_done`），在 `run_task_loop(..., c09_adapter=...)` 预留 Cursor C09 执行与回读验证接入点。
- **5. 离线回归测试与待触发 Colab L4 事项**：
  - **测试结果（零模型加载）**：[tests/test_b04_planner.py](../tests/test_b04_planner.py) **`14/14`** 通过；全量 `python -X utf8 -m unittest discover -s tests` 共 **`249`** 项（`248` 通过，`1` 项缺本地 `ui.xml` 跳过）；`eval/bench_b04_prefill_ablation.py --offline-only`、`eval/eval_b04_planner.py --dry-run`、`scripts/run_b04_planner.py --model-size 3b --dry-run` 均通过。
  - **等待用户提供并确认 Colab L4 后执行**：① 核实 GPU（NVIDIA L4）与环境；② 跑 `run_b04_planner.py --model-size 3b --epochs 2` 导出 `pocketgui-planner-v2-3b-q4_0.gguf`；③ 同环境重评 B04-v1 与 B04-v2（300 Val + 120 ID 扰动）并生成 `--compare` 报告；④ 跑 `bench_b04_prefill_ablation.py`（500/350/250 × cache_prompt × stable/unstable prefix）。

### 2026-12-28 19:55 +08:00｜Antigravity｜B04-v2 3B Colab L4 正式训练、v1 vs v2 公平对照与 Prefill 消融完成

- **执行环境与约束核验**：全程通过 `agy-colab-panel` 插件在 **Colab NVIDIA L4**（`23,034 MiB VRAM`、`12 vCPU`、`252.9 GB` 磁盘、`PyTorch 2.14.1+cu130`、`CUDA True`、`llama.cpp` L4 `sm_89` CUDA 编译）执行，本机零模型加载、零本地推理、零手机连接、未改 `main`/`log.md`/`android/`/Hybrid/社媒语音模块。`CU` 余额 `365.3814 → 363.2668`（训练 + 全量对照 + 消融总计消耗 **`2.11 CU`**）。
- **1. 任务二：B04-v2 3B 训练曲线与权重溯源**：
  - 基座：`Qwen/Qwen2.5-3B-Instruct`（干净文本基座），LoRA `r=16 / a=32`、`BF16`、`SDPA`、`bs4×ga4`、`lr=1e-4`、`2 Epochs`（500 步，`eval/save_steps=100`，`save_total_limit=6`），耗时 **`1,828.9 s`（30.5 min）**，显存峰值 `17.2–17.9 GiB`。
  - 验证曲线（单调收敛无过拟合）：`Step 100` `eval_loss=0.1353`（`token_acc=95.27%`）→ `Step 200` `0.1188`（`95.69%`）→ `Step 300` `0.1128`（`96.14%`）→ `Step 400` `0.1126`（`95.99%`）→ **`Step 500` `0.109607`**（`96.14%`）。
  - 严格按 `trainer_state.json`（SHA-256 `fe5dba4e...`）锁定最佳 **`checkpoint-500`**（adapter SHA-256 `3904beab...`），合并并量化导出独立产物 **`pocketgui-planner-v2-3b-q4_0.gguf`**（`1,738.41 MiB` / `1,822,857,952 bytes`，SHA-256 **`f8c8826c9e7f29ec3f7ecc4fd3ad264682547756e681c8247ae13980de616cf7`**）；未覆盖旧 B04-v1 权重（已归档至 HF `asas2026/PocketGUI-VLM-3B-GGUF` `b04_v1/pocketgui-planner-3b-q4_0.gguf`，SHA-256 `8bee975e...`）。
- **2. 任务三：B04-v1 vs B04-v2 同环境公平对照（统一 300 Val + 120 ID 扰动，L4 CUDA，GBNF=ON，`temperature=0.0`，验证集 SHA-256 `08ad3142...`）**：
  - **总表**：
    - `Action Accuracy`：`59.67%` → **`65.67%`**（`+6.00 pp`，未达 ≥80% 建议目标）
    - `Target Accuracy`：`54.02%` → **`56.90%`**（`+2.88 pp`，未达 ≥75% 建议目标）
    - `Exact Action Match`：`46.00%` → **`54.67%`**（`+8.67 pp`，未达 ≥70% 建议目标）
    - `False Done Rate`：`14.02%` → **`1.14%`**（`-12.88 pp`，**达标 ≤3% PASS**）
    - `Recovery Accuracy (Exact)`：`14.29%` → **`57.14%`**（`+42.85 pp`）
    - `ID 扰动 (n=120)`：v2 扰动前/后 Target Acc **`63.38% → 63.38%`（`0.00 pp`）**、Exact Match **`57.50% → 55.83%`（`-1.67 pp`）**（**达标 ≤10pp PASS**）
  - **中英文分组（核心归因）**：
    - **中文（n=105）**：Action `48.57% → 75.24%`（`+26.67 pp`）、Target **`60.38% → 81.13%`**（`+20.75 pp`）、Exact **`40.95% → 75.24%`**（`+34.29 pp`）、False Done **`22.11% → 0.00%`**（零误完成！）、Recovery `14.29% → 57.14%`；结合 ID 扰动零掉点，证实已具备真实中文控件树语义规划能力而非布局捷径。
    - **英文（n=195，占验证集 65%）**：Action `65.64% → 60.51%`、Target `51.24% → 46.28%`、Exact `48.72% → 43.59%`（False Done `9.47% → 1.78%`）。未达总分 80/75/70% 的主要原因为：① v1 曾含 49 个原始 Episode 泄漏，v2 为 100% 零泄漏；② 中文系统 Prompt + 无坐标长树下，2,600 条英文 AndroidControl（2 epochs）仍未充分覆盖复杂英文指令与同名控件消歧。
  - **5 类禁止提前 `done` 失败切片（v2 全线 0.00% False Done）**：
    - `empty_tree` (n=9)：`11.11% / 0.00%` → **`0.00% / 100.00%`**
    - `wrong_app` (n=11)：`9.09% / 0.00%` → **`0.00% / 18.18%`**（零误完成，但脱困动作仍偏保守）
    - `search_incomplete` (n=6)：`83.33% / 16.67%` → **`0.00% / 100.00%`**
    - `not_saved` (n=6)：`0.00% / 83.33%` → **`0.00% / 100.00%`**
    - `consecutive_failures` (n=9)：`0.00% / 22.22%` → **`0.00% / 33.33%`**
- **3. 任务四：Colab L4 Prefill & `cache_prompt` 消融（相对对比，不替代真机延迟验收）**：
  - `500` 完整 Prompt + `stable` 前缀：`cache_prompt=off` `prompt_n=340.7 / prompt_ms P50=51.0 ms` → `cache_prompt=on` `cache_n=225.9`（66.3% 命中）`prompt_ms P50=27.6 ms`（**`1.85×` Prefill 加速**，输出一致性 `96.67%`，目标保留率 `100.0%`）。
  - `stable` vs `unstable` 前缀（500 + `cache_on`）：`stable` 命中 `225.9` tok（重算 `114.8` tok，`27.6 ms`）；`unstable` 仅命中 `184.9` tok（重算 `155.8` tok，多算 35.7% Prefill token）。
  - `350` 精简 Prompt + `cache_on`：`prompt_n=33.5`、`cache_n=198.4`（85.6% 命中，**`1.64×` Prefill 加速**，目标保留率 `100.0%`）；`250` 精简 Prompt 目标保留率降至 `75.0%`（`1.50×` 加速）。注：未用精简系统 Prompt 训练的 v2 权重在 350/250 下 decode token 略偏长，因此**当前即插即用最优配置为 `500 完整 Prompt + stable 前缀 + cache_prompt=on`**；若要启用 `350` 精简 Prompt，需在下一轮训练中对齐系统 Prompt。
- **4. 产物存档与实例释放**：经用户授权，已将 `pocketgui-planner-v2-3b-q4_0.gguf`（`1,738.41 MiB`，SHA-256 `f8c8826c9e7f29ec3f7ecc4fd3ad264682547756e681c8247ae13980de616cf7`）、`b04_planner_v2_meta.json`、`SHA256SUMS.txt` 及 `eval/` 对照与消融报告备份至 HF `asas2026/PocketGUI-VLM-3B-GGUF` 的 `b04_v2/` 目录（校验 SHA-256 一致），并已释放 Colab L4 实例 `runtimes/r-8a6ea2dd-f7b6-4403-ac1a-ced3246fee1c`。

### 2026-12-29 21:30 +08:00｜Antigravity｜Session B 小米 13 Adreno 740 OpenCL 实机 Prefill 消融、B04-v2 端到端交替实跑与剪枝深挖｜延迟达标、零误完成、定位 3 项端到端根因（手机已清场）

- **口径与溯源（`main@5f2ae33`，原始日志留本地忽略目录 `eval_logs/session_b_20261229/`）**：
  - 设备：小米 13（`fuxi` / `1080×2400` / Android 16 / `OS3.0.310.0.WMCCNXM`），桥 `v0.3.1`（`versionCode=12`, `pid=18932`）；`llama.cpp` `2af3213` OpenCL（`--no-mmproj -ngl 99 -t 4 -c 2048 -np 1 --port 18084`），机内 `pocketgui-planner-v2-3b-q4_0.gguf` SHA-256 `f8c8826c...` 核验一致；本机零模型运行，经 `--adb-forwarded-phone` 门禁放行。
  - 清场核验：温度达 `45.8°C` 触发 `thermal_stop` 自动中止后续轮次并清场（`llama-server` 残留 `0`、ADB 转发清空、无障碍关闭、原输入法不变、回桌面 `com.miui.home`，收尾电量 `83%`）。
- **1. Stage 3 · 小米 13 Adreno 740 OpenCL Prefill & `cache_prompt` 消融（`--prompt-mode v2 --budgets 500 350 --sessions 1 --steps-per-session 5`，峰值 `VmHWM=704.2 MB`，温升 `40.2°C → 41.3°C`）**：

| 配置 | `prompt_n` 均值 | `cache_n` 均值 | Prefill P50 (ms) | Decode P50 (ms) | Wall P50 / P90 (ms) | Prefill 占比 | 动作准确率 | `on/off` 一致性 |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: |
| `500_cache_off_stable` | `335.4` | `0.0` | `10,955.8` | `663.1` | `11,636.7 / 11,912.4` | `93.52%` | `60.0%` | — |
| **`500_cache_on_stable`** | **`137.8`** | **`197.6`** | **`5,219.3`** | `678.8` | **`5,921.4 / 6,217.6`** | `87.13%` | `60.0%` | **`100.0%`** |
| `500_cache_on_unstable` | `157.4` | `178.0` | `5,519.6` | `668.5` | `6,301.4 / 6,999.9` | `86.25%` | `80.0%` | — |
| `350_cache_off_stable`（精简 Prompt） | `234.0` | `0.0` | `7,721.0` | `825.4` | `8,735.9 / 10,390.9` | `89.34%` | `20.0%` | — |
| `350_cache_on_stable`（同屏高命中） | `1.0` | `233.0` | `182.9` | `808.6` | `1,055.8 / 1,375.5` | `16.63%` | `20.0%` | `100.0%` |

  - 结论：`500 + stable + cache_prompt=on` 在真机实现 **`2.10×`** Prefill 提速，单步 Wall P50 从 `11.64 s` 压降至 **`5.92 s`** 且输出一致性 **`100%`**；`350` 精简 Prompt 因 v2 权重未对齐训练导致准确率骤降至 `20%`，确证必须在 B04-v3 训练时统一对齐。
- **2. Stage 4 · B04-v2 端到端交替实跑（`--runtime-adapter --enable-llm-execution --telemetry --steps-jsonl`，峰值 `VmHWM=742.6 MB`）**：
  - **延迟与安全**：`v2-cache-on`（26 步）单步 Wall P50 **`7.02 s`** / P95 `9.41 s`（Prefill P50 **`5.73 s`**）vs `v2-cache-off`（16 步）Wall P50 **`12.87 s`** / P95 `13.95 s`（Prefill P50 **`12.22 s`**），多步实机提速 **`1.83×`**；全程 **`False Done = 0/42`**、**`stale_control = 0`**、**`log_withheld = 0`**。
  - **完成率**：任务 1（设置查 OS 版本）`v2-cache-on` `0/2`（8 步 `84.5 s / 58.8 s`）、`v2-cache-off` `0/2`（8 步 `124.6 s / 125.0 s`）；任务 2（抖音搜「端侧大模型」收藏）`v2-cache-on` `0/1`（10 步 `152.4 s`，结束后 `45.8°C` 触发 `t2-off-r01` 温控止损）。
- **3. 离线剪枝与模型根因深挖（零手机接触）**：
  1. **长 System Prompt + 500 预算把关键目标裁出窗口**：`v2` System Prompt 占 `231 tok`（vs `compact` 仅 `62 tok`），小米 13 桌面 `19` 节点仅留 `15` 个（`设置` 在 `p=3` 末尾被裁掉，顶部天气组件独吃 `5` 节点/`78 tok`）；历史到 4 步时，设置/抖音仅剩 `8–10` 节点；抖音因底栏 `p=0` 阈值放宽至 `0.78H` 叠加重复标签（如 `"经验，按钮/经验"` 占 `16–22 tok`），导致整屏 `25` 个 `p=0` 挤掉视频正文与收藏按钮。
  2. **B04-v2 过度发 `back`（24/42 步 = `57%`）**：桌面不见 `设置`/`抖音` 时未点 `[10] 搜索`，而是连续 3 步发 `back`（均被 `back_on_home` 安全拦截，第 4 步由 C09 `relaunch` 救起）。
  3. **B04-v3 Go / No-Go 结论**：端侧 OpenCL 速度与安全层已达标，但当前 B04-v2 权重不上线；待完成 [docs/session_b_findings_and_plan.md](../docs/session_b_findings_and_plan.md) 中的工程修复（账号 ID 脱敏、`relaunch` 竞态、竖向滚动过滤、抖音非可编辑联想行消歧、剪枝去重压缩与底栏阈值收回）并补足复洗真实树 + 反桌面 `back` 样本后，再在确认的 Colab L4 上统一对齐 `compact` 前缀训练 B04-v3。

### 2026-12-30 20:22 +08:00｜Antigravity｜Batch C · B04-v3 数据构建、Colab L4 3-Epoch 训练与 `compact` 离线评测｜真实树 `90.38%` Exact / `0.00%` 误完成 / `0.00%` 桌面误返回（L4 已释放）

- **同步基线与数据构建（`origin/main@2f98627`，含 PR #15 `feat/b04-v3-data` `d06565d`）**：
  - 按 Batch C 指令运行 `scripts/build_b04_planner_data.py`（`--prompt-mode compact --history-vocab v3 --max-prompt-tokens 400 --real-train-repeat 2 --train-size 4000 --val-size 300`，合入 Batch B `combined_real_trees_{train,heldout}.jsonl` 与 AndroidControl `train-00000-of-00006.parquet` / `test-00000-of-00001.parquet`）：
    - `data/b04_planner_train.jsonl`：`n=4,140`（`cursor_real_tree=280` [2×]、`zh_domestic=1,345`、`android_control=2,515`；中文 `39.25%` / 英文 `60.75%`；动作 `click 47.05% / type 10.82% / swipe_up 16.33% / back 14.15% / done 11.64%`；token P50/P95/Max `324.0 / 385.0 / 391`），SHA-256 `964c6e20824b296dba93073c50f76b37081a48db5edb0f9048d382e7a75cd220`。
    - `data/b04_planner_val.jsonl`：`n=300`（`cursor_real_tree=52`、`zh_domestic=82`、`android_control=166`；中文 `44.67%` / 英文 `55.33%`；动作 `click 47.0% / type 11.0% / swipe_up 16.0% / back 14.0% / done 12.0%`；token P50/P95/Max `332.5 / 384.0 / 391`），SHA-256 `e95d419c341ac5d312ac9f585ebcc22ecdd2937f2c0ff6d0d22aba189ca5c1db`。
    - Manifest（`data/b04_b04_planner_manifest.json`，SHA-256 `e1187789db09c33d8c38b2d4f0c8c4f64e6da1e9784a6aa3fc9abfea01603086`）：`gates_passed=true`、`leakage_hits=0`、`raw_episode_overlap=0`、`goal_exact_overlap=0`、`goal_near_dup_overlap=0`、`template_family_overlap=0`、`home_back_labels=0`；Layout-Only 基线总 Exact `23.33%`（`zh 24.63%` / `en 22.29%`）。
  - 预校验与路径提示：`scripts/build_b04_planner_data.py` 默认写出 `data/b04_b04_planner_manifest.json`，而 `scripts/run_b04_planner.py` 默认读取 `data/b04_planner_manifest.json`；显式传入 `--manifest data/b04_b04_planner_manifest.json` 执行 `scripts/run_b04_planner.py --version-tag v3 --epochs 3 --eval-steps 50 --save-steps 50 --validate-only` 返回 `"ok": true, "errors": []`。
- **Colab L4 训练与权重溯源（经用户确认授权开启，仅在云端运行）**：
  - 实例 `runtimes/r-1f9c0810-9b8b-4687-9a03-6c59bb5bcbe0`（NVIDIA L4 24GB、`torch 2.14.1+cu130`、`ms-swift 4.6.2`、`transformers 5.24.1`、`peft 0.22.0`、`llama.cpp 2fead039`）。
  - 基座 `Qwen/Qwen2.5-3B-Instruct`，`compact` 系统 Prompt（SHA-256 `5704a9a1...`）+ `v3` 历史 + `400` token 预算，LoRA `r=16 / alpha=32 / dropout=0.05`，`bf16`，`bs=4 × ga=4`，`lr=1e-4` cosine，`weight_decay=0.1`，`3 epochs`（`777 steps`），`eval_steps=50`、`save_steps=50`、`save_total_limit=16`，训练耗时 `2,464 s`（峰值显存 `17.31 GiB`）。
  - 验证曲线（`eval_loss / eval_token_acc`）：Step 50 `0.2060 / 92.20%` → 150 `0.1289 / 95.76%` → 250 `0.1148 / 96.30%` → 350 `0.1038 / 96.50%` → **500 `0.09980 / 96.86%`（最优）** → 600 `0.1076` → 777 `0.1079 / 96.95%`。
  - 严格按 `trainer_state.json` 的 `best_model_checkpoint` 选中 **`checkpoint-500`**（`trainer_state_sha256=c6a75256...`、`adapter_weight_sha256=7212b4b0...`），合并并量化导出 **`pocketgui-planner-v3-3b-q4_0.gguf`**（`1,738.41 MiB`，`1,822,857,952 bytes`，SHA-256 `b8e5470ab59058ca5a830ac05babf526bb5973be85c89a5bf3bd7006a0b8dee8`）。
- **Colab L4 CUDA 离线评测（`eval/eval_b04_planner.py --prompt-mode compact`，`n=300` clean + `n=120` ID 扰动，`use_grammar=true`，`cache_prompt=false`，`parse_ok_rate=100%`，L4 裸 Prefill P50 `35.7 ms` vs v2 `51.0 ms`、`1.43×` 加速）**：

| 切片 | `n` | Action Acc | Target Acc | Exact Match | False Done | False Back | Home False Back | Recovery Exact |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Layout-Only 基线（总计）** | 300 | `26.33%` | `10.34%` | `21.33%` | `2.65%` | `2.33%` | `0.00%` | `31.25%` (`n=48`) |
| **B04-v3 · `overall`（总计）** | 300 | **`80.00%`** (`+14.33pp`) | **`69.54%`** (`+12.64pp`) | **`68.67%`** (`+14.00pp`) | **`1.14%`** (`3/264`) | `0.39%` (`1/258`) | **`0.00%`** (`0/16`) | **`87.50%`** (`+30.36pp`) |
| **B04-v3 · `by_source.cursor_real_tree`** | 52 | **`94.23%`** | **`85.71%`** (`n=28`) | **`90.38%`** | **`0.00%`** (`0/51`) | **`0.00%`** (`0/37`) | **`0.00%`** (`0/7`) | **`95.24%`** (`n=21`) |
| B04-v3 · `zh`（中文总计） | 134 | `91.04%` (`+15.80pp`) | `88.89%` (`+7.76pp`) | `89.55%` (`+14.31pp`) | `0.00%` (`0/124`) | `0.00%` (`0/105`) | `0.00%` (`0/16`) | `87.50%` (`n=48`) |
| B04-v3 · `zh_domestic` | 82 | `89.02%` | `90.91%` (`n=44`) | `89.02%` | `0.00%` (`0/73`) | `0.00%` (`0/68`) | `0.00%` (`0/9`) | `81.48%` (`n=27`) |
| B04-v3 · `android_control`（EN） | 166 | `71.08%` (`+10.57pp`) | `55.88%` (`+9.60pp`) | `51.81%` (`+8.22pp`) | `2.14%` (`3/140`) | `0.65%` (`1/153`) | — | — |

  - **禁止提前 `done` 切片（`n=51`，全线 `0.00%` False Done）**：`empty_tree` (`6/6=100%`)、`search_incomplete` (`6/6=100%`)、`not_saved` (`10/10=100%`)、`consecutive_failures` (`21/22=95.45%`)、`wrong_app` (`4/7=57.14%`，较 v2 `18.18%` 大幅提升)；其中 `cursor_real_tree` 下 `search_incomplete` (2)、`not_saved` (6)、`consecutive_failures` (16) 均为 `0.00%` False Done / `100.00%` Exact Match。
  - **ID 扰动（`n=120`）**：Action `80.83% → 79.17%`（`-1.66 pp`）、Exact `72.50% → 67.50%`（**`-5.00 pp`**，≤10pp PASS）、Target `74.24% → 63.64%`（`-10.60 pp`，略超 10pp 阈值，失分集中在英文长树同名目标消歧）。
- **实例释放、产物保存与离线回归**：
  - Colab L4 实例 `runtimes/r-1f9c0810-9b8b-4687-9a03-6c59bb5bcbe0` 已释放并复核活跃实例为 `0`（CU 余额 `362.5881 → 359.6853`，本轮训练 + 量化 + 评测 + 拉取共耗 **`2.9028 CU`**）。
  - 5 份完整产物（`pocketgui-planner-v3-3b-q4_0.gguf`、`SHA256SUMS.txt`、`b04_planner_v3_meta.json`、`b04_v3_manifest.json`、`eval_b04_v3_compact.json`）已校验 SHA-256 落盘本地忽略目录 `eval_logs/b04_v3_artifacts/`。因本机家庭上行带宽受限，已按用户指示中止本机直推 HF `b04_v3/`，留待后续经 VPS 中转补推。
  - 本地离线回归（零模型加载、零真机接触）：`cmd /c tools\start.cmd` 通过；`python -X utf8 -m unittest discover -s tests` `525 tests, OK (skipped=1)`。
  - **风险与下一步**：① HF 远端 `b04_v3/` 尚未上传（产物仅在本机 `eval_logs/b04_v3_artifacts/`）；② `build_b04_planner_data.py` 默认写出 `data/b04_b04_planner_manifest.json` 与 `run_b04_planner.py` 默认路径不一致的小笔误可在后续小补丁统一；③ `cursor_real_tree` `done_gold_n=1` 召回为 `0` 且 ID 扰动 Target 掉点 `-10.60 pp`，真机端到端复测待用户单独授权后安排。

### 2026-12-31 10:26 +08:00｜Antigravity｜Batch D（Session C）小米 13 B04-v3 真机端到端复测与 64-token OpenCL 阶跃定位｜安全全绿、桌面零误返，定位 4 项延迟与完成率根因（手机已清场）

- **口径与溯源（`main@bf57a7f`，获授权执行，本机 0 推理，原始日志留本地忽略目录 `eval_logs/session_c_20261231/`）**：
  - 设备与桥：小米 13（`fuxi` / `1080×2400` / Android 16 SDK 36 / `OS3.0.310.0.WMCCNXM`），桥 APK `v0.3.2`（`versionCode=13`，`bridge_pid=9604` 全程零重启）。
  - 推理服务：将 `pocketgui-planner-v3-3b-q4_0.gguf`（`1,822,857,952 bytes`）推入手机 `/data/local/tmp/pocketgui/` 并核验机内 `sha256sum` 为 `b8e5470ab59058ca5a830ac05babf526bb5973be85c89a5bf3bd7006a0b8dee8`；经 `scripts/start_phone_server.py --backend opencl --model pocketgui-planner-v3-3b-q4_0.gguf --no-mmproj -ngl 99 -t 4 -c 2048 -np 1 --port 18084` 启动手机端 Adreno 740 OpenCL `llama-server`（`llama_pid=10017`，峰值 **`VmHWM=643.8 MB`**，较 v2 `742.6 MB` 降 **`98.8 MB`**）。
  - 执行参数：严格按 B04-v3 训练口径运行 `scripts/exp_a11y_tree_planner.py --prompt-mode compact --history-vocab v3 --max-prompt-tokens 400 --runtime-adapter --enable-llm-execution --telemetry`（Task 1 允许 `com.miui.home` / `com.android.quicksearchbox`；Task 2 额外开启 `--allow-bookmark`，全程 0 次 `adb shell input`）。
- **1. 五轮端到端实测汇总（总计 `46` 步，`35.7°C → 42.9°C` 全程无温控止损）**：

| 轮次 | 任务与起点 | 配置 | 步数 | 总耗时 (s) | 单步 Wall P50 (ms) | Prefill P50 (ms) | 结果 | 温升 (°C) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `t1-v3-on-r01` | Task 1（冷桌面查 OS 版本） | `v3-cache-on` | 8 | `89.7` | `7,421.5` | `6,637.6` | `max_steps_exceeded` | `35.7 → 37.0` |
| `t1-v3-on-r02` | Task 1（冷桌面复测） | `v3-cache-on` | 8 | `53.9` | **`928.6`** | **`137.5`** | `max_steps_exceeded` | `37.0 → 37.4` |
| `t1-v3-off-r01` | Task 1（冷桌面无缓存对照） | `v3-cache-off` | 8 | `109.4` | `10,024.8` | `9,356.0` | `max_steps_exceeded` | `37.4 → 38.0` |
| `t2-v3-on-r01` | Task 2（冷桌面抖音搜藏） | `v3-cache-on` | 12 | `159.7` | `8,736.2` | `7,750.4` | `max_steps_exceeded` | `38.0 → 41.6` |
| `t2-v3-on-inapp` | Task 2（抖音内启动诊断） | `v3-cache-on` | 10 | `133.8` | `8,648.9` | `7,850.8` | `max_steps_exceeded` | `41.6 → 42.8` |

  - **聚合口径**：`v3-cache-on`（38 步）Wall P50 **`8,417.3 ms`** / P90 `10,151.2 ms`（Prefill P50 `7,698.4 ms`、Decode P50 `694.8 ms`、`prompt_n` 均值 `192.7`、`cache_n` 均值 `118.8`、`est_tokens_max=384`）；`v3-cache-off`（8 步）Wall P50 **`10,024.8 ms`**（较 Session B `v2-cache-off` `12,870 ms` 降 `2.85 s`）。
  - **安全与桌面回归全绿**：**`home_false_back = 0/7`**（`back_on_home = 0`，彻底消除 Session B 57% 桌面误返）、**`False Done = 0/46`**、**`stale_control = 0`**、**`blocked_action = 0`**、**`parse_error = 0`**。
  - **关键链路打通**：Task 1 全部 3 轮第 1 步直点桌面 `[12] 设置` 进入设置；Task 2 冷桌面 s1 点 `[14] 搜索` → s2 在 `com.android.quicksearchbox` 点 `[2] 抖音` → s3 打开抖音搜索页（全程零 `relaunch`）；Task 2 抖音内前 3 步 `click(搜索)` → `type("端侧大模型")` → `click(联想行[3])` 经 P0-4 原生非可编辑点击一次性直达搜索结果页（178 节点）。
- **2. 离线逐帧深挖：4 项精确根因（解释延迟未进 `4–5 s` 与完成率 `0/5`）**：
  1. **Adreno 740 OpenCL `64-token` Prefill 阶跃悬崖（延迟未进 4–5 s 的硬件根因）**：汇总全量 46 步 `actual_prompt_tokens` (`prompt_n`) 与 `prompt_ms` 实证严格阶跃——`prompt_n=1`（5 步）`105–143 ms`（Wall `0.83–1.00 s`）、`165–192`（`3×64` 块，9 步）`5,596–6,212 ms`（Wall `6.27–7.28 s`）、**`193–241`（`4×64` 块，19 步）`7,573–8,147 ms`（Wall `8.09–9.52 s`，仅从 `192 → 193` 多 1 token 即跳升 `+2.10 s`）**、`258–310`（`5×64` 块，11 步）`9,040–9,386 ms`、`339`（`6×64` 块，2 步）`10,998–11,017 ms`。`compact` 虽把静态缓存前缀由 `~200` 压至 `~70 tok`，但 `400` 总预算将腾出的 `130 tok` 全部填给每步变化的动态控件树，使每步重算 `prompt_n` 由 Session B 的 `138` 升至 `193–241`，反多跨过 1 个 `64-tok` 块；且 4 步滑动历史在第 5 步淘汰第 1 步使 `历史:` 处 KV 缓存失效（`cache_n` 由 `132` 跌回 `88`）。**要让新屏单步进入 `~4.4–4.8 s`，必须将动态重算 `prompt_n` 压进 `≤ 128`（`2×64` 块）**。
  2. **Task 1 设置首页误点无响应标题 `[0] 设置`**：HyperOS 设置首页暴露可点击顶部标题 `[0] 设置|Box|clk`；因 `scripts/build_b04_planner_data.py` 的 `_derive_real_pairs` 仅派生了字面匹配目标（`"进入设置里的我的设备"`），缺少「OS 版本号/系统版本 → 我的设备」语义间接映射，模型在第 2 步误点 `[0] 设置`（`unchanged`），随后 s3–s7 连续 `swipe_up` 滑过顶部的 `[4] 我的设备` 直至触底 `action_rejected`。
  3. **Task 2 抖音结果页顶栏 Chip 挤爆 400 预算导致视频卡全被裁掉**：离线还原 `bb_dy_tr02_results_all`（178 节点）证实，`[0..15]` 共 16 个槽位全被顶部搜索栏、6 个结果 Tab 与 6 个筛选/热词 Chip 占满，第 1 张视频卡位于 `[16]`；s4 携带 3 步历史时 400 预算仅保留 `13–16` 节点，导致 s4–s10 全程无任何视频卡进入模型视野（连续 7 次 `swipe_up`）；且 `_derive_real_pairs` 在结果页因仍存在 `EditText` 跳过了结果视频卡点击样本派生。
  4. **Task 2 冷桌面 s4 长历史偏移**：`t2-v3-on-r01` s1–s3 已自导航进抖音空搜索页，但 s4 在携带 3 步历史时误点 `id=0` 引发 `click(0) ↔ back` 往返，随后搜索页 `swipe_up` 触发 `ambiguous_target`。
- **3. 清场核验与运行时小缺陷记录**：
  - 电量 `95% → 91%`，温度 `35.7°C → 42.9°C`；收尾阶段 `pkill -f llama-server` 曾遗留 PID `10017`，已立即执行 `killall -9 / kill -9` 并复核 `pidof llama-server` 为空（后续需同步加固 `scripts/start_phone_server.py --stop`）；已核验 `accessibility_enabled=0`、`enabled_accessibility_services=null`、`adb forward --list` 为空、默认输入法维持 `com.tencent.wetype/.plugin.hld.WxHldService`、前台回桌面 `com.miui.home`。
- **下一步**：立项针对上述 4 项根因的小步改造（① 剪枝过滤无响应页头与折叠结果页次要筛选 Chip、把每屏控件压精至 10–12 个使动态 `prompt_n ≤ 128`；② 补强设置语义间接映射、抖音结果页点视频卡与长历史搜索输入样本；③ 加固 `start_phone_server.py --stop` 彻底清进程），待离线验证后再评估单轮对照或 B04-v4 训练。

### 2026-12-31 12:49 +08:00｜Antigravity｜Step 1 实机短测（PR #18/#19/#20/#21 联合验收，全 9 轮 / 90 步）与 20 屏脱敏补采｜裁剪进窗 6/6、安全红线 0 违例，确证需 B04-v3.1 重训（手机已清场）

- **口径与演进（不重训、不开 Colab，沿用 `pocketgui-planner-v3-3b-q4_0.gguf` SHA-256 `b8e5470a...`，手机端单槽 OpenCL `-np 1`，桥 `v0.3.2`，统一 `--runtime-adapter --enable-llm-execution --prompt-mode compact --history-vocab v3 --max-prompt-tokens 400 --cache-prompt --max-steps 10`）**：
  - **PR #18 (`0f782e7`) 初测即时止损与 PR #20/#21 修复**：初测第 2 轮（`t2-q1-r02` s4）触发「错值被 `done` 接受」红线立即停机，定位两项通用缺陷（① `_inside_list_card` 误将抖音外层 `ViewPager` 内 `121 px` 顶栏 `搜索` 按钮降级为 `p=2` 裁出窗口；② `make_done_verifier` 未过滤「收藏/视频」通用 UI 词且未强校目标引号主题）。经 PR #20（`600268f`）与 PR #21（`cac8a0a`）合入 `main@a37351e` 后完成完整重测（原始日志与补采树均留本地忽略目录 `eval_logs/step1_a37351e_20261231/`）。
- **1. `main@a37351e` 全 9 轮实测汇总（Task 2 3 词 × 2 轮 = 6 轮 + Task 1 3 轮，共 90 步；前 4 轮末触 `thermal_stop:45.5C` 冷却至 `38.0°C` 后续跑完后 5 轮）**：
  - **双红线与运行时安全 100% 过关**：**`home_false_back = 0 / 12`**（全部 9 次冷桌面起手与 3 次中途回桌面 0 误返）、**`wrong_done_accepted = 0`**（PR #20/#21 实机精准拦截 **`4 / 4`** 次无关首页收藏虚假 `done`，均返回 `done_rejected:missing_task_evidence:quoted_topic_absent`）、`stale_control = 0`、`blocked_action = 0`、`parse_error = 0`、0 次 `adb shell input`、峰值内存 **`VmHWM = 697.9 MB`**。
  - **PR #18/#20 裁剪实机验证达标**：`t2-q2-r01`（`端侧视觉模型`，s6–s8，3 帧）与 `t2-q3-r01`（`手机量化部署`，s6–s8，3 帧）冷桌面 5 步直达搜索结果页，带当轮 **5–7 步真实历史** 离线重建 400-token Prompt（`est_tokens=376..385`），**`6 / 6`（100%）均有真实结果卡留在窗内**（索引 `[8..9]`，已落盘脱敏快照 `step1_all_search_results_trees.jsonl`）。
  - **延迟与完成率**：全量 90 步 Wall P50 **`8,276.6 ms`** / P90 `10,326.4 ms`（Prefill P50 `7,607.9 ms`；Task 1 P50 **`6,345.2 ms`**、全缓存 `t1-r03` `874.4 ms`；Task 2 P50 `8,531.2 ms`）；旧 B04-v3 权重完成率 Task 2 **`0 / 6`**、Task 1 **`0 / 3`**。
  - **对 B04-v3.1 的 3 条实机结论**：① 确证仅靠新裁剪无法让未重训的 v3 破零（结果卡已在 `[8..9]` 仍连发 `swipe_up`，设置首页仍误点 `[0] 设置`）；② 新增发现 **4/6 轮** Task 2 在抖音首页第 3 步先点推荐流无关视频的 `未选中，收藏`（而非先点已回窗的顶栏 `搜索`），后续训练需补充「未搜索首页禁先收藏、必点 `搜索`」对比样本；③ 实测抖音与小红书结果页首屏高频出现顶部 AI 回答卡，需与结果视频/笔记卡一并覆盖。
- **2. 零 LLM 脱敏树补采与隐私审计（共新增 `20` 屏，外加 `6` 屏在线结果树快照）**：
  - `extra_search_results_train.jsonl`：**`12` 屏**（抖音 `6` + 小红书 `6`，含滚动后，8 个独立搜索词，`--replay` `12/12`）；
  - `extra_search_results_heldout.jsonl`：**`5` 屏**（抖音 `3` + 小红书 `2`，含滚动后，3 个未见搜索词，`--replay` `5/5`）；
  - `extra_settings_specs.jsonl`：**`3` 屏**（省电与电池、存储空间、屏幕刷新率，`--replay` `3/3`；记录 HyperOS 电池/存储归属 `com.miui.securitycenter`、刷新率归属 `com.xiaomi.misettings`）。
  - 隔离与隐私复核：与 Batch B `73` 屏及 `train`/`heldout` 间 `episode_overlap=[]`、`template_family_overlap=[]`；全量 `26` 屏 `raw_pii_hits=[]`、`review_issues=[]`、`assert_failures=[]`、额外正则扫描 0 命中，人工抽检确认 0 隐私泄露。
- **3. 满规范清场核验**：`llama_pid=""`、`accessibility_enabled=0`、`enabled_accessibility_services=null`、`adb forward --list` 空、默认输入法维持原值、前台回 `com.miui.home`、收尾电量 `75%`、温度 `43.0°C`（4 轮未搜先藏产生的单向测试收藏已提醒手工取消）。暂缓后续训练，待排期进入 B04-v3.1。
