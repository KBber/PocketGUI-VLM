# B04-v2 通用 GUI Planner 数据审计、离线基准与 Prefill 优化方案

> **状态**：P0 数据修复、执行边界加固、离线评测/消融工具与静态分析均已完成；B04-v1 3B GGUF 本机 CPU 评测按用户指令于 `250/300` 处暂停并完整保存已有实测结果；暂未开启新训练、未申请 Colab、未连接手机，待统一安排算力/GPU 推理与真机测试。

---

## 1. P0 数据审计复核与 B04-v2 修复对照

独立复核 `B04-v1` 数据集（`eval_logs/b04_v1_data_backup/` 已完整留档）完全证实了总负责人的审计发现，并在 [scripts/build_b04_planner_data.py](../scripts/build_b04_planner_data.py) 中根治：

| 审计项 | B04-v1（修复前实测） | B04-v2（修复后实测，[data/b04_planner_manifest.json](../data/b04_planner_manifest.json)） |
| :--- | :---: | :---: |
| 原始 AndroidControl Episode 重叠 | **`49` 个 Episode（涉及 `51/210` 英文验证样本）** | **`0`**（去除 `ac_train_`/`ac_val_` 前缀掩盖，按原始 `episode_id` 严格分组切分） |
| 跨集合精确目标重叠 | **`58/210` 英文验证样本** | **`0`** |
| 跨集合近重复目标（Jaccard ≥ 0.85） | 未检测 | **`0`**（倒排 Shingle 索引跨集拦截 + 门禁校验） |
| 中文训练唯一 `(cls, flags)` 布局签名 | **`14`** | **`1,187`**（84.8×，5 类布局拓扑 + 随机位置/ID 重映射 + 干扰节点 + 同屏多目标反事实） |
| 仅依赖布局排列查表基线（中文验证集） | **`95.56%` (86/90)** | **`19.05%`**（`sig_hit_rate=8.57%`，Target Acc = **`0.0%`**，总验证集 `22.0%`） |
| 模板族重叠 (`template_family_overlap`) | 未隔离 | **`0`**（Train 8 族 vs Val 8 族完全互斥） |
| 5 类「禁止提前 `done`」负样本覆盖 | 缺失 | **Train `539` / Val `41`**（`empty_tree` / `wrong_app` / `search_incomplete` / `not_saved` / `consecutive_failures` 全覆盖） |
| 训练集 / 验证集规模与配比 | `3,860 / 300`（`zh 27.5% / 30%`） | **`4,000 / 300`**（`en 65% / zh 35%`，`click 47% / swipe_up 16% / back 14% / done 12% / type 11%`） |
| Token 预算（估 Token P50 / P95 / Max） | Train `445/486/499` | Train **`472/487/498`**，Val **`472/486/490`** |

### anti 交付的脱敏控件树接入接口（`--real-trees-jsonl`）

无障碍桥由 anti 维护，B04 训练与推理由 Antigravity 负责。`cursor_real_*` 是已有样本的来源和分组标识，保留原值以便复现。
- 已在 [scripts/build_b04_planner_data.py](../scripts/build_b04_planner_data.py) 预留 `load_real_desensitized_trees()`，版本契约 `schema_version = "b04_real_tree_v1"`：
  - 强制要求 `sanitized: true` 并对 `goal`、`history`、`raw_xml` 做手机号/邮箱 PII 拦截；
  - 支持 `raw_xml`（走 `ui_tree.parse` + `prune_ui_tree`）或结构化 `nodes` 列表；
  - 支持 `target_action` 直接给 `id`，或通过 `target_bounds` / `target_label` 自动对齐剪枝后编号；
  - 保留原始 `episode_id` 与 `template_family`，并纳入同一套零泄漏与模板族隔离门禁。

### Checkpoint 选择与权重溯源修复（P0.4）
- [scripts/run_b04_planner.py](../scripts/run_b04_planner.py) 已彻底移除按文件系统 `mtime` 猜测 checkpoint 的逻辑，改为 `resolve_best_checkpoint()`：
  - 严格从 `trainer_state.json` 读取 `best_model_checkpoint` 与 `best_metric`（`eval_loss`）；
  - 校验目录及 `adapter_config.json` + 非空 `adapter_model.safetensors`/`.bin` 存在；
  - 缺失时默认报错中止（除非显式传入 `--allow-last-checkpoint-fallback`）；
  - 将完整 `weight_provenance`（含 `checkpoint_selection_mode`、`selected_checkpoint_step`、`best_metric_value`、`trainer_state_sha256`、`adapter_weight_sha256`、`gguf_sha256`）写入 `b04_planner_meta.json`。

---

## 2. 实验 Planner 执行边界加固（[scripts/exp_a11y_tree_planner.py](../scripts/exp_a11y_tree_planner.py)）
- **禁止危险坐标回退**：`stale_control`、`ambiguous_target`、`target_missing`、`node_not_clickable`、`disabled_control` 均列入 `UNSAFE_TAP_FALLBACK_ERRORS`，`click` 与 `type` 聚焦失败时**绝不回退到旧坐标 `adb input tap`**，直接上报错误并要求重抓最新控件树（`swipe_up` 与 `back` 保留通用无目标手势回退）。
- **输入与提交解耦**：`_input_text_generic(..., submit_enter=False)` 默认不发送回车键，`type` 仅输入文本，避免全局搜索页输入 App 名自动回车误跳浏览器；同步更新 `PLANNER_SYSTEM_PROMPT` 明确要求另点搜索/提交按钮。
- **`done` 外部验证钩子**：`run_task_loop` 新增 `done_verifier: Optional[DoneVerifier]`（默认内置 `default_done_verifier` 拦截空树与空结果），拒绝时向历史写入 `done_rejected:<reason>` 并继续循环。

---

## 3. P1 现有 B04-v1 3B GGUF 独立离线泛化评测（已保存实测 + 暂停说明）

- **工具**：[eval/eval_b04_planner.py](../eval/eval_b04_planner.py)（已支持 `--checkpoint-dir` 逐条落盘断点续跑）。
- **模型**：现有 B04-v1 `pocketgui-planner-3b-q4_0.gguf`（SHA-256 `8bee975e...`，原封保留于本地忽略目录），`--prompt-mode v1` + 精细 `clk/edt` GBNF + `temperature=0.0` + `cache_prompt=False`。
- **已完成实测结果**（存档于本地忽略目录 `eval_logs/b04_v2_offline_eval_20261226/`）：

| 评测对象 | 样本数 | Action Acc | Target Acc | Exact Action Match | False Done Rate | Recovery Acc | 单条 P50 (本机 CPU) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Layout-Only 基线（全量 Val）** | `300` | `25.33%` | `11.49%` (`zh: 0.0%`) | `22.00%` (`zh: 19.05%`) | `1.89%` | `20.00%` | — |
| **Layout-Only 基线（ID 扰动）** | `120` | `13.33%` | `1.41%` | `13.33%` | `1.00%` | `12.50%` | — |
| **B04-v1 3B GGUF（暂停前前 250 条）** | **`250/300`** | **`60.40%`** | **`52.82%`** | **`46.80%`** | **`12.00%`** | *(待跑完后汇总)* | `3,476.1 ms` |

- **关键结论**：
  1. 在消除 v1 泄漏与模板捷径的独立测试集上，B04-v1 3B 的 `Action Acc (60.4%)` / `Exact Match (46.8%)` 显著高于 Layout-Only 基线（`25.3%` / `22.0%`），证明模型**确实学到了跨界面语义规划能力**；
  2. 但远低于此前受泄漏与模板捷径虚高影响的 `eval_token_acc = 96.87%`，且 **`False Done Rate = 12.0%`** 直接复现了小米 13 真机任务 2 的 `premature_done` 故障。
- **阻塞与暂停项**：本机 Ollama 附带的 `llama-server.exe` 为纯 CPU 编译版本（无法调用本机 RTX 3050 CUDA），3B 单条约 `3.5 s`。按用户指令已在 `250/300` 处暂停并保存阶段数据；待补齐 CUDA 版 `llama-server.exe` 或安排 GPU 环境后，可用 `--checkpoint-dir` 极速补完最后 50 条 clean + 120 条 ID 扰动 + 分语言/异常恢复细分。

---

## 4. P1 Prefill 性能消融方案与离线预算保留率实测

针对小米 13 真机 33 次调用中 **Prefill 占推理时间 92.92%、单步 P50 达 13.74 s** 的瓶颈，构建了 [eval/bench_b04_prefill_ablation.py](../eval/bench_b04_prefill_ablation.py)，已完成 `500 / 350 / 250` Token 预算的离线目标控件保留率实测（`eval_logs/b04_v2_offline_eval_20261226/prefill_budget_retention_offline.json`）：

| Token 预算方案 | System Prompt 变体 | Eval 集 P50 / P95 Token | Eval 集平均节点数 | Eval 集目标控件保留率（总 / EN / ZH） | 真实 AndroidControl 200 屏目标保留率 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`500`** | 完整 B04-v2 Prompt | `472 / 486` | `6.92` | **`100.0%`** (`100.0% / 100.0%`) | **`82.5%`** (`6.87` 节点) |
| **`350`** | 完整 B04-v2 Prompt（未压缩） | `345 / 424` | `1.48` | `23.56%` (`28.93% / 11.32%`) | `28.0%` (`1.41` 节点) |
| **`250`** | 精简 Compact Prompt + 近 2 步历史 | **`232 / 240`** | **`4.30`** | **`74.14%`** (`66.12% / 92.45%`) | **`58.0%`** (`3.85` 节点) |

- **核心工程洞见**：
  - 完整 B04-v2 System Prompt + 固定头本身已占 `~270–310` 估 tokens，**带着长 System Prompt 硬砍到 `350` 会把控件树挤爆到 `1.48` 节点（目标保留率暴跌至 `23.6%`）**；
  - 相反，压缩 System Prompt（`PLANNER_SYSTEM_PROMPT_COMPACT` ~60 tokens）+ 裁剪历史后，即使在 `250` 总预算下仍保留 `4.30` 节点（中文目标保留率 `92.45%`）；
  - **推荐的 B04-v2 黄金甜点方案**：采用 **精简稳定前缀 System Prompt（~60 tok）+ `350` 总 Token 预算 + `cache_prompt=on` 稳定前缀复用**（`System + 目标` 固定在前，每步仅 Prefill 变化的 `包/历史/控件`），预计在保持 `≥85–95%` 目标控件保留率的同时，将小米 13 单步 Prefill token 数砍掉 `~45%–55%`。
- **待统一安排的真机消融命令**（暂不连接手机，待排期后在小米 13 OpenCL 服务上执行）：
  ```bash
  python -X utf8 eval/bench_b04_prefill_ablation.py \
    --base-url http://127.0.0.1:18084 \
    --prompt-mode v2 \
    --sessions 4 --steps-per-session 5 \
    --out eval_logs/b04_prefill_x13_ablation.json
  ```

---

## 5. B04-v2 训练方案（待统一安排算力后执行）

1. **数据接入**：若 anti 已交付脱敏真实控件树，直接通过 `--real-trees-jsonl` 并入并重新通过 `verify_gates()` 全部 0 泄漏与模板族隔离检查；
2. **基座与训练**：继续从干净原版 `Qwen/Qwen2.5-3B-Instruct`（禁用视觉权重）起训：
   ```bash
   python3 scripts/run_b04_planner.py --model-size 3b --max-length 640 --epochs 3
   ```
   由 `resolve_best_checkpoint()` 严格按 `trainer_state.json:best_model_checkpoint` 合并量化并记录完整 `weight_provenance`；
3. **上线门禁（不得仅看 `token_acc`）**：在 B04-v2 零泄漏独立测试集（`n=300` + `120` ID 扰动）上必须同时满足：
   - `Exact Action Match` 显著优于 B04-v1（目标 `≥ 70%`）及 Layout-Only 基线（`22.0%`）；
   - `False Done Rate ≤ 3%`（5 类禁止提前 `done` 子集 `≤ 5%`）；
   - ID 扰动掉点 `|Δ Exact Match| ≤ 5%`；
   - `Recovery Accuracy ≥ 75%`。
