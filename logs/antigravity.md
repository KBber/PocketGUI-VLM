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
