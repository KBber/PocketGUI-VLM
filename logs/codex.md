# Codex 工作日志

## 2026-12-24 12:19 +08:00 · 本地 ASR 和 Hybrid 输入

- Codex 在 `origin/main@ba5b71c` 上快进同步后开发。[feat/codex-core → main](https://github.com/KBber/PocketGUI-VLM/compare/main...feat/codex-core?expand=1) 实现提交 `ee1ed77c591ef427635069cb2687ff523db1deaf`，日志另提交，交负责人合并。
- 新增 [ASR 适配层](../asr_adapter.py) 和 [选型说明](../docs/asr_design.md)。可注入模拟事件、读取 WAV 并以本地 Sherpa-ONNX SenseVoice INT8 解码，预留流式接口。单话轮仅提交首次有效终稿，中间态不初始化执行器。`--use-llm` 默认关闭。
- README 保留模型下载并区分不同轮次的 C02、C06、C07、C08 数据，更新 v0.2.1 开关和复现命令。根日志只登记一次约定。检查 Git 忽略规则，三人 Markdown 可跟踪，原始日志仍忽略。
- `tools/start.cmd` 和 `git diff --cached --check` 通过。`python -X utf8 -m unittest discover -s tests` 共 177 项，176 通过，缺本地 `ui.xml` 跳过 1 项。新增 8 项通过，覆盖 WAV 读取、PCM 归一化、模型复用、停顿、错字、拒绝、澄清及终稿去重。
- 全程离线，未接触手机或训练管线。未安装 Sherpa-ONNX，模型调用使用替身，未验证真实语音识别率、延迟和内存。下一步用授权录音和本地权重测 CER、误执行率、P50/P90 与峰值 RSS。需要回退时在工作分支 revert 实现提交，并保留协作日志约定。

## 2026-12-24 12:35 +08:00 · 电脑端 SenseVoice INT8 实测

- Codex · [feat/codex-core → main](https://github.com/KBber/PocketGUI-VLM/compare/main...feat/codex-core?expand=1) · 实现提交 `4a8de63359f927b91fe425aba06c91a10d2d8cd2`，日志另提交。已在虚拟环境安装 Sherpa-ONNX 2.0.4，模型 SHA-256 与发布方匹配。未使用手机或 LLM，模型、录音及中间文件不入库。
- [数据来源、口径和复现命令](../docs/asr_design.md)。PolyAI MInDS-14 中文电话口语 502 条，2 条超过输入上限，500 条有效。CER 16.76%，整句匹配 193/500，474 拒绝、26 取消，误路由和误点击均 0/500。冷启动首条 1803.67 ms，热态文件到决策 P50/P90 281.46/768.16 ms，进程峰值 474.7 MiB。
- 真人词段拼接“进入设置”两组 × 三种停顿，6/6 识别正确并各完成一次模拟点击与验证。完整电话录音只有范围外负例，部分转录存在偏差。后续需完整自然指令、近音与否定修正样本验证召回。
- 虚拟环境运行 `python -X utf8 -m unittest discover -s tests` 共 180 项，179 通过，1 项缺本地 `ui.xml` 跳过，暂存检查通过。回退可 revert 上述评估提交。
