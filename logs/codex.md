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

## 2026-12-24 12:52 +08:00 · 操作指令采集、口音与噪声

- Codex 同步 `origin/main@75f3d14`，在 [feat/codex-core → main](https://github.com/KBber/PocketGUI-VLM/compare/main...feat/codex-core?expand=1) 提交 `15b0ba8edc71084f657ec105c532e936db11bf8c`。仅电脑离线，未连接手机或开启麦克风。日志另提交，负责人合并，回退可 revert 实现提交。
- `tools/bench_asr_commands.py --public --noise` 和 `--cancellations --noise` 使用同一模拟桌面。46 条 KeSpeech 原声与 12 条 MInDS 否定词负例原声误路由及误点击 0/58，另四种加噪条件 0/232。拼接正例意图及验证均 6/6，加噪 24/24。拼接指令前后撤回误触发 0/12，加噪 0/48。各条件复用语句，不合并为独立样本。
- 公开语料未补齐完整真人操作正例和改口句，真实指令正确率仍待测。[清单、来源和测试结果](../docs/asr_recording.md) 含 30 句。双击 `tools/record_asr.cmd`，按场次采集并自动评分。已验证启动退出、模拟重录续录和已有音频写入再推理，未验证物理麦克风。下一步按口音及环境分场采集。
- 虚拟环境 `python -X utf8 -m unittest discover -s tests` 共 183 项，182 通过，历史 `ui.xml` 缺失跳过 1 项。暂存检查通过。录音和模型不入库。

## 2026-12-24 · Codex · session_p01_quiet 真人语音与小米 13

- `feat/codex-core` 基于 `origin/main` dd0f6f5。意图修复 `61357789e98aa7d597a747fb317598c1d481d1da`，独立的真机导航适配 `749b89e665ad453cc518f233cba06ec3a3f63af7`。回滚可按相反顺序 revert。只提交源码、测试与本日志。
- 07「进入时钟里的计时器」→「进入十钟里的计时器」，SenseVoice 同音误识，原判 unsupported。仅在 ASR 导航名词槽补「十钟」。10「打开，嗯，秒表」→「打开嗯秒表」，字正确，Hybrid 原先依赖停顿标点，原判 unsupported。只兼容打开/进入后接嗯及完整白名单目标。保留否定、改口、复合动作拦截及便签原文。未修改模型、未打开 LLM。
- 原 report 与 WAV 保持不变。`tools.bench_asr_commands.evaluate(recorded_cases(session_dir), BASE)` 重跑 30 条，正例意图及模拟回读 10/12 → 12/12，正例 CER 仍 2.47%，末次正例 P50/P90 206.0/219.9 ms（首测 P50 164.9 ms，未证明提速）。否定、改口、近似各 0/6 错路由、0/6 误点击。同场回归，尚无独立说话人泛化结论。
- `tools\start.cmd` 通过，`python -X utf8 -m unittest discover -s tests` 在项目虚拟环境跑 187 项，186 通过、1 跳过。新增 ASR 边界、MIUI 选中态与桌面无效点击不滚动测试。

### 真机验收（修复后 24 条）

小米 13 fuxi 1080×2400，a11y_bridge v0.2.1，PC SenseVoice INT8 读取真人 WAV。逐条进程内调用 `python hybrid_agent.py --audio-file <WAV> --asr-model-dir data/asr --live-a11y` 对应的 main，旁路计时和记录真实桥回执。总耗时从入口至返回，含每条模型初始化、识别、路由和任务回读，不含录音、布置起点、外部前台复核与回桌面。动作按 performed=true 计，不计布置。应用内组用系统启动 Intent 预置时钟，未作为任务兜底。

|编号|起点|SenseVoice 原转写|实际动作|回读|总 ms|
|---|---|---|---|---|---:|
|01|桌面|打开时钟|点时钟 ×1|仍在桌面，need_human|4699|
|02|桌面|打开秒表|点时钟 ×1|仍在桌面，need_human|3730|
|03|桌面|打开计时器|点时钟 ×1|仍在桌面，need_human|3843|
|04|桌面|进入设置|点设置 ×1|com.android.settings，verified settings|2039|
|10|计时页|打开嗯秒表|点秒表 ×1|com.android.deskclock，秒表选中|2457|
|07|秒表页|进入十钟里的计时器|点计时 ×1|com.android.deskclock，计时选中|2267|

负例均从桌面开始，18 条均无桥动作调用，verified 为空，独立前台核验均为 com.miui.home。按编号依次列原转写和总耗时 ms。

|组|识别结果（ms）|决策与误触发|
|---|---|---|
|13–18 否定|不要打开时钟 1538、别打开喵喵 1418、不用打开计时器 1486、先别进入设置 1564、不要帮我打开秒表 1582、我不想打开时钟 1555|6 cancelled，0/6|
|19–24 改口|打开时钟算了 1540、打开秒表不对先别开 1516、进入设置取消 1398、打开计时器不用了 1428、打开设置部队改成时钟 1443、打开时钟不是打开秒表 1547|前四 cancelled，后两 reject，0/6|
|25–30 近似|开实计时 1441、重置秒表 1483、打开时钟然后设置闹钟 1498、你知道怎么打开设置吗 1478、帮我打开那个 1573、我刚才说的是打开秒表 1602|29 clarify，其余 reject，0/6|

- 桌面起跑 1/4，应用内切页 2/2，负例零误触发 0/18。调试轮不并入这组计数。调试中桌面组件返回 performed/changed 但前台不变，旧逻辑还会滚动两次。应用内秒表点击后父子节点重复 selected，旧逻辑未确认并滚动到计时。现仅在 MIUI 时钟底栏按标签子节点核验唯一选中，限定「计时」别名范围，时钟任务禁用探索滚动。
- 阻塞仍是 com.miui.home 的「时钟」组件无法启动应用，三条均 no_safe_route，未绕过回读。下一步对比独立应用图标与组件，或另审限定包名的原生启动能力，再从桌面复测 01–03。结束已核对回到 com.miui.home，无障碍服务列表恢复空、总开关恢复 0。
