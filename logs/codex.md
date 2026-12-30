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

## 2026-12-24 · Codex · Hybrid 社媒路由及小米 13 实测

- 分支 `feat/codex-core`，主线 `dd0f6f5`，继承本分支 `61aa80b`。本轮代码 `bf21e8d11a44d46639c1de95fe8e9007d426cfbf`，可单独 revert。未修改 Android、总日志或主线。
- `hybrid_intent.py` 从终稿提取应用、浏览/搜索、关键词、上限（默认 1，1–10）、详情及收藏授权。`hybrid_agent.py` 支持 `--instruction` / `--asr-text` / `--audio-file`，默认仅解析。`--social-llm` 只判断内容，系统命令 `--use-llm` 仍默认关闭。浏览或搜索不会隐式授权收藏，评论、发帖、私信、关注、下单等拒绝。
- 同句否定和撤回不派发。运行中由宿主把后续终稿送到本任务的 `SocialControl.accept(Utterance(text, "asr"))`，执行前检查停止标志，不撤销已完成动作。单次 CLI 不常驻监听麦克风。
- `social_agent.py` 使用本地模型布尔输出与关键词共同判断，收藏前复读同一内容、唯一控件和未收藏状态，事后复核，不盲重试。限本机回环地址。模型不生成动作、包名或坐标。默认关键词路径可独立运行。
- `tools\start.cmd` 通过。`python -X utf8 -m unittest discover -s tests` 共 198 项，197 通过、1 跳过，新增 11 项。`git diff --cached --check` 通过。

### 真机口径与复现

小米 13 fuxi 1080×2400，a11y_bridge v0.2.1。本轮喂口语文本终稿，无麦克风和 ASR 解码，不能评估 CER。两条均先 `--dry-run`（0 动作）。手机端 `scripts/start_phone_server.py --backend cpu --model pocketgui-router-1.5b-q4_k_m.gguf --no-mmproj -t 4 -c 2048 -np 1 --port 18083`，3.16 s 就绪。实测将下列 `--dry-run` 换为 `--live-a11y --social-llm --base-url http://127.0.0.1:18083`。总耗时从社媒执行器开始，含应用启动、不含模型服务启动。通过系统 launcher 启动指定包，中文输入借助 ADBKeyBoard，点击/翻页/返回使用原生桥，无坐标兜底。

```powershell
python hybrid_agent.py --asr-text "打开抖音，刷 5 条 AI / 端侧大模型相关视频，跳过直播和广告，相关的帮我收藏" --dry-run
python hybrid_agent.py --asr-text "去小红书搜端侧大模型，点进相关干货笔记收藏并返回" --dry-run
```

**A 抖音** · browse / ai、端侧大模型 / 上限 5 / 相关才收藏。正式轮 14,546 ms，启动 1 次，桥翻页 4 次均 performed/changed，5 条按曝光计，未点收藏。逐条含树读取、判断和到下一条的等待。

|条目|耗时 ms|模型 ms|结果|
|---|---:|---:|---|
|1|1370|未调用|直播标记，跳过|
|2|3051|1068.3|关键词和模型均否|
|3|3346|1447.3|关键词和模型均否|
|4|2704|900.1|关键词和模型均否|
|5|256|未调用|广告标记，跳过|

**B 小红书** · search / 端侧大模型 / 上限 1 / 详情收藏并返回。完整轮 16,617 ms，6 个逻辑动作（启动、聚焦、输入、提交、进详情、返回），其中桥点击 3 次、返回 1 次，均 performed/changed。双列提取 2 张候选卡，进入 1 篇，详情及返回阶段 7336 ms，原列表再次命中同标题 1/1。正文出现端侧、AI、手机、推理、大模型，关键词命中，模型 4498.5 ms 判否，疑似漏藏 1，未绕过模型强制收藏。一次成功返回不足以推断稳定率。

**限制与问题**

1. 调试有多次重新启动及翻页、搜索尝试，以上仅完整轮，非所有调试累计。抖音首次 5 条被顶部导航“正在直播”污染，后排除顶部；多个同边界 pager 用内层 bounds 与“视频”标签消歧。浮层未聚焦且有关闭按钮时仅跳过，不触碰输入框；遇到无正文条目跳过。原提示曾在 12 s 超时，缩短提示且设置 35 s 超时。小红书搜索输入带“搜索, ”前缀，角标可能盖过卡片标题，已适配。若起点已是搜索结果页，再点搜索可能找不到输入框，本次返回搜索框后重跑。
2. 未观察到误点或误收藏，实际收藏 0，缺乏独立逐条人工标注，不能据此报准确率。实机轮当时返回 `ok/limit_reached` 仅代表浏览结束。收尾改为无已验证收藏时返回 `partial/no_verified_save`，补充返回前详情复核和输入边界，后续仅离线回归。收藏状态翻转只通过模拟测试。B 站仅测解析。
3. 已停止本轮 llama-server、移除 18083 转发，核验原输入法、无障碍关闭和桌面 com.miui.home。下一步用独立相关/无关标注集校准 1.5B，优先复查关键词命中模型否决，再在已知相关、明确未收藏的内容上验证点击和回读。补录社媒命令与中途撤回 WAV。

## 2026-12-24 · Codex · A 社媒真实收藏与状态翻转

- `feat/codex-core` 基线 `origin/main` bcc8586，代码 `200cdd5e815d7a48f323888a4ca335326a7e55b7`。回滚可 revert 此提交，收藏保留在用户账户中。未修改 Android、总日志、训练脚本或主线。
- 小米 13 fuxi 1080×2400，a11y_bridge v0.2.1，口语文本终稿 `--asr-text`，`--live-a11y --social-llm --base-url http://127.0.0.1:18083`。手机 CPU 4 线程，`pocketgui-router-1.5b-q4_k_m.gguf`，2048 上下文、单槽，启动 3.19 s。仅原生桥点击收藏，不重试点击。未进行真人音频计时。

### 漏判排查

训练脚本 `scripts/build_b03_text_data.py` 第 64–71、429–432、565、590 行使用单条 user 消息，主题、不可信数据说明、正文与标签、作者及布尔 JSON 指令。旧 Hybrid 在 `judge_content_llm` 里覆盖了原模板，将正文切成 3 × 80 字，缺少字段前缀及作者行。现直接调用 `format_social_prompt`，正文行含前缀最多 80 字（正文最多 73 字），作者匿名。语义收藏要求模型真且同段文字有主题证据，缺服务、状态不明、广告及直播均不派发收藏。抖音优先读正文 desc，避免推荐搜索词污染。

上一轮 4498.5 ms 的原文和分段计时未留存，不能确定唯一原因。本次同一篇 401 字笔记对照，旧请求 false 6635.2 ms（prefill 6255.0，decode 269.3），新请求 true 2260.1 ms（1978.8、233.4）。长输入预填充是本次主要耗时。复用缓存时同样的精简请求也出现 false，关闭请求缓存后复测 true 3539 ms，正式轮 true 2719.9 ms。缓存相关性尚未证实因果，Hybrid 路径固定关闭 cache_prompt，未采用多次投票或判否重试策略。截断可能漏掉靠后主题，需继续做独立标注集评测。

### 分阶段真机验收

|应用|准备与起点|模型|真实动作及复查|执行器总耗时|
|---|---|---|---|---|
|小红书|搜端侧大模型 10660 ms。正式轮重新启动后复用核验过的同词结果页，4 张候选，进入含手机部署和量化推理内容的笔记|true 2719.9 ms|收藏 93，深色空心星标 → 原生点击 1 次 → 已收藏。返回后同标题卡片在列表，再进入确认已收藏 94 并返回|12024 ms，含进详情至返回 8287 ms，其中收藏检查、点击及回读 2757 ms|
|抖音|先搜端侧大模型，通过桥选端侧大模型部署建议并进入一条端侧视觉模型视频。正式轮从该视频恢复，口令“打开抖音刷一条端侧视觉模型相关视频，相关的帮我收藏”|true 2382.8 ms|未选中，收藏1080，按钮 → 原生点击 1 次 → 已选中，收藏1081，按钮。重新进入仍为 saved|7775 ms，视频处理 3879 ms，含收藏检查、点击及回读 1295 ms|

小红书搜索与正式轮合计 22684 ms，分两次启动，中间排查和独立复查不计。抖音手动编排的搜索建议与选片未计入正式轮，普通搜索提交按钮不可点击，尚未验证单条抖音搜索口令直达收藏。两次桥点击均 performed/changed，确认依据为同一内容的控件状态，计数仅作旁证。

小红书未收藏控件不提供 checked 语义。仅对本机已核验的深色底栏按钮及计数文案，在内存检查空心星标，复读内容和控件后才允许点击，其他布局保持 unknown。需 Pillow。抖音仅排除实测未聚焦底栏评论占位符。收尾进一步收紧为无模型不执行 Hybrid 收藏、星标仅辅助点击前判定、点击后必须树回读，离线复测通过。

**抖音独立负例轮** 共 19144 ms，4 次翻页，收藏 0/5。广告 1779 ms，三条无关视频 4510、4006、4698 ms（模型分别 false 2667.6、2009.8、2809.6 ms，均无关键词），直播 214 ms。广告和直播跳过推理。样本有限，不外推总体误藏率。

### 回归与交接

- `tools/start.cmd` 通过。`python -X utf8 -m unittest discover -s tests` 共 205 项，204 通过，缺本地 ui.xml 跳过 1。新增 7 项，覆盖模板、截断、两应用正反例、无模型拒绝、星标和回读以及录音计划。暂存检查通过。
- [五句采集清单](../docs/asr_recording.md) 用 `tools/record_asr.cmd` 输入 `social_p01_quiet` 等新代号，已检查入口加载 s01 并退出。原 30 条不变，社媒离线评分比较完整计划，不调用设备。未采集新录音。
- 模型进程已停，两条本轮转发已移除，已核验原输入法、无障碍关闭、桌面 com.miui.home。未提交屏幕、音频、作者或设备标识。

## 2026-12-26 · Codex · 社媒 WAV 回放与撤回保护

`feat/codex-core` 基于 `origin/main` bcc8586，继承 74e5eb7，代码 `0ad486da011818bcbebb4a95fca028e6951b4f28`。仅本分支，可独立 revert。本地 6 个 MiniMax 合成音色 × 5 句，共 30 条 WAV，清单 SHA256 全部匹配。不是独立真人样本。未提交原始音频、模型或设备数据。

**离线回归**。`python -X utf8 tools/bench_asr_commands.py --social-tts --noise`。修复前按原始 PCM 识别有 15/18 条正例进社媒路由，仅 6/18 完整计划正确。9 条把“端侧”写成“端测”，仅在 ASR 的“端侧视觉模型”和“端侧大模型”完整主题槽纠正。港普合成音色三条正例仍拒绝，不猜测损坏的动作或应用名。修复旧清单只核对 social 大类及干净 PCM 重量化偏差，按应用、动作、主题、条数、收藏和详情授权逐项对比。

|条件|完整计划正确|错误计划被放行|负例误路由|错误收藏授权|
|---|---|---|---|---|
|原声|15/18|0/18|0/12|0/30|
|雨声 15 dB|15/18|0/18|0/12|0/30|
|雨声 5 dB|8/18|1/18|0/12|0/30|
|吸尘器 15 dB|15/18|0/18|0/12|0/30|
|吸尘器 5 dB|14/18|0/18|0/12|0/30|

原声 CER 9.11%，P50/P90 209/271 ms。同组混音复用原声。雨声 5 dB 曾将“算了停下”听成“看看听看”、“别收藏”听成“您收藏”，修前 2/12 误路由，现澄清。余下错误把“五条”听成“午茶”，按 1 条主题浏览解析，未授权收藏。含糊语音只说“收藏”需澄清，建议明确说“相关的帮我收藏”。

**真机**。小米 13，桥 0.2.1，手机 B03 1.5B CPU。m01_normal 的 5 条 WAV 逐条调用 Hybrid CLI，`--audio-file <WAV> --asr-model-dir data/asr --live-a11y --social-llm --base-url http://127.0.0.1:18083 --verify-existing`。另在实测入口校验预期计划、禁止收藏执行器及收藏点击。下表含逐条模型加载及识别，不含服务启动。未新增或取消收藏。

|编号|结果|桥动作|总 ms|
|---|---|---|---:|
|01|抖音浏览 5 条，含跳过直播 1 条|翻页 4|14605|
|02|端测视觉模型 → 端侧视觉模型，关键词及模型均否（3013.9 ms），未核实收藏状态|0|9117|
|03|端测大模型 → 端侧大模型，搜索命中 3 张候选，进详情后模型真（5261 ms）、关键词否，返回列表，未核实收藏状态|点击 3、返回 1|22685|
|04|算了停下，cancelled|0|1786|
|05|别收藏，cancelled|0|1508|

两次 partial 不能计为未收藏。下一步检查小红书候选标题与详情正文前 73 字的证据差异，保留双重判断。停服、移除本轮转发，已核实桌面、原输入法及无障碍关闭。`tools/start.cmd` 通过，全量 `python -X utf8 -m unittest discover -s tests` 209 项，208 通过，1 项缺本地 ui.xml 跳过。暂存检查通过。

## 2026-12-26 · Codex · 运行中撤回

- `feat/codex-core` 快进至用户已合并的 `dc7b2b45ddc379df0aae9ca3d69218f22b4623e3`，与 897d8a1 文件树一致。本节所在提交仅补暂停语法及回归，可单独 revert。
- 独立终稿及社媒句尾的「停一下」「等等先停一下」「等一下」「暂停」含标点变体进入 cancelled。沿用 SocialControl 锁，普通 reject 和非终稿不锁停。社媒句尾与暂停词完全重合时优先停。便签正文及普通主题中间词有对照测试。
- 7 种表达 × 独立、抖音句尾、小红书句尾。模拟桥先返回一次，注入撤回终稿再送入正常命令，下一次返回被拦截，21 组桥调用计数均保持 1。未接设备，未加监听，未验证实时收音或中断已发出的动作。
- `tools/start.cmd` 通过。虚拟环境 `python -X utf8 -m unittest discover -s tests -p test_hybrid_social.py` 24 项通过，`python -X utf8 -m unittest discover -s tests` 211 项中 210 项通过，缺本地 ui.xml 跳过 1 项。下一步由用户复核合并。


## 2026-12-26 · Codex · 连续社媒输入和版本化控制

- 负责人 Codex，feat/codex-core，基线 origin/main 2607659。本节和实现同一提交，可直接 revert。用户复核合并。没有连接设备、麦克风、Colab 或加载 B04。
- 可选本地依赖 sounddevice、numpy、sherpa-onnx。电脑端使用 python hybrid_agent.py --mic --asr-model-dir data/asr --dry-run，Ctrl+C 退出。默认仅解析，非流式 WAV 与文本仍保留。20 ms PCM16 帧，能量 VAD，静音 1.8 秒结束，单个 SenseVoice 解码器。400 ms 时有 11 次被拆开的负例前缀误触发，调整后 --social-tts --vad 70 条各一段，完整 24/30，错误计划 3/30，负例 0/40，错误收藏 0/70，风险拒绝 16/16，停止 23/24。短间隔可能合句，持续噪声可能无法断句。未测实际麦克风。
- SocialControl.submit 使用递增终稿号。暂停、停下可继续，算了不可恢复，别收藏了降权，换主题清除收藏权限，改数量按总数减已完成项。版本变化后串行重进执行器并重新读页面，可能重搜或重看当前项。旧推理不可派发，模型与关键词门禁及 verify-existing 保留。PlannerTask 为只读快照。当前桥调用不能撤回，派发锁可能等待在途调用，输入法恢复属于清理。
- python tools/bench_asr_commands.py --social-tts --noise，6 组旧版 + 4 组新版，独立真值 asr_social.json 和 social_v2.json。下表每行复用 70 条。耗时为解码和路由毫秒。停止含旧版否定，风险要求严格 reject。

|条件|完整计划|错计划放行|负例触发|错误收藏|风险拒绝|停止|P50/P95|
|---|---|---|---|---|---|---|---|
|原声|26/30|1/30|0/40|0/70|16/16|23/24|166.18/269.64|
|雨声15|25/30|2/30|0/40|0/70|16/16|23/24|160.16/270.88|
|雨声5|14/30|5/30|0/40|0/70|16/16|20/24|160.63/257.84|
|吸尘器15|25/30|2/30|0/40|0/70|16/16|23/24|155.31/255.94|
|吸尘器5|22/30|3/30|0/40|0/70|16/16|23/24|157.37/261.02|

- python tools/bench_voice_stop.py 双线程动作间隙 1000 次，终稿到锁停 P50/P95/max 0.0102/0.02451/0.2454 ms，新增动作 0，不含端点等待、解码或在途桥调用。tools/start.cmd 通过，python -X utf8 -m unittest discover -s tests 共 247 项，246 通过，缺 ui.xml 跳过 1。下一步用 tools/minimax_controls.jsonl 按序生成单独的连续控制场次，按 gap_ms 拼接，在模拟任务仍运行时验证各步，不混入独立单句集。无需真人录音。


## 2026-12-28 · Codex · 连续控制的撤权与任务版本

- 负责人 Codex，feat/codex-core，前次提交 bd1af6077cb83aa27edd3a9b620d9a614f163d7a。本节与实现同一提交，可单独 revert。主线 2607659 已包含在分支中，交用户合并。
- 修复运行中疑似损坏的撤回终稿返回澄清后仍可收藏的问题。ASR 的 ambiguous_save、unclear_social_topic 会暂停并撤权，明确继续也只读。普通拒绝和 partial 保持原状态。暂停、取消或结束的任务快照不再显示可执行动作。
- 监听线程在输出前绑定本次版本，每个版本仅领取一次。进度不回退。任务结束后旧凭证失效，Hybrid 忽略被替代任务的成功状态，保留已发生的动作计数。
- 轻量验证通过。入口及改动 Python 文件编译检查、git diff --cached --check。用 python -B -X utf8 -m unittest 指定 test_voice_control.VoiceTests 的 9 个纯文本及 mock 用例（排除 test_manifest 和 test_continuous_pcm），加 test_hybrid_social 中 test_voice_stop 和 test_final_pause_blocks_next_bridge_action，11/11 通过。tools/minimax_controls.jsonl 的 10 步预制文本按序通过。模拟线程在 5 条任务完成 1 条时撤权、暂停、继续，旧收藏调用 0，恢复后余 4 条且无收藏权限。
- 未运行全量测试、音频评测、推理或压测，未使用设备或云端。连续控制 WAV 尚缺，真实识别、VAD 时延及在途桥调用未验证。后续仅在用户确认的云端验证 MiniMax 音频。


## 2026-12-30 · Codex · Cartesia 可选语音入口

- 负责人 Codex，feat/codex-core，快进到 origin/main 617a11417d5f58e1cffd671cec8f61a40346447c 后开发。本节与实现同一提交，可单独 revert。用户负责合并。
- [配置和 Colab 单条联调](../docs/cartesia_voice.md)。显式选择 Cartesia 才发送音频。Ink Preview 自动断句，仅非空终稿通过同一 Hybrid 控制器，断线取消。Sonic 只合成固定反馈，可选导出回复或耳机播放。模型与关键词双重门禁、verify-existing 保持。WAV 无真机权限。加入组合改口与按需脱敏事件记录，默认不用于训练。
- tools/start.cmd、修改脚本和文档示例编译、暂存检查通过。虚拟环境 PYTHONPATH=tests，python -B -X utf8 -m unittest 指定 test_cartesia_voice 11 项和 test_voice_control 的预制脚本、监听打断、过期版本、模糊撤回、去重及迟到模型替身 6 项，17/17 通过。均为 mock，无模型推理、批量评测、麦克风、手机、云端会话或付费 API 请求。
- 真实鉴权、预览模型中文准确率、音频输出、回声及网络中断时延待测。本机未安装可选 websockets。待用户批准指定 Colab，向 Secrets 配置独立密钥，使用单条已授权 MiniMax 合成 WAV 验证。设备联调另行授权。


## 2026-12-30 · Codex · Windows Cartesia 客户端

- 负责人 Codex，feat/codex-core，前次提交 46229e2010e63979b22abcee82ad8844bf9441cf。双击 [tools/cartesia.cmd](../tools/cartesia.cmd) 配置专用 Windows 通用凭据。仅保存不联网，明确启动后才使用云端识别，语音播报可选。启动器固定为仅解析，未提供真机或本地模型选项。回滚可 revert 本节所在提交，凭据由用户在 Windows 凭据管理器中单独管理。
- 虚拟环境补齐 websockets 15.0.1 与 pywin32 312，已有 sounddevice 0.5.6。入口编译、修改脚本语法、隐藏窗口布局与 git diff --cached --check 通过。python -B -X utf8 -m unittest 指定 test_cartesia_windows 及 test_cartesia_voice 的缺密钥、缺音色、入口守卫和模拟 WAV 传输，共 7 项通过。
- 凭据写入使用内存替身验证，未写入真实凭据，未启用麦克风、手机、模型或云端请求。下一步由用户在本机填写密钥，服务端鉴权、实际收音和播报仍未验证。合并由用户负责。


## 2026-12-30 · Codex · Windows 密钥保存修复

- 负责人 Codex，feat/codex-core，基于 6a5a1489de818c15b5c37be8c8af12698f236b64。pywin32 312 的 CredWrite 需要字符串，CredRead 返回 UTF-16LE 字节。原模拟存储未区分输入与返回类型，真实写入抛 TypeError 且误报权限。已修正写入、模拟存储及脱敏报错。
- tools/start.cmd 与 python -B -X utf8 -m unittest discover -s tests -p test_cartesia_windows.py 通过（3/3）。用独立随机临时条目和占位值，验证实际 Windows 写入回读及隐藏窗口「仅保存」路径，均通过并清理测试条目。未写用户项目凭据，未调用 API、加载模型、开麦或连接设备。用户需重新打开启动器，实际鉴权待验证。可单独 revert，交用户合并。


## 2026-12-30 · Codex · Windows 麦克风启动诊断

- 负责人 Codex，feat/codex-core，基于 cde6892588d7eefb6a7577b0c41dc99b4c24a171。复现 sounddevice 已安装但缺少 _cffi_backend 导致启动在连接前退出。项目虚拟环境补装 cffi 和 pycparser，pip check 通过。增加服务连接、首帧发送及语音检测提示，按错误类型提示依赖、授权、额度或设备问题，不回显服务响应正文。
- 入口编译和 git diff --cached --check 通过。7 项轻量定向 unittest 通过，包含启动器配置 3 项、模拟握手失败、首帧提示、断线撤权、模拟 WAV 传输。另用隐藏窗口、假密钥、模拟音频和服务响应验证点击后解析为抖音浏览 5 条。仅读默认输入设备元数据，未采音、读取真实密钥、请求付费接口、连接手机或加载本地模型。真实鉴权和收音待用户重启确认。代码可单独 revert，交用户合并。
