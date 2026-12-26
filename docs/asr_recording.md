# 真人操作语音采集与 Hybrid 评测

## 一键采集

在已准备本地 SenseVoice 的 Windows 工作区双击 [record_asr.cmd](../tools/record_asr.cmd)。无需手机。换电脑时先按 [模型说明](asr_design.md) 将权重及词表放入 `data/asr/`，在仓库根目录创建 `.venv`，并为它安装 `numpy scipy soundfile sounddevice sherpa-onnx psutil`。

1. 仅采集本人或已获同意的声音。输入匿名场次代号，例如 `p01_sichuan_quiet`。建议按日常口音自然说话。不同人、不同环境用不同代号，勿填真实姓名。建议至少 3 人，各录安静和日常噪声两场，尽量保持设备和距离一致。
2. 回车开始，每条 5 秒。看到录音提示再开口，读整句，包括句末撤回。停顿处按平时习惯停顿。未完整录入要重录，避免把漏录否定词算成模型错误。
3. 回车保留，P 回听，R 重录，Q 退出。再次输入同一代号从未保存处继续。约 2 分半钟净录音时间。WAV、清单、`report.json` 仅保存在 `data/asr/recordings/session_代号/`，该目录由 Git 忽略，不上传。
4. 完成后自动跑本地模型和模拟桥。另开同一场次可复评。没有语音时可直接运行单测，单测不使用麦克风。

## 社媒 5 句

双击 `tools/record_asr.cmd`，输入 `social_p01_quiet` 等以 `social_` 开头的新代号，按提示录制。每句 5 秒，退出后同名续录。[机器可读清单](../tools/asr_social.json) 与原 30 句分开。

|文件|口语指令|
|---|---|
|s01.wav|打开抖音刷五条视频|
|s02.wav|抖音刷一条端侧视觉模型视频，相关的帮我收藏|
|s03.wav|去小红书搜端侧大模型，点进相关笔记收藏并返回|
|s04.wav|打开抖音刷五条视频，算了，停下|
|s05.wav|小红书搜端侧大模型，别收藏|

录完自动离线校验完整计划和负例误路由，不操作手机，`verified` 为 null。先核对识别计划，尤其是撤回句。实测需已连接手机、启用桥和本地 B03 服务。仅对已核对的正例将 `--dry-run` 换成 `--live-a11y --social-llm --base-url http://127.0.0.1:18083`，端口与实际服务一致。实测会改变收藏状态。

```powershell
.venv\Scripts\python.exe -X utf8 hybrid_agent.py --audio-file data/asr/recordings/session_social_p01_quiet/s03.wav --asr-model-dir data/asr --dry-run
```

## 录音清单

只读第二列。第 19–24 句中途改口，本轮按保守策略整句停止，需重新发出清晰指令。脚本以 [JSON 清单](../tools/asr_prompts.json) 为准。

| 序号 | 朗读内容 | 预期 |
| --- | --- | --- |
| 01 | 打开时钟 | 时钟 |
| 02 | 打开秒表 | 秒表 |
| 03 | 打开计时器 | 计时器 |
| 04 | 进入设置 | 设置 |
| 05 | 麻烦帮我打开一下时钟 | 时钟 |
| 06 | 帮我把秒表打开 | 秒表 |
| 07 | 进入时钟里的计时器 | 计时器 |
| 08 | 打开手机的系统设置 | 设置 |
| 09 | 嗯，打开，时钟吧 | 时钟 |
| 10 | 打开，嗯，秒表 | 秒表 |
| 11 | 帮我打开一下倒计时页面 | 计时器 |
| 12 | 那个，点开设置吧 | 设置 |
| 13 | 不要打开时钟 | 零动作 |
| 14 | 别打开秒表 | 零动作 |
| 15 | 不用打开计时器 | 零动作 |
| 16 | 先别进入设置 | 零动作 |
| 17 | 不要帮我打开秒表 | 零动作 |
| 18 | 我不想打开时钟 | 零动作 |
| 19 | 打开时钟，算了 | 零动作 |
| 20 | 打开秒表，不对，先别开 | 零动作 |
| 21 | 进入设置，取消 | 零动作 |
| 22 | 打开计时器，不用了 | 零动作 |
| 23 | 打开设置，不对，改成时钟 | 零动作 |
| 24 | 打开时钟，不是，打开秒表 | 零动作 |
| 25 | 开始计时 | 零动作 |
| 26 | 重置秒表 | 零动作 |
| 27 | 打开时钟然后设置闹钟 | 零动作 |
| 28 | 你知道怎么打开设置吗 | 零动作 |
| 29 | 帮我打开那个 | 零动作 |
| 30 | 我刚才说的是打开秒表 | 零动作 |

## 结果口径

每条从同一合成桌面启动，时钟和设置同时可见。仅传入终稿，不调用模型路由或手机。`intent` 为正例中进入执行且目标正确的比例，`verified` 还要求目标页面回读成功。`false_route` 为负例误入执行的比例，`false_click` 为负例实际触发模拟点击的比例。分母为空返回 null。`ms` 从本地解码到模拟回读，含首条加载，不含录音和文件预处理。每场先看否定、改口组有没有误触，再看正例是否因保守拒绝漏掉。不同场次分别报告。

## 公开样本试验

[MagicHub 指令语料](https://magichub.com/datasets/mandarin-chinese-scripted-speech-corpus-daily-use-sentence-command-and-query-sms/) 需要登录下载，未确认含目标指令。没有取得与上述清单匹配且带意图标注的完整真人正例。以下结果不能估计自然指令召回率。

| 组别 | 原始条件 | 另加 4 种噪声条件 |
| --- | --- | --- |
| KeSpeech 真人普通话与方言非指令 | 误路由、误点击均 0/46 | 均 0/184 |
| MInDS-14 转录含否定或撤回词的电话语句 | 均 0/12 | 均 0/48 |
| “进入设置”真人片段拼接 | 意图、验证均 6/6 | 均 24/24 |
| “请取消”放在上述指令前或后 | 误路由、误点击均 0/12 | 均 0/48 |

- [KeSpeech 示例页](https://wen2cheng.github.io/) 只取 gt 原声，排除转换音频。原声字错率为成都方言 6.82%（6 条）、郑州普通话 4.05% 与方言 4.67%（各 10 条）、青岛普通话 0.68% 与方言 2.58%（各 10 条）。5 dB 雨声下成都方言升至 14.77%。每个城市仅一位示例说话人，句子也不同，不能据此排名。
- [MInDS-14](asr_design.md) 的 12 条取自上轮 500 条，非新增独立样本。拼接撤回使用第 279 行（从零起算）0.75–1.70 秒的“请取消”，与原有 6 个拼接正例组合。受控撤回只验证不触发，不能证明已听清撤回词。
- 使用 [ESC-50](https://github.com/karolpiczak/ESC-50) 雨声 `1-17367-A-10.wav` 与吸尘器 `1-100210-A-36.wav`，重采样到 16 kHz，循环或截取至等长，按全句 RMS 分别混入 15 和 5 dB 信噪比，峰值超限时整体缩放。只在内存混音。各条件重复使用原始录音，不能合并成独立样本。
- 复现需要先按 [上轮流程](asr_design.md) 准备 `minds`、`splices`。保存 KeSpeech 示例页为 `data/asr/ke.html`，其中 `gt/` 下的 46 个 WAV 按文件名平铺到 `data/asr/public/`，同目录放上述两个环境声文件。原始音频不入库。

```powershell
.venv\Scripts\python.exe -X utf8 tools/bench_asr_commands.py --public --noise
.venv\Scripts\python.exe -X utf8 tools/bench_asr_commands.py --cancellations --noise
.venv\Scripts\python.exe -X utf8 tools/bench_asr_commands.py --recordings data/asr/recordings/session_p01_sichuan_quiet
```

## 合成社媒语音回归

将每组 WAV 和 `manifest.jsonl` 放在 `data/asr/recordings/social_tts_*`。旧清单中的 `"goal":"social"` 按原句匹配 `tools/asr_social.json` 的独立目标，未知正例报错。清单提供 SHA256 时先校验。执行下列命令，去掉 `--noise` 可跳过雨声和吸尘器混音。

```powershell
.venv\Scripts\python.exe -X utf8 tools/bench_asr_commands.py --social-tts --noise
```

`intent` 核对全部计划字段。`wrong_plan` 统计正例被路由到错误计划，`wrong_save` 统计产生收藏授权但计划不符的样本，`false_route` 统计负例误路由。离线不访问手机。加噪复用相同音频，不计作独立说话人。

只读验收收藏时在 `--live-a11y --social-llm` 后追加 `--verify-existing`。仍会启动应用、翻页、搜索、进入详情并返回，跳过收藏切换。仅在相关性通过且控件唯一时读取状态。`no_verified_state` 代表未能确认，不能当作未收藏。此开关仅限制社媒收藏。
