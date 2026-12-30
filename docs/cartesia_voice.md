# Cartesia 语音入口

默认仍走原来的本地适配器。只有显式传入 `--asr-provider cartesia` 或使用下方专用启动器开启麦克风才使用 Cartesia。此模式会把所选音频发送到第三方，使用模型额度。不开 Managed Agents，不回退到本地模型。密钥不放入代码、命令行参数、对话或仓库。

## Windows 本机客户端

1. 双击 [tools/cartesia.cmd](../tools/cartesia.cmd)。它使用项目的 `.venv`，不需要训练 Notebook、Colab 或本地语音模型。新装环境的可选依赖为 `websockets>=15,<16`、`pywin32>=311`、`sounddevice` 和 `cffi`。用项目虚拟环境的 `python -m pip check` 检查缺失依赖。
2. 在 Cartesia API Key 框内粘贴项目密钥。只做识别可以留空 Voice ID。需要中文播报时填写音色的 UUID，戴好耳机并勾选播报。
3. 点击「仅保存」会写入并回读当前 Windows 用户在本机的通用凭据 `PocketGUI/Cartesia`，不联网，不开麦。再次打开时密钥栏保持空白，留空沿用原密钥。粘贴新密钥后保存即可替换。可在 Windows 凭据管理器的 Windows 凭据中删除该条目。
4. 点击「保存并开启麦克风」才会上传连续音频，按 Ctrl+C 停止。启动器固定为仅解析，屏幕显示脱敏的计划状态，不会连接手机或自动写日志。可用「暂停」「继续」「算了」检查控制状态。保存成功只表示凭据已回读，服务端鉴权在连接时进行。
5. 终端依次提示连接成功、麦克风已开启和检测到说话。看到「麦克风已开启」后再说指令。没有勾选播报时只有文字反馈。若只有连接成功提示，请检查默认输入设备及麦克风权限。

直接运行命令行入口时，显式设置的 `CARTESIA_API_KEY` 优先；Windows 上未设置时才读取专用凭据。双击启动器始终选用 Windows 凭据。只在可信 Windows 用户下使用，其他以该用户权限运行的程序也可能读取该凭据。

## 可选的 Colab 合成音频联调

项目负责人批准 Colab 和单次 API 用量后，在含本分支的 Colab 项目根目录执行。用单条经许可的 MiniMax 合成 WAV，16 kHz 单声道 PCM16，最多 30 秒。不要上传真人录音或手机数据。

1. 在 [Cartesia Keys](https://play.cartesia.ai/keys) 创建独立的项目密钥。在 Colab Secrets 配置 `CARTESIA_API_KEY`，只给受信任笔记本读取权限。
2. 识别不需要音色。要试听中文回复，在 Cartesia Voice Library 选择普通话音色，把 Voice ID 作为 `CARTESIA_VOICE_ID` 保存。
3. 在授权的运行环境安装可选依赖 `%pip install "websockets>=15,<16"`。WAV 无需声卡、GPU 或本地 ASR 权重。

以下单元只在主动运行时调用 API。把路径替换为已授权的样本。默认仅做 STT，设为 True 时再调用一次 TTS。子进程只收到本次所需的 Cartesia 配置。

```python
from google.colab import userdata
import os
import subprocess
import sys

reply = False
env = {"PATH": os.environ["PATH"], "CARTESIA_API_KEY": userdata.get("CARTESIA_API_KEY")}
command = [sys.executable, "-X", "utf8", "hybrid_agent.py",
           "--asr-provider", "cartesia", "--audio-file", "sample.wav", "--voice-log"]
if reply:
    env["CARTESIA_VOICE_ID"] = userdata.get("CARTESIA_VOICE_ID")
    command.append("--reply-wav")
try:
    subprocess.run(command, env=env, check=True)
finally:
    env.clear()
```

WAV 模式禁止真机执行。输出的 running 是模拟任务的计划状态。用“打开抖音刷五条视频”核对 app、goal、count 和 allow_save，预期为抖音、browse、5 和 false。再单独授权测试撤回与修改。文件末尾会发送 close 并等待剩余终稿，未收到有效终稿时返回错误。加 `--reply-wav` 后只导出最后一条固定状态提示，文件在 `data/asr/voice_replies/`。可以在 Colab 用 IPython.display.Audio 试听。

## 连续输入

在另行获准、有音频设备的可信主机上，安装 sounddevice 和系统 PortAudio。选择 `--mic` 代替 `--audio-file` 即会打开麦克风并上传连续音频，包括静音。使用 Ctrl+C 退出。云端 Colab 的声卡入口不能直接读取用户电脑的麦克风。

- 默认仅解析。可选 `--speak` 在主机播放短提示，建议佩戴耳机，避免回声。与 `--reply-wav` 互斥。
- `--dry-run` 保持离线，不能和 Cartesia 组合。联网解析无需加该参数。系统 `--use-llm` 保持关闭。
- 真机操作须重新核对设备、分辨率、目标应用并独立授权。只有麦克风模式显式加 `--live-a11y` 才绑定现有社媒执行器。保留 `--verify-existing`、模型和关键词门禁。服务无权决定点击。
- [Ink 自动断句](https://docs.cartesia.ai/api-reference/stt/turns/websocket) 使用 ink-preview 和中英文语言提示。turn.start 取消语音播报，只有同一轮首个非空 turn.end 可提交。中间转写不做动作。连接异常终止会话并取消任务，不自动重连或重放。故障检测、网络延迟和已派发动作仍有时间窗口。
- [Sonic 合成](https://docs.cartesia.ai/api-reference/tts/bytes) 使用 sonic-3.6，短句整段返回后分块播放。只发送固定状态文本，不发录音转写、搜索内容或页面。播报失败不会重新派发任务。
- `--voice-log` 按会话写入已忽略的 `data/asr/voice_events/`。记录相对时间、意图或执行阶段、状态、版本和可用的应用、动作、数量、收藏权限。无原始音频、转写、主题、屏幕内容或密钥。默认 training_eligible 为 false。这些日志用于排查状态，不能替代有授权的音频和独立真值。第三方留存以账户协议为准。

## 只用 mock 验证

`python -B -X utf8 -m unittest discover -s tests -p test_cartesia_voice.py` 使用预制文本、模拟传输和模拟音频设备，无需密钥或网络。
