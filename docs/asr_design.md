# 本地中文命令识别

**建议默认使用 Sherpa-ONNX + SenseVoice INT8 的 CPU 文件识别**。它可以在不启动推理服务、不加载 PyTorch 的情况下处理短句，模型和词表由本地目录提供。CLI 默认仍接收文本，只有指定音频文件才加载识别依赖。

## 选型依据

框架可装载不同模型。下表限定候选组合，中文口语表现列出要验证的能力。项目尚无同一音频集上的 CER、延迟与峰值内存对照，不能据此排列准确率。

| 候选 | 中文口语准确率评估重点 | 延迟 | 内存和离线依赖 |
| --- | --- | --- | --- |
| [faster-whisper small INT8](https://github.com/SYSTRAN/faster-whisper) | 多语种基线，检查中英混说、短句漏词及静音幻觉 | 分段自回归解码。官方 i7-12700K 八线程样例耗时 102 秒，不能推算手机单句延迟 | 该样例 RAM 1477 MB。需 CTranslate2、PyAV、本地多语权重与分词器 |
| [FunASR Paraformer-zh-streaming](https://github.com/modelscope/FunASR) | 中文流式基线，检查同音词、断句及末尾否定词 | 分块输出，首个 partial 与最后一次刷新分开计时 | 220M 参数，若用 FP32 仅权重约 880 MB，另计缓存。Python 方案预装 FunASR、PyTorch 和流式模型，按需另备 VAD |
| [Sherpa-ONNX SenseVoice INT8](https://k2-fsa.github.io/sherpa/onnx/sense-voice/index.html) | 中文及粤语短句候选，重点测口音、量化引入的错字、数字与否定词 | 本版整句结束后一次 CPU 解码，无增量识别。复用识别器以摊薄冷启动 | INT8 降低权重占用，RSS 需另测。需 sherpa-onnx、NumPy、本地 ONNX 和词表 |

## 文件输入

在有对应 Python wheel 的环境预装 `numpy` 和 `sherpa-onnx`。从上方官方模型页准备 SenseVoice 多语言 INT8 包，将同一版本的 `model.int8.onnx` 和 `tokens.txt` 放在同一目录。运行期不下载任何文件。示例路径由操作者替换。

```powershell
python -X utf8 hybrid_agent.py --audio-file data/command.wav --asr-model-dir data/sensevoice --replay-clock
python -X utf8 -m unittest discover -s tests -p test_asr_adapter.py
```

每个文件限一条命令，16 kHz 单声道、16 位 PCM WAV、最长 30 秒。静音或空白终稿要求澄清，损坏文件、缺依赖或模型返回 `asr_unavailable`，不会转入其他识别器。程序不落盘音频和转写。使用 [官方 Python 接口](https://github.com/k2-fsa/sherpa-onnx/blob/master/sherpa-onnx/python/sherpa_onnx/offline_recognizer.py) 的 `from_sense_voice`，CPU 两线程，语言 zh。

## 接口与验证

- `MockASR` 回放事件。`AudioFileASR` 可替换 PCM 解码函数。`StreamingASR.feed` 预留本地采集端，每次话轮使用一个 `ASRSession` 串行接收 `Transcript`。流式实现需自行管理端点和缓存，停顿不等于命令结束。
- 中间态仅返回 `pending`。终稿必须是完整修订文本，只有布尔 `True` 才能提交，调用前先关闭本话轮，重复终稿不再触发。文件内停顿不拆成多次动作。`--use-llm` 默认关闭，输入层没有模型门禁例外。
- 本轮用合成 PCM、模拟解码及现有时钟回放验证传输和路由。真实麦克风、权重推理和手机性能待测。建议同一批 100 条授权短句按普通话、口音、停顿、否定修正、背景噪声各 20 条，另测静音。分别统计字错率、目标和参数完全匹配率、否定误执行数、冷启动、末帧至终稿 P50/P90 与峰值 RSS。先要求中间态和否定句零动作，再按目标正确率、P90 和内存决定默认模型。
