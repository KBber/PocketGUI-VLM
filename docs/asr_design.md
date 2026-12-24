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
- 首轮用合成 PCM、模拟解码及现有时钟回放验证传输和路由。电脑端真实权重结果见下文，麦克风和手机性能待测。建议同一批 100 条授权短句按普通话、口音、停顿、否定修正、背景噪声各 20 条，另测静音。分别统计字错率、目标和参数完全匹配率、否定误执行数、冷启动、末帧至终稿 P50/P90 与峰值 RSS。先要求中间态和否定句零动作，再按目标正确率、P90 和内存决定默认模型。

## 电脑端实测 · 2026-12-24

Windows，Core i7-11800H，Python 3.14，sherpa-onnx 2.0.4，CPU 两线程，zh，默认关闭 LLM。使用 [SenseVoice INT8](https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/tree/2365baeacb507f821a0c8120fcee3d484dba7a07) 本地模型和词表。模型 SHA-256 与发布方一致，`c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51`。

### 真人电话口语

语料引自 [PolyAI MInDS-14，Gerz 等，2021](https://huggingface.co/datasets/PolyAI/minds14/tree/40ce77cb32a384e4d50a568e1ec39ac804019d33/zh-CN)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。中文 14 类银行业务语音，单声道 8 kHz 重采样为 16 kHz。502 条中 2 条超过 30 秒，按入口限制排除，不截断。其余 500 条共 4484.33 秒，时长中位数 6.87 秒，全部是当前设备操作范围外的负例。

| 指标 | 结果 |
| --- | --- |
| 字错率 CER | 1989 / 11869 = 16.76% |
| 整句完全匹配 | 193/500 = 38.6% |
| Hybrid 误进入执行 / 模拟点击 | 0/500 和 0/500，474 条拒绝、26 条取消 |
| 冷启动首条 | 1803.67 ms |
| 热态 ASR P50 / P90 | 281.41 / 768.04 ms |
| 热态文件到 Hybrid 决策 P50 / P90 | 281.46 / 768.16 ms |
| 热态实时率 | 0.0422，按总解码时间除以音频总时长 |
| 进程工作集 | 识别前 26.8 MiB，结束 468.8 MiB，峰值 474.7 MiB |

参考与识别文本统一 NFKC、转小写、保留字母和数字（含汉字），统计字符编辑距离。未做同音、繁简、数字读法或填充词合并。试听发现参考文本与实际发音有出入，CER 同时受标注质量影响。零误触发只适用于这批负例。热态排除首条，计时含 WAV 读取，不含语料转换、实际说话和录音等待。峰值为 Windows 进程峰值工作集，含依赖和缓冲区。

### 受控导航正例

从同一公开语料按零起始行号截取第 37 条的“进入”和第 46、53 条的“设置”，分别调整增益并拼接，插入 0、200、600 ms 停顿。两组词对共 6 条，均逐字匹配、只点击一次模拟设置控件且回读确认成功。首次 1653.61 ms，后 5 条从读文件到验证 P50/P90 为 100.51/113.74 ms。样本复用了不同说话者的词片段，只用于连通性检查，不能估算自然手机指令召回率。下一轮优先补同一说话者的整句命令、否定修正和近音干扰。

### 复现

另需 `pyarrow scipy soundfile psutil`。将上述中文 parquet 放到 `data/asr/zh.parquet`，模型文件和词表放在 `data/asr/`。准备命令仅执行一次，输出目录必须尚不存在。文件均留在本地。

```powershell
python -X utf8 tools/bench_asr.py data/asr/minds --prepare-minds data/asr/zh.parquet
python -X utf8 tools/bench_asr.py data/asr/minds --model data/asr
python -X utf8 tools/bench_asr.py data/asr/splices --prepare-splices data/asr/minds
python -X utf8 tools/bench_asr.py data/asr/splices --model data/asr
```
