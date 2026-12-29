# PocketGUI-VLM

**端侧界面定位 · Mobile GUI grounding**

Windows 在仓库根目录运行 [`tools/start.cmd`](tools/start.cmd)，用 Python 编译检查脚本，不连接设备。

从 [`demo_auto_tap.py`](demo_auto_tap.py) 开始。先离线检查入口。真机点击前核对设备、分辨率和目标应用并征得授权。 [协作与版本规范](AGENTS.md)

[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-PocketGUI--VLM--3B--GGUF-yellow)](https://huggingface.co/asas2026/PocketGUI-VLM-3B-GGUF)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)

> **面向 Android 端侧的隐私感知多模态 GUI 视觉操作智能体（On-Device Phone-Use Agent）**  
> 基于 `Qwen2.5-VL-3B-Instruct` 两阶段后训练（QLoRA SFT + GRPO）与 `llama.cpp` 混合精度量化，在 **小米 13（骁龙 8 Gen 2 / `1080×2400` / 免 Root）** 实现完全离线的端侧视觉定位与真机点击闭环。
>
> **端侧量化模型下载（Hugging Face）**：[asas2026/PocketGUI-VLM-3B-GGUF](https://huggingface.co/asas2026/PocketGUI-VLM-3B-GGUF)（`pocketgui-3b-q4_k_m.gguf` 1.80 GiB + `mmproj-f16.gguf` 1.25 GiB + `SHA256SUMS.txt`）

---

## 当前进展与离线入口

[项目分工与交接](log.md) · [anti 无障碍桥](logs/anti.md) · [Antigravity 模型与推理](logs/antigravity.md) · [Codex 语音与任务控制](logs/codex.md)

Hybrid 将文本或语音终稿转换为结构化目标，先检查拒绝和澄清条件，再规划、执行并回读验证。默认只解析，不连接手机。以下回放无需模型或麦克风。

```powershell
python -X utf8 hybrid_agent.py --instruction "帮我打开秒表"
python -X utf8 hybrid_agent.py --asr-text "嗯，打开……时中里的秒标吧" --replay-clock
python -X utf8 hybrid_agent.py --asr-text "打开秒表" --partial
python -X utf8 -m unittest discover -s tests
```

依次预期得到 `ready`、两次模拟点击后 `ok`、零动作 `pending`。本地 WAV 入口见 [ASR 选型与安装](docs/asr_design.md)，执行接口见 [Hybrid 回放](docs/hybrid_offline.md)。

### 小米 13 已核验结果

[实验日志](log.md) 记录了各轮配置和样本范围。取树耗时和整任务耗时分开统计。

| 项目 | 实测与结论 |
| --- | --- |
| C02 无障碍桥 | v0.1.7 复测桌面、设置、抖音、小红书，ping 与取树每场景各 20/20。取树 P50 分别为 51.8、148.4、337.6、73.4 ms，约 52–338 ms。早期桌面和设置相对 uiautomator 分别提速 42.8×、14.8×（约 15–43×）。 |
| C06 系统任务 | 版本查询和深色模式切换各 10/10，误完成均为 0。P50 分别为 28.76、25.58 秒，独立核对系统属性和夜间模式。 |
| C07 文本 E0 | 两模型各测 360 条（正负各 180）。微调 3B Q4_K_M 正例正确 158/180，负例误接受 148/180，误接受率单侧 95% 上界 86.76%。基座 Qwen2.5 1.5B Instruct Q4_K_M 分别为 89/180、21/180、16.36%。两者均未通过 2% 门禁。 |
| C08 视觉 | 固定 20 图，3B Q4_K_M 搭配 F16 投影。CPU / OpenCL 分别命中 13/20、14/20，均零文本乱码，CPU 有一次 180 秒超时。OpenCL 将服务端 VmRSS 从 3065.8 降至 1909.5 MB，省约 1.16 GB，但 P50 从 59.42 增至 115.30 秒。速度优先用 CPU。 |

**保持 `--use-llm` 关闭。** Hybrid 只有在 `--c07-report` 指向匹配数据集的有效报告、负例至少 150、错误数为 0、上界 ≤2% 且 `c07_gate_pass=true` 时才允许模型复核。使用 `--model-tag` 核对模型。B03 新权重需单独复测。

### 无障碍桥 v0.2.1

[动作协议](docs/a11y_actions.md) 支持身份校验点击、滚动和返回，v0.2.1 接线已离线验证，仍待整机复测。Hybrid 显式加 `--live-a11y` 才进入真机模式，不能与 `--replay-clock` 同用。`demo_auto_tap.py` 和 `social_agent.py` 可指定 `--ui-backend a11y` 或设置 `POCKETGUI_UI_BACKEND=a11y`，未设置时默认 `uiautomator`。切换后端请另开会话。桥接模式不回退到 ADB 坐标点击，未确认动作只回读。真机前须安装并启用匹配版本的桥，核对设备、分辨率和目标应用并获得授权。

## 视觉定位路径与模型下载

```text
[用户指令]
    │
    ▼
[ADB 截屏 + uiautomator 控件树] ──▶ [Android 端侧 llama.cpp (arm64-v8a)]
                                       ├─ pocketgui-3b-q4_k_m.gguf (1.80 GB)
                                       └─ mmproj-f16.gguf          (1.25 GB)
                                                    │
                                                    ▼
                                       <think>...</think><answer>{"action":"click","point":[x,y]}</answer>
                                                    │
                                                    ▼
                                       [Hybrid 无障碍树中心吸附] ──▶ adb shell input tap (x, y)
```

- **防泄漏数据工程**：基于 `OS-Copilot/OS-Atlas-data`（`mobile_domain`: `widget_captioning` + `ricosca`），严格按**截图文件级（Image-level Group Split）**切分为 `4,000` SFT / `1,500` GRPO / `400` Eval，坐标统一归一化至 `[0, 1000]`。
- **两阶段后训练**：在 Colab Pro（NVIDIA L4 24 GB）上使用 `ms-swift` 对 `Qwen2.5-VL-3B-Instruct` 进行 QLoRA SFT 冷启动与 GRPO 强化微调（`MAX_PIXELS=301056`，约 384 Visual Tokens/帧）。
- **混合精度端侧量化**：语言主干 `Q4_K_M`（1.80 GB）+ 视觉编码/投影 `FP16`（1.25 GB），兼顾手机内存与 GUI 坐标回归精度。
- **Android 原生部署**：使用 Android NDK r27c 交叉编译 `arm64-v8a`（`-march=armv8.2-a+dotprod`），在小米 13 免 Root 运行。
- **Hybrid 无障碍树中心吸附**：结合 `uiautomator` 控件树，将视觉模型落入控件框边缘/文字底边的预测点自动吸附至最小可点击父控件的几何中心。

---

## 当前实测数据（持续迭代中）

### 1. 400 条防泄漏测试集初版消融（Colab L4 · 待 `t1-eval-fix` 分支修复打分后重算）

| 阶段 | JSON 合规率 (%) | 动作意图准确率 (%) | Point-in-BBox 命中率 (%) | 命中条数 (/400) | 平均耗时 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Base（零样本） | 0.0 | 0.0 | 0.0 | 0 | 1313.3 |
| + QLoRA SFT | 100.0 | 100.0 | 71.50 | 286 | 2193.9 |
| + GRPO (750 Steps) | 100.0 | 100.0 | 71.25 | 285 | 2211.0 |

> **说明**：当前正在 `t1-eval-fix` 分支修复评测与奖励脚本中「缺 `point` 仍计命中/满分」的问题，并将补充 Base 原生公平基线、GGUF 量化版评测与 McNemar 配对检验。

### 2. 小米 13（骁龙 8 Gen 2）纯 CPU Profiling 基线

| 测试条件（`llama-mtmd-cli` · `--no-mmproj-offload`） | 冷启动加载 | 视觉编码（`mtmd batch`） | 端到端总耗时 | 内存占用（RSS） |
| :--- | :---: | :---: | :---: | :---: |
| `-t 4` / `max-tokens 384`（冷机） | ~9.8–12.2 s | 26.35 – 30.46 s | — | ~2.41 GB |
| `-t 5` / `max-tokens 256`（连续第 2 次） | ~9.9 s | 38.31 s | 87.24 s | ~2.41 GB |
| `-t 4` 连续 3 次满载温控曲线 | ~9.8–11.1 s | 26.35 s → 36.82 s → 66.65 s | — | ~2.41 GB |

### 3. 小米 13 真机零样本盲测案例

- **「抖音」**：原始预测 `[103, 659]` → 像素 `(111, 1582)` → 中心吸附命中 `抖音 [32,1313][286,1588]` → 修正点击 `(159, 1450)` ✅
- **「小红书」**：原始预测 `[825, 394]` → 像素 `(891, 946)` → 中心吸附命中 `小红书 [794,763][1048,1038]` → 修正点击 `(921, 900)` ✅

---

## 仓库结构

```text
PocketGUI-VLM/
├── README.md                                  # 项目说明
├── project_progress.md                        # 项目里程碑、实验归因与下阶段规划
├── PocketGUI-VLM 优化任务清单(本地 AI 执行版).md  # T0–T10 工程与端侧推理优化路线图
├── PocketGUI_VLM_Colab_Pro_AllInOne .ipynb    # Colab 全链路 Notebook（数据/SFT/GRPO/评测/GGUF/NDK编译）
├── demo_auto_tap.py                           # Android 真机交互式自动点击原型（含 Hybrid 中心吸附）
└── .gitignore                                 # 排除模型权重(.gguf)、原生二进制、截图与控件树(.xml)
```

> **分支说明**：
> - `main`：当前稳定基线；
> - `t1-eval-fix`：T1 共享打分模块 `scoring.py`、修复版 `plugins/grpo_rewards.py`、`eval/eval_t1.py` 及 16 项单元测试。

---

## 快速开始

### 1. 真机端侧点击原型（Windows + ADB）

1. 从 Hugging Face 下载量化模型（[asas2026/PocketGUI-VLM-3B-GGUF](https://huggingface.co/asas2026/PocketGUI-VLM-3B-GGUF)）：

```python
from huggingface_hub import hf_hub_download
for fn in ("pocketgui-3b-q4_k_m.gguf", "mmproj-f16.gguf"):
    hf_hub_download(repo_id="asas2026/PocketGUI-VLM-3B-GGUF", filename=fn, local_dir=".")
```

2. 将编译好的 `android_arm64_bin/` 与量化模型（`pocketgui-3b-q4_k_m.gguf`、`mmproj-f16.gguf`）推送至手机 `/data/local/tmp/pocketgui/`；
3. 手机开启 **USB 调试** 与 **USB 调试（安全设置）**；
4. 在项目目录运行：

```bash
python demo_auto_tap.py
```

### 2. 云端复现（Colab）

将 `PocketGUI_VLM_Colab_Pro_AllInOne .ipynb` 上传至 Google Colab（推荐 L4 / A100 GPU；纯评测亦支持 T4 `float16`），按章节顺序运行数据准备、SFT、GRPO、评测、GGUF 导出与 NDK 交叉编译。

---

## 后续优化路线（Roadmap）

详见 [project_progress.md](project_progress.md) 与 [PocketGUI-VLM 优化任务清单(本地 AI 执行版).md](PocketGUI-VLM%20优化任务清单(本地%20AI%20执行版).md)：

- [x] **T0** 现状盘点与版本基线锁定
- [ ] **T1** 评测与奖励修复（本地代码与单测已完成于 `t1-eval-fix`，待 Colab 重算 400 条消融表）
- [ ] **T2–T3** 分阶段耗时拆解与 `llama-server` 手机端常驻推理服务（消除 ~10 s 重复冷启动）
- [ ] **T4–T5** 约束解码（GBNF）、分辨率消融、KV Cache、线程绑核、Vulkan/OpenCL GPU 后端与 `mmproj-q8_0` 对比
- [ ] **T6–T8** 控件树三层路由（L1 规则 / L2 候选选择 / L3 视觉兜底）、执行后验证与安全护栏、飞行模式离线多步任务基准
- [ ] **T9** 端侧信息面板、无剪辑演示视频与最终消融总表
