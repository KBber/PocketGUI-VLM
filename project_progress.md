# PocketGUI-VLM 项目进度、实验结果与下阶段目标规划

> **项目定位**：面向 Android 端侧的隐私感知多模态 GUI 视觉操作智能体（On-Device Phone-Use Agent）  
> **更新日期**：2026-12-03  
> **云端工作路径**：`/content/drive/MyDrive/pocketgui_vlm/`  
> **本地测试路径**：`D:\pocketgui_test\`（目标真机：小米 13 / `fuxi` / 骁龙 8 Gen 2 / `1080×2400`）

## 一、总体里程碑进度一览

| 模块 | 当前状态 | 核心产出与关键指标 | 下阶段核心目标 |
| :--- | :---: | :--- | :--- |
| **1. 数据工程** | ✅ 已完成 | OS-Atlas Mobile 清洗与**截图级防泄漏切分**（4,000 SFT / 1,500 GRPO / 400 Eval） | 补充 200–300 条 ADB 中文 App 数据（父容器中心标注） |
| **2. VLM 后训练与评测** | ✅ 已完成 | Qwen2.5-VL-3B QLoRA SFT + 750 Steps GRPO；JSON 合规率 `0% -> 100%`，命中率 **`71.50%`** | Hard Mining 重跑 GRPO + 解冻 Projector，命中率冲 **`75%+`** |
| **3. 模型压缩与量化** | ✅ 已完成 | 混合精度 GGUF：`pocketgui-3b-q4_k_m.gguf`（~1.80 GB）+ `mmproj-f16.gguf`（~1.25 GB） | 导出 `mmproj-q8_0.gguf`（~650 MB）并完成 FP16 vs Q8_0 消融 |
| **4. Android 真机部署** | ✅ 已跑通 | NDK r27c 交叉编译 `arm64-v8a`；小米 13 实测 **~2.41 GB RSS**，完成纯 CPU Profiling | 开启 **Vulkan GPU（Adreno 740）** + `llama-server` 常驻提速 |
| **5. 多步 Agent 构建** | ✅ 原型完成 | 多步 Agent Loop + **Hybrid 中心吸附** + 高危拦截；零样本点开**抖音 / 小红书** | 接入 ADBKeyBoard 全自动中文输入，封装原生 Android App |

## 二、数据工程与云端资产清单

* **数据源**：`OS-Copilot/OS-Atlas-data` 的 `mobile_domain` 子集（`widget_captioning` + `ricosca`），通过 `data_pipeline/convert_os_atlas.py` 自动拉取、过滤极小噪点框与整屏无效框，统一转换为 `[0, 1000]` 整型归一化坐标。
* **防泄漏切分策略**：严格按**截图文件级别（Image-level Group Split）**隔离训练集与评测集，确保测试集 400 条样本均为模型从未见过的手机界面。
* **Google Drive 核心资产**：
  * `data/images.tar.gz`：归一化并去重的打包截图库（Colab 重连后 10 秒解压至本地 SSD 复用）。
  * `data/train_gui_sft.jsonl`：4,000 条带 `<think>...</think><answer>{...}</answer>` 思维链的 SFT 冷启动样本。
  * `data/train_gui_grpo.jsonl`：1,500 条不含 Assistant 答案的 GRPO 样本（透传 `solution` BBox）。
  * `data/eval_gui.jsonl`：400 条黄金隔离测试集。
  * `plugins/grpo_rewards.py`：自定义 `ms-swift` `ORM` 插件（`GUIGroundingORM`，结合格式合规检测、`Point-in-BBox` 硬命中奖励 `0.8`、中心距离平滑奖励 `0.2` 及未命中指数距离引导）。

## 三、VLM 两阶段后训练与消融实验结果

### 1. 训练配置（Colab Pro · NVIDIA L4 24 GB）

* **基座模型**：`Qwen/Qwen2.5-VL-3B-Instruct`（总参数 3.78B）
* **参数高效微调**：QLoRA 4-bit（`bfloat16`，`lora_rank=16`，`lora_alpha=32`），冻结视觉编码器（`--freeze_vit true`），仅训练 **29.93M（0.79%）** 语言主干参数。
* **视觉 Token 预算**：统一设置 `MAX_PIXELS = 301056`（约 384 Visual Tokens/帧）。
* **收敛情况**：
  * **阶段 1（QLoRA SFT）**：2 Epochs，训练 Loss 从 `2.716` 平滑收敛至 **`0.1389`**，Token 准确率升至 `92%+`。
  * **阶段 2（GRPO 对齐）**：基于合并后的 SFT 权重，以 `format`（权重 0.3）+ `gui_grounding`（权重 0.7）完成 **750 Steps** 策略迭代。

### 2. 消融实验数据（400 条防泄漏测试集 · `eval/ablation_report_os_atlas.md`）

| 阶段 | JSON 格式合规率 (%) | 动作意图准确率 (%) | Point-in-BBox 命中率 (%) | 命中条数 (/400) | 平均耗时 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Base（零样本）** | 0.0 | 0.0 | 0.0 | 0 | 1313.3 |
| **+ QLoRA SFT** | 100.0 | 100.0 | **71.50** | 286 | 2193.9 |
| **+ GRPO (750 Steps)** | 100.0 | 100.0 | 71.25 | 285 | 2211.0 |

### 3. 核心实验分析与归因

1. **SFT 实现从 0 到可用**：仅微调 0.79% 语言侧参数即把严格 JSON 输出率与动作意图准确率拉至 `100.0%`，证明冻结 ViT 条件下原生视觉表征已能支撑移动端定位。
2. **GRPO（71.25%）与 SFT（71.50%）持平（仅差 1 条样本）的根因**：
   * 未做 **Hard Mining**：SFT 已在 71.5% 样本上全对，导致 GRPO 组内大量采样全拿满分、Advantage 为 0（无效梯度步）。
   * SFT 收敛较深（Loss `0.1389`）叠加 `beta=0.01`、`num_generations=4`，探索熵不足；且冻结 ViT 形成小图标定位上限。
3. **耗时增加（`1313.3 ms -> ~2200 ms`）的归因**：`<think>` 思维链增加了约 880 ms 的 Decode 耗时，后续可通过 **No-Think / Short-Think 消融** 直接压缩端侧延迟。

## 四、模型压缩与混合精度量化进度

为兼顾手机内存红线与 GUI 坐标回归精度（防止视觉特征量化导致坐标漂移），采用**视觉高保真 + 语言 4-bit 混合精度方案**，通过 `llama.cpp` 导出至 `release/`：

| 产物文件 | 精度格式 | 实际文件大小 | 作用说明 |
| :--- | :---: | :---: | :--- |
| `release/pocketgui-3b-q4_k_m.gguf` | `Q4_K_M`（4-bit 混合量化） | **1.80 GB**（1,929,901,152 B） | 3B 语言主干，负责指令理解与坐标生成 |
| `release/mmproj-f16.gguf` | `FP16`（半精度保真） | **1.25 GB**（1,338,428,096 B） | Qwen2.5-VL 视觉编码器与多模态投影层 |
| `release/android_arm64_bin.tar.gz` | `arm64-v8a` 原生编译 | **190.8 MB**（7 个文件） | `llama-mtmd-cli` 及 `.so` 动态库 |

## 五、Android 真机部署与性能 Profiling 进度

* **交叉编译环境**：Android NDK r27c（`ANDROID_ABI=arm64-v8a`，`ANDROID_PLATFORM=android-28`，开启 `-march=armv8.2-a+dotprod` CPU 指令集优化）。
* **部署与权限**：模型与二进制推送至小米 13 `/data/local/tmp/pocketgui/`（免 Root）；验证 `persist.security.adbinput = 1`，打通 ADB 截屏、`uiautomator` 控件树读取与 `input tap / swipe / keyevent` 真机操控闭环。
* **小米 13（骁龙 8 Gen 2）纯 CPU 实测 Profiling**：

| 测试条件（纯 CPU · `--no-mmproj-offload`） | 冷启动加载 | 视觉编码（`mtmd batch`） | 端到端总耗时 | 有效并行核数 | 内存占用（RSS） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`-t 4` / `max-tokens 384`（冷机）** | ~9.8–12.2 s | **26.35 – 30.46 s** | — | — | **~2.41 GB** |
| **`-t 5` / `max-tokens 256`（连续第 2 次）** | ~9.9 s | **38.31 s** | **87.24 s** | **3.57 / 5 核** | **~2.41 GB** |
| **连续 3 次满载温控曲线（`-t 4`）** | ~9.8–11.1 s | **`26.35 s -> 36.82 s -> 66.65 s`** | — | — | **~2.41 GB** |

* **定量定位出的 3 大端侧性能瓶颈**：
  1. **每次调用重复冷启动**：CLI 模式每步重加载 3.05 GB 权重浪费 ~10 s -> 需改用 **`llama-server` / JNI 常驻内存**。
  2. **纯 CPU ViT 算力墙与温控降频**：CPU 硬算 FP16 ViT 触发连续降频（26.3 s -> 66.6 s）-> 需开启 **Vulkan GPU（Adreno 740）卸载** 并测试 **`mmproj-q8_0`**。
  3. **异构大小核 Straggler 效应**：`-t 5` 实际并行度仅 3.57 核，反而不如 `-t 4` 稳定。

## 六、端侧 Agent 构建与真机实测案例

已完成零外部依赖的多步自主手机操作原型 **`demo_auto_tap.py`**：

* **多步 Agent Loop**：支持 `click`、`type`、`scroll`、`back`、`done` 五类动作，具备最近 5 步历史记忆与重复动作防卡死检测。
* **Hybrid 无障碍树中心吸附（BBox Center Snapping）**：
  * **痛点发现**：零样本测试中文桌面图标时，模型凭强 OCR 能力精准定位到了图标下方的文字标签底边，略偏离桌面图标点击热区。
  * **工程解法**：同步解析 `uiautomator` 控件树，将视觉模型落入控件框内的边缘点自动吸附至最小可点击父容器的几何中心。
  * **小米 13 真机零样本盲测记录（100% 命中并成功拉起 App）**：
    * **指令「抖音」**：视觉原始预测 `[103, 659]` -> 像素 `(111, 1582)` -> 中心吸附命中 `抖音 [32,1313][286,1588]` -> 修正点击 **`(159, 1450)`** ✅
    * **指令「小红书」**：视觉原始预测 `[825, 394]` -> 像素 `(891, 946)` -> 中心吸附命中 `小红书 [794,763][1048,1038]` -> 修正点击 **`(921, 900)`** ✅
* **SafetyGuard 高危操作拦截**：执行前校验目标控件文本与输入内容，命中支付、转账、删除、卸载、发送等关键词时强制中断全自动模式并要求人工二次确认。

## 七、下阶段目标进程规划（Roadmap）

### Phase 1：端侧推理极致提速与内存压降（优先级：P0 · 预计 3–4 天）
* **目标**：解决当前纯 CPU 耗时 30–66 s、每次重加载 10 s 和 2.41 GB 内存偏高三大痛点，产出具有压倒性加速比的真机 Profiling 对比表。
* **任务清单**：
  * [ ] 在 Colab 使用 Android NDK + Vulkan SDK 交叉编译支持 **Adreno 740 GPU（`-DGGML_VULKAN=ON`）** 的 `llama-server` 与 `llama-mtmd-cli`。
  * [ ] 导出 **`mmproj-q8_0.gguf`**（视觉投影体积从 1.25 GB 压至 ~650 MB），在 400 条评测集上完成 `FP16 vs Q8_0` 精度掉点对比。
  * [ ] 将 `demo_auto_tap.py` 改为通过 HTTP 调用手机本地常驻的 **`llama-server`**（开启 System Prompt Prefix KV Caching），消除每步 ~10 s 冷启动。
* **定量验收指标**：
  * 模型冷启动开销：每步 **0 s**（常驻内存，仅启动加载一次）。
  * 单帧视觉编码 + Prefill（TTFT）：从 `26.35–66.65 s` 压降至 **< 5 s**。
  * 峰值内存（RSS）：从 `~2.41 GB` 压降至 **< 2.0 GB**，连续 10 步无明显温控降频。

### Phase 2：算法涨点与中文 App 生态泛化（优先级：P1 · 预计 3–5 天）
* **目标**：让 GRPO 相比 SFT 取得显著正增益，并根治中文桌面/常用 App 图标偏移问题。
* **任务清单**：
  * [ ] 编写 `data_pipeline/adb_crawler.py`，在小米 13 自动采集 **200–300 张常见中文 App 截屏与 `uiautomator` 控件树**，统一按 `clickable="true"` 父容器中心生成真值标签（从数据层根治 OCR 点文字底边问题）。
  * [ ] 用现有 SFT 模型对训练集做 **Hard Mining（难例挖掘）**，剔除已 100% 命中的简单样本，仅保留未命中/擦边难例作为 GRPO 训练集。
  * [ ] 解冻视觉投影层（Projector/Merger），调整 `beta=0.001`、`num_generations=6` 重跑 GRPO。
  * [ ] 补做 **No-Think（直出 JSON） vs Short-Think** 延迟与命中率消融实验。
* **定量验收指标**：
  * OS-Atlas 400 条隔离测试集 Point-in-BBox 命中率从 `71.50%` 提升至 **`75%+`**（GRPO 相比 SFT 净涨 `+3% ~ +6%`）。
  * 自建中文 App 评测集命中率达到 **`80%+`**，且 No-Think 模式端侧 Decode 延迟下降 **35%+**。

### Phase 3：多步 Agent 能力闭环与原生 Android App 封装（优先级：P1 · 预计 5–7 天）
* **目标**：摆脱电脑 ADB 依赖，实现手机端独立运行的完整产品级 Demo。
* **任务清单**：
  * [ ] 阶段 3A（快速验证）：在小米 13 集成 **ADBKeyBoard**，更新 `demo_auto_tap.py` 支持全自动中文搜索输入，构建 10 个跨 App 多步任务（如“打开小红书搜索并收藏第一篇”“打开设置关闭指定权限”）统计端到端任务完成率（Task Success Rate）。
  * [ ] 阶段 3B（原生工程化）：搭建独立 Android Studio 工程，通过 **C++17 + JNI** 封装常驻推理引擎，对接 `MediaProjection`（截屏）+ `AccessibilityService`（点击/输入/滑动）+ `SafetyGuard` 悬浮窗高危确认。
  * [ ] 录制 **60 秒无剪辑小米 13 真机连续操作演示视频**（用于 GitHub README 与面试现场展示）。

### Phase 4：开源交付与求职包装（优先级：P2 · 预计 2 天）
* **目标**：将全链路实验数据与工程代码转化为可直接投递的高分简历与开源代表作。
* **任务清单**：
  * [ ] 整理并开源 GitHub 仓库（含清晰架构图、全套复现脚本、云端消融表、小米 13 真机 CPU vs Vulkan GPU Profiling 对比表及真机演示 GIF）。
  * [ ] 提炼两版针对性简历项目经历（**端侧推理优化岗版** & **多模态算法岗版**）及高频面试深挖问题库（QLoRA 冻结策略、GRPO 难例挖掘、混合精度量化、异构核调度与 Hybrid 中心吸附）。