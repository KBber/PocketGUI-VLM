# Hybrid 离线闭环

入口 `hybrid_agent.py` 独立于旧的 `demo_auto_tap.py`。默认只解析，`--replay-clock` 使用合成桌面和时钟页面。两种方式都不访问设备、麦克风、网络或推理服务。页面包名和控件标签是回放假设，真机适配待验证。

## 快速复现

```powershell
python -X utf8 hybrid_agent.py --instruction "帮我把秒表打开"
python -X utf8 hybrid_agent.py --asr-text "嗯，帮我打开时中里的秒标吧" --replay-clock
python -X utf8 hybrid_agent.py --asr-text "打开时钟" --partial --replay-clock
python -X utf8 hybrid_agent.py --instruction "打开时钟然后转账" --replay-clock
python -X utf8 hybrid_agent.py --instruction "打开秒表" --use-llm
python -X utf8 -m unittest discover -s tests -p test_hybrid.py
```

第一条只返回 `ready`。第二条返回 `ok`、`actions=2` 和 `verified=["clock","stopwatch"]`。后三条输入分别返回 `pending`、`reject/unsafe`、`reject/c07_gate_closed`，均为零动作。CLI 仅对 `ready` 和 `ok` 返回 0，其余状态返回 2。

## 输入和路由

1. `run_voice(audio, transcribe, bridge)` 接收注入的语音识别函数，返回值约定为 `(文本, 是否终稿)`。也可直接传入 `Utterance(text, "text")` 或 `Utterance(text, "asr")`。本地 WAV 识别见 [ASR 设计](asr_design.md)。
2. `hybrid_intent.route` 先处理非终稿、否定、风险词和复合命令，再做整句匹配。ASR 纠正限制在已知目标名和重复开头，不猜动词、数字或缺失参数。便签正文单独提取，保留内部空格、大小写及标点，不进入日志或模型。
3. 只有 `ready` 可交给 `task_agent.run_task`。`pending` 等终稿，`clarify` 等用户补充目标，`cancelled` 停止本次输入，`reject` 结束。便签写入及深色模式变更只返回 `confirm`，本版没有确认后执行通道。拒绝结果不能再转入旧解析器。单次输入取消尚不具备中断另一运行中任务的能力。
4. 允许导航至时钟、秒表、计时器，以及复用原有设置、手机信息和版本只读任务。打开计时器只进入页面。开始、重置、设置时长、支付或发送消息都不可执行。合成环境只提供时钟场景。

## 无障碍桥和模型接口

- `AccessibilityBridge` 由调用者提供屏幕尺寸、`dump_xml()` 和 `click(Click)`。读取应使用活动窗口的新鲜完整树。已有 `a11y_bridge.dump_xml` 可提供读取，测试在 `request` 层模拟传输并验证截断拒绝。v0.2.1 已接入原生动作，显式 `--live-a11y` 才启用。执行端须在活动窗口重新校验包名、标签和边界，只有可唯一定位的节点能点击。当前没有 ADB 点击回退。
- 复用已有规划、执行前页面复核及动作预算。点击后必须重新观测，由选中态验证目标页。页面没变化、外部窗口、重复控件或持续失读时转 `need_human`。回执超时只允许以新观测判定结果。
- `TextRouter(query, choices)` 约定使用 C07 的单字段 JSON `{"id": 整数}`。`-1` 拒绝，其余编号从 0 起。当前没有批准的路由器。等 B03 候选权重与配置对应的 C07 报告通过 `overall.c07_gate_pass`，复核模型标识、数据集和整任务回放后再接入。模型只能复核允许的导航，不能覆盖拒绝或生成动作。
- `tests/test_hybrid.py` 对 C07 的意图负例按两种来源回放，衡量规则拒绝边界。两次输入复用同一批样例，不能计成两倍独立负例，也不能据此认定模型通过门禁。
