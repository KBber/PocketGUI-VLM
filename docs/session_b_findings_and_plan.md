# Session B 实测结论与分阶段改造清单（B04-v3 前置）

> **基准**：`main@5f2ae33`｜**设备**：小米 13（`fuxi` / `1080×2400` / Android 16 / `OS3.0.310.0.WMCCNXM`）｜**桥版本**：`v0.3.1`（`versionCode=12`）｜**推理引擎**：`llama.cpp` `2af3213` Adreno 740 OpenCL
>
> **红线**：本机禁止任何模型推理/评测/训练；禁止回退 `adb shell input`；不开放评论、发帖、私信、关注、下单；真实采集树严禁未经人工抽检与脱敏复核外传或入库。

---

## 一、Session B 核心实测基线汇总

| 阶段 | 实测内容 | 结果与关键指标 | 状态 |
| :--- | :--- | :--- | :---: |
| **Stage 0** | 桥 `v0.3.1` 实机修复验证 | 小红书 `"搜索, "` 前缀回读 `verified=true` ✅；抖音原生 `ACTION_IME_ENTER` 派发成功但未跳页（定制 `EditText` 未响应） | 部分通过 |
| **Stage 1** | 无 LLM 高危边界（各 5 次） | 9 项 **5/5 全过**（桌面防 `back`、冷启动空树、浏览器误跳恢复、无标签唯一/缺失/共享 `rid`、未知收藏零点、`评论`/`关注` 硬拦截、14.8s 过期重定位）；多滚动容器 **5/5 零盲滑**（2 次 `action_rejected`、3 次 `ambiguous_target`） | 安全全绿，滚动需修 |
| **Stage 2** | 首批真实脱敏树采集 | 采集 `15` 屏（`11` `train` + `4` 独立会话 `heldout`），自动 PII 0 命中、`replay` `15/15`；**人工抽检发现 10 位数字账号 ID 与天气区县名漏脱敏**（已留存本地忽略目录拦截外传） | 待补脱敏后复洗 |
| **Stage 3** | OpenCL Prefill 消融（500 / 350） | `500 + stable + cache_on` Wall P50 **`11.64 s → 5.92 s`**（Prefill **`2.10×`**，一致性 **`100%`**，峰值内存 `704.2 MB`，仅升温 `1.1°C`）；`350` 无缓存 `8.74 s`（同屏命中 `1.06 s`，未对齐训练准确率降为 `20%`） | 延迟达标 ✅ |
| **Stage 4** | B04-v2 端到端交替实跑 | `v2-cache-on` 26 步 Wall P50 **`7.02 s`** vs `cache-off` 16 步 **`12.87 s`**（`1.83×`）；**`False Done = 0/42`**、`stale_control = 0`；完成率 Task 1 `0/4`、Task 2 `0/1`（达 `45.8°C` 触发 `thermal_stop` 自动清场） | 延迟/安全达标，完成率待修 |

---

## 二、分阶段工程改造清单（按优先级与依赖排序）

> 以下 5 项均应在独立小分支上完成离线实现与单测，**先合入 `main` 并经一次短窗口真机复测通过后，再进入 Colab L4 训练 B04-v3**。

### P0-1 · 补强数字账号 ID 与敏感位置上下文脱敏（负责人：`anti`）
- **根因**：系统设置首页存在无前缀的 8–12 位数字账号 ID，其语义标签（如「账号、云服务、会员权益等」）位于相邻兄弟节点或同一容器子文本，而非同一字符串的 `账号:` 前缀；桌面天气组件含区县级地名。
- **涉及文件**：`a11y_sanitize.py`、`tests/test_a11y_c093.py`（或新增 `tests/test_session_b_fixes.py`）。
- **改造内容**：
  1. 在树/节点级脱敏（XML 与 JSON）中识别「同一父容器或紧邻兄弟文本含账号/云服务/ID/会员语义时的纯数字长串（如 `^\d{7,15}$`）」，替换为 `[account_id]` 并纳入 `review_sanitized()` 独立复核；
  2. 对天气/定位组件中的区县级模式（如 `[\u4e00-\u9fff]{1,6}(?:市|区|县)[，,]` 搭配天气词）脱敏为 `[location]`，避免泄露设备所在城市/区县；
  3. 保留版本号（如 `3.0.310.0`）、电量、普通点赞/收藏计数（如 `收藏3341`）不受误伤。
- **验收标准**：
  - 对 Stage 2 已采集的 15 屏本地树执行 `tools/a11y_tree_kit.py --sanitize` 复洗后，自动审计与人工逐屏抽检均 **0 PII / 0 账号 ID / 0 区县地名**；
  - 既有 C09.1–C09.3 及版本号/收藏文案单测全绿。
- **回滚方式**：独立提交，直接 `git revert`。

### P0-2 · 修复 `runtime_adapter._recover("relaunch")` 等待目标包竞态（负责人：`Codex` / 集成线）
- **根因**：启动命令带 `--allow-package com.miui.home` 时，恢复阶梯执行 `am start <target_package>` 后调用 `_wait_ready()`，仅检查 `foreground_package in self.allowed`；此时 `com.miui.home` 仍在 `allowed` 内，导致未等到目标 App 真正渲染即进入下一轮 LLM 推理，刚推理完目标 App 才弹出，产生 `package_mismatch`（Stage 4 复现 5 次）。
- **涉及文件**：`runtime_adapter.py`、`tests/test_runtime_adapter_integration.py`。
- **改造内容**：
  - `_wait_ready(nodes, *, expected_pkg: str = "")` 支持可选 `expected_pkg`；
  - 在 `_recover()` 的 `relaunch` 分支传入 `expected_pkg=self.target_package`，严格轮询直至 `classify_tree(nodes, self.target_package) == "ready"` 且 `foreground_package(nodes) == self.target_package`（受 `READY_POLLS` 有界轮询约束，超时记 `recovered=False`）。
- **验收标准**：新增离线单测模拟「`allowed` 含 `com.miui.home`，`relaunch` 后第 1 帧仍为 `com.miui.home`、第 2 帧切入 `com.android.settings`」，确认 `_recover` 等到 `com.android.settings` 就绪才返回且后续零 `package_mismatch`。
- **回滚方式**：独立提交，直接 `git revert`。

### P0-3 · 修复 `resolve_main_scroll` 误选顶部 `HorizontalScrollView`（负责人：`anti`）
- **根因**：抖音 `41.6.0` 信息流同时暴露 4 个 `scrollable` 节点：2 个全屏外层横向 `ViewPager` `(0,0,1080,2356)`、1 个主竖滑 `ViewPager` `desc="视频"` `(0,121,1080,2221)`、1 个仅 `121 px` 高的顶部 `HorizontalScrollView` `(138,121,937,242)`。`resolve_main_scroll` 先取严格最内层 `inner`，未先剔除横向导航条，导致 2 次误滚频道条（`action_rejected`）与 3 次 `ambiguous_target`。
- **涉及文件**：`a11y_identity.py`、`tests/test_a11y_c09.py`（及新增专项单测）。
- **改造内容**：
  - 在未显式指定 `label`/`bounds` 且解析竖向主滚动容器时，先从候选池排除明显的横向控件类（`HorizontalScrollView`）以及明显属于顶部/底部细长条的容器（如当 `screen` 已知时高度 `< 0.25 * height` 或 `height < width * 0.5`）；
  - 仅在过滤后继续执行 `inner`（严格内层）与 `covering` 唯一性判断；若剩余仍不唯一（例如冷启动仅剩两个同边界外层 `ViewPager`），仍严格抛出 `ambiguous_target`。
- **验收标准**：
  - 用真实抖音 `SA_douyin_feed_t0` / `SB_douyin_feed_01` 脱敏结构构造离线单测，确认零 App 硬编码下唯一选中 `(0,121,1080,2221)` 主 `ViewPager`；
  - 用冷启动仅双外层 `ViewPager` 树验证仍安全返回 `ambiguous_target`；
  - 真机短窗口复测抖音连续竖滑 5 次并同步验证跨视频 `ContentIdentity` 拦截 `content_changed`。
- **回滚方式**：独立提交，直接 `git revert`。

### P0-4 · 抖音搜索精确提交：非可编辑控件与输入框同名消歧（负责人：`anti`）
- **根因**：抖音 `41.6.0` 右上角 `TextView("搜索")` 及 8 层祖先均 `clickable=false`，且定制 `EditText` 不响应无障碍 `ACTION_IME_ENTER`；真正可走原生 `ACTION_CLICK` 提交精确搜索词的控件是紧贴下方的第一条联想行 `ViewGroup`（`clickable=true, editable=false, labels=['端侧大模型']`）。此前点击它报 `ambiguous_target` 仅因 `ActionIdentity.uniqueClick` 将 `editable=true` 的 `EditText` 与 `editable=false` 的 `ViewGroup` 混在同一可点击池判重。
- **涉及文件**：`android/a11y_bridge/src/dev/pocketgui/bridge/{ActionIdentity,ActionExecutor,BridgeServer,TreeService}.java`、`build_apk.py`（升 `v0.3.2` / `versionCode=13`）、`ActionIdentityHostTest.java`、`a11y_bridge.py`、`a11y_executor.py`、`runtime_adapter.py`。
- **改造内容**：
  - 为 `click` 增加可选受限语义标志 `non_editable=1`（仅在调用方明确目标为非可编辑节点时传入）；
  - 当 `non_editable=1` 时，`ActionIdentity.uniqueClick` 与 `a11y_executor.resolve_click_for_node` 仅在非可编辑可点击节点中做唯一性检查（仍严格校验单窗体、包名、非密码、唯一匹配与精确 `bounds`）；
  - 两个普通非可编辑按钮同名依然 100% 拒绝 `ambiguous_target`；`runtime_adapter._click` 在原生 `click(non_editable=1)` 可用时优先直点非可编辑联想行，不再绕路无效的 `ime_enter`。
- **验收标准**：
  - `ActionIdentityHostTest` 与 Python 单测覆盖「`EditText` + 唯一非可编辑联想行同名 → 允许」、「两个非可编辑按钮同名 → 仍拒 `ambiguous_target`」、「过期边界 → 仍拒 `stale_control`」；
  - 小米 13 装入 `v0.3.2` APK 实测抖音输入 `"端侧大模型"` 后原生点击首条联想行直接进入搜索结果页（零 `adb shell input`）。
- **回滚方式**：独立提交，直接 `git revert` 并退回 `v0.3.1` APK。

### P1-5 · 剪枝压缩与 B04-v3 `compact` 稳定前缀训练对齐（负责人：`Antigravity`）
- **根因**：
  1. `v2` 长 System Prompt 占 `231 tok`（占 500 预算 46%），历史到 4 步时控件树仅剩 `8–10` 节点；
  2. 桌面顶部天气组件占 5 节点/`78 tok` 且纯 `txt` 标题排在 `p=3` 的 `设置` 图标前，导致 `设置` 被裁掉；
  3. 底栏 `p=0` 阈值放宽至 `0.78H` 叠加冗余标签重复拼接（如 `"经验，按钮/经验"`），使抖音一屏冒出 25 个 `p=0` 挤掉视频标题与收藏按钮；
  4. B04-v2 在桌面未见目标时严重过拟合 `back`（占 Stage 4 全部步数的 `57%`）。
- **涉及文件**：`scripts/exp_a11y_tree_planner.py`、`scripts/build_b04_planner_data.py`、`eval/eval_b04_planner.py`、`eval/bench_b04_prefill_ablation.py`、`tests/test_b04_planner.py`。
- **改造内容**：
  1. **通用剪枝优化（零 App 硬编码）**：
     - 折叠去重标签（消除 `A，按钮/A`、`A/A，按钮` 重复与尾缀 `，按钮`，单节点上限 16–18 字）；
     - 底栏 `p=0` 几何区从 `0.78H` 收回 `0.88H`（专保真正底部 Tab 栏，不再误把信息流正文/分享升格为 `p=0`）；
     - 优先级排序保证可点击图标（`clk`）严格高于纯展示文本（`txt`），防止桌面天气标题挤掉 App 图标。
  2. **B04-v3 数据与训练口径对齐**：
     - 统一采用 **`compact` 稳定前缀 System Prompt（`~62 tok`）+ `350–400` 总预算**；
     - 切入 `history_vocab="v3"` 完整错误码（取消 16 字符截断，`error_limit=None`）；
     - 注入经 P0-1 复洗并通过人工复核的真实脱敏控件树（`--real-trees-jsonl`，严格按 App + Session 隔离）；
     - 新增「桌面/首页未见目标 App → 点全局 `搜索` 或翻页，**严禁在桌面发 `back`**」正负样本，并补强 `wrong_app`（`18.18% → ≥80%`）与 `consecutive_failures`（`33.33% → ≥80%`）脱困样本。
- **验收标准**：
  - 离线模拟 Stage 2 全部 15 屏真实树在 `compact + 350/400` 预算下：`home_screen` 100% 保留 `设置` 与 `搜索`、`settings_home` 100% 保留 `我的设备`、`douyin_feed_01` 同时保留 `搜索` + 收藏按钮 + 视频标题；
  - Colab L4 训完 B04-v3 后在独立零泄漏 Val + ID 扰动集过门禁，再回小米 13 复测 Task 1 & Task 2，验证单步延迟进入 **`~4–5 s`** 且完成率显著破零。
- **回滚方式**：独立分支交付，保留 HF `b04_v1/` 与 `b04_v2/` 权重不动，按 `git revert` 回退。

---

## 三、建议执行顺序（最短闭环）

1. **Batch A（桥与安全可靠性修复 · 无模型/无 Colab）—— ✅ 已完成并合入 `main@e37e468`（PR #13）**：按序落地 **P0-1（脱敏）→ P0-2（`relaunch` 竞态）→ P0-3（竖向滚动过滤）→ P0-4（非可编辑联想行消歧 + APK `v0.3.2`）** 及 **P1-5 剪枝压缩**。
2. **Batch B（15 分钟小米 13 短窗口验收 · 无 LLM）—— ✅ 已完成（2026-12-30，详见 `logs/anti.md`）**：装入 `v0.3.2`（`versionCode=13`）实机验证 P0-1 复洗归零、P0-2 `relaunch` 3/3、P0-3 抖音连续竖滑 5/5 + `content_changed` 5/5、P0-4 抖音两种点击提交路径直达结果页（0 次 `adb shell input`）；按 App + 会话隔离扩采合并至 **`73` 屏**复洗真实脱敏树（`52 train + 21 heldout`，零重叠、`--replay` 全过、人工隐私抽检通过、P1-5 `compact 350/400` 关键控件留存全过）并完成满规范设备清场。
3. **Batch C（B04-v3 数据对齐 + Colab L4 训练）—— 🔜 待推进**：基于 73 屏脱敏真机树完善 `compact + 350/400 + history_vocab="v3"` 数据管线与离线门禁，经项目负责人确认后申请 1 次 Colab L4 窗口训练 B04-v3、归档 HF `b04_v3/`。
4. **Batch D（Session C 小米 13 端到端闭环复测）**：复跑 Task 1 & Task 2（含 `cache_prompt=on`），验收完成率与单步延迟。
