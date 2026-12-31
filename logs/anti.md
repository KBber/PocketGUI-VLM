# anti · 无障碍桥工作日志

## 2026-12-30 · Batch B 小米 13 桥 v0.3.2 实机验收与 73 屏脱敏树扩采（无 LLM）

- **基线与清场（`main@e37e468`，含 PR #13 Batch A 修复，获授权执行，全程 0 次模型加载/推理，采集树与报告留本地忽略目录 `eval_logs/batch_b_20261230/`）**：
  - 设备：小米 13（`fuxi` / `1080×2400` / Android 16 SDK 36 / `OS3.0.310.0.WMCCNXM`），抖音 `41.6.0`，小红书 `9.59.3`。
  - 桥 APK `v0.3.2`（`versionCode=13`，`33,235 bytes`，SHA-256 `f11ef8d6989163f93ec408a4ca27de50c39893e16ba45cf04ce54689c6971cd7`），Java 主机测试 `ActionIdentityHostTest` 通过（`ok`）；真机连通 `api=36`，全程无重启（`bridge_pid=17599`）。
  - 强制收尾核对：电量 `97% → 95%`，温度 `38.7°C → 40.4°C`；`accessibility_enabled=0`、`enabled_accessibility_services=null`、`llama-server` PID 为空、`adb forward --list` 为空、默认输入法维持原值，前台已回 `com.miui.home`。
- **Part 1（P0-1 ~ P0-4 实机回归全通过）**：
  - **P0-1 既有 Stage 2 树复洗**：`tools/a11y_tree_kit.py --sanitize` 复洗 Stage 2 既有 `15` 屏（`train=11`：`[account_id]=1`、`[location]=2`；`heldout=4`：`[account_id]=1`、`[location]=0`），原 10 位账号 ID 与天气区名残留均归零，`review_issues=0`，`--replay` `11/11` 与 `4/4` 全过。
  - **P0-2 `relaunch` 等待目标包**：`com.miui.home` 在 `allowed_packages` 时触发 `runtime_adapter._recover("relaunch")`，**3/3** 严格等到 `com.android.settings`（90–95 节点）就绪返回，消除 `package_mismatch`。
  - **P0-3 抖音主视频流翻页 + 同内容校验**：连续竖滑 **5/5** 通过（全部命中主视频 `ViewPager [0,121,1080,2221]`，未误选顶部 `121 px` `HorizontalScrollView`）；跨视频 `require_same_content` 拒绝 `content_changed` **5/5** 通过。
  - **P0-4 抖音点击提交搜索（0 次 `adb shell input` / 0 次 `ime_enter`）**：直接点击非可编辑精确联想行（`端侧大模型`）与点击聚焦输入框经 `_suggestion_row` 路由（`端侧视觉模型`）两条路径均走 `kind="click"` 一次性直达搜索结果页（完整呈现 `综合/视频/用户/图文/直播/商品` 6 个 Tab）。*观察*：点击后 0ms 瞬时回读仍报 `verified=False`（因抖音结果页异步加载需约 0.3–1s，2s 后新树即完整就绪），不影响 `ProgressGuard` 3 连阈值，留待后续需要时微调回读缓冲。
- **Part 2（脱敏真机树扩采、隐私审计与 P1-5 剪枝留存）**：
  - 按 App + 会话隔离新增 `58` 屏（`train=41`, `heldout=17`），合并复洗后的 Stage 2 `15` 屏共 **`73` 屏**（`combined_real_trees_train.jsonl` `52` 屏：抖音 `22` / 小红书 `13` / 设置 `10` / 桌面 `4` / 浏览器 `2` / 全局搜索 `1`；`combined_real_trees_heldout.jsonl` `21` 屏：抖音 `9` / 小红书 `6` / 设置 `2` / 桌面 `2` / 浏览器 `1` / 全局搜索 `1`），`episode_overlap=[]`、`template_family_overlap=[]`，`--replay` `52/52` & `21/21` 全过。
  - 隐私审计与人工抽检：主动避开设置内 WLAN / 蓝牙子页（防 SSID 与配对设备名进入样本）；全量 73 屏 `raw_pii_hits=[]`、`review_issues=[]`、`assert_failures=[]`，额外正则扫描（手机号/邮箱/7–15 位数字）0 命中；人工抽检确认账号 ID、天气区名、浏览器 URL 均已替换（记录 2 条非敏感个性化观察：`我的设备` 中自定义设备名称短字及声音页铃声文件名仅存本地忽略目录，后续可在 `a11y_sanitize.py` 补字段规则；另实测 HyperOS 在设置点击「桌面」会跨包打开 `com.miui.home` 的桌面设置页）。
  - P1-5 剪枝留存抽检（`compact` 350 / 400 token 预算）：`home_p1` 在 350 预算（实际 332 tok）保留 `18/19` 控件（`设置`、`搜索` 均保留），`settings_home` 保留 `13/13`（`设置`、`搜索`、`我的设备` 均保留），`dy_feed_01` 保留 `18/29`（`搜索`、`收藏` 均保留），`xhs_detail` 保留 `9/9`（`收藏` 保留）。
- **下一步**：交由 Antigravity 线推进 **Batch C**（基于 73 屏脱敏真机树与 `compact + 350/400 + history_vocab=v3` 准备 B04-v3 数据与 Colab L4 训练评测方案，待项目负责人确认后上 Colab）。

## 2026-12-29 · Session B 小米 13 桥 v0.3.1 实测、无 LLM 边界压测、首批真实树与根因深挖

- **基线与清场（`main@5f2ae33`，获授权执行，原始/脱敏日志留本地忽略目录 `eval_logs/session_b_20261229/`）**：
  - 设备：小米 13（`fuxi` / `1080×2400` / Android 16 SDK 36 / `OS3.0.310.0.WMCCNXM`），安装桥 APK `v0.3.1`（`versionCode=12`，SHA-256 `4a473736...`，`pid=18932` 全程零重启）；`--enable-llm-execution` 默认关闭拒启通过；`device_telemetry()` 5 项读数全部非空。
  - 清场与安全红线：全程 0 次越权/被禁点击、0 次收藏双击、0 次 `stale_control` 失败；Stage 4 达 `45.8°C` 自动触发 `thermal_stop` 中止并清场（`llama-server` 已停、ADB 转发清空、无障碍关闭 `accessibility_enabled=0`、输入法未变、回桌面 `com.miui.home`，收尾电量 `83%`）。
- **Stage 0（`v0.3.1` 实机修复复测）**：
  - ✅ 小红书搜索框 `"搜索, "` 前缀回读实机通过（`execute_input("端侧大模型")` → `performed=true, verified=true`）。
  - 🔍 抖音 `41.6.0` 原生 `ACTION_IME_ENTER` 派发成功（`dispatched=yes, performed=true`），但抖音定制 `EditText` 未触发搜索跳页（停留原页 `106` 节点）。离线复盘真实树确认：紧贴搜索框下方的首条联想行 `ViewGroup`（`clickable=true, editable=false`）才是抖音唯一原生可点击提交控件，原失败仅因 `ActionIdentity.uniqueClick` 将 `EditText` 与非可编辑控件混在同一可点击池导致 `ambiguous_target`。
- **Stage 1（无 LLM 高危边界 ×5 压测）**：
  - **9 项 5/5 全过**：桌面防 `back`（`back_on_home` 零派发）、冷启动空树有限等待、误跳浏览器 `wrong_app → back → relaunch` 恢复、设置无标签搜索框唯一 `rid="android:id/input"` 写入不提交、缺失 `rid` 拒写、小红书共享混淆 `rid` 拒写、小红书裸收藏 `favorite_unknown` 零点击、抖音实机 `关注`/`评论` `blocked_action` 零点击、注入 `14.76–14.95 s` 延迟后 `stale_control` 唯一重定位。
  - **多滚动容器 5/5 安全零盲滑**（抖音首页 `2` 次 `action_rejected`、`3` 次 `ambiguous_target`）。离线复盘真实树定位根因：`resolve_main_scroll` 先取严格最内层 `inner`，未先排除顶部 `121 px` 高的 `HorizontalScrollView` 频道条，导致频道条落在主 `ViewPager`（`desc="视频"`）内部时被错选触发 `action_rejected`，或露出 3 像素时引发 `ambiguous_target`。
- **Stage 2（首批真实脱敏树采集与人工抽检）**：
  - 经 `tools/a11y_tree_kit.py` 采回 `15` 屏 `b04_real_tree_v1`（`11` `train` + `4` 独立会话 `heldout`，按 App + Session 隔离），自动 PII 审计 `0` 命中、`replay` `15/15` 通过。
  - **人工抽检拦截脱敏缺口**：系统设置首页存在无前缀的 10 位数字账号 ID（账号提示文案位于相邻兄弟节点）以及桌面天气区县名，未被现有正则清除。该批数据严格留存在本地忽略目录禁止外传，须先补强 `a11y_sanitize.py` 再复洗。
- **额外捕获运行时缺陷**：`runtime_adapter._recover("relaunch")` 在传入 `--allow-package com.miui.home` 时，因桌面在 `allowed` 集合内未严格等到 `foreground_package == target_package`，在 Stage 4 引发 `5` 次 `package_mismatch`。完整分阶段改造清单见 [docs/session_b_findings_and_plan.md](../docs/session_b_findings_and_plan.md)。

## 2026-12-29 · Session A 小米 13 桥 v0.3.0 实机冒烟与 Session B 前置修复（桥 v0.3.1）

- **Session A 实机冒烟（无 LLM，获授权执行，`main@4b301c0`）**：
  - **设备与基线**：小米 13（`fuxi` / `1080×2400` / Android 16 SDK 36 / `OS3.0.310.0.WMCCNXM`），桥 APK `v0.3.0`（`versionCode=11`，SHA-256 `7330b765...`），抖音 `41.6.0`，小红书 `9.59.3`。全程零 LLM 加载，结束已强停测试 App 回桌面 `com.miui.home`、关闭无障碍服务（`accessibility_enabled=0`）、清空 ADB 转发、核验输入法未变（电量 `90% → 89%`，温度 `41.3°C → 41.4°C`）。
  - **基础 6 项全过**：① 安装启用连通（`ping 35.7 ms`，桌面 `dump 118.3 ms / 55 节点`）；② 跨桌面→设置→抖音→小红书→抖音切换 `bridge_pid` 稳定无重启；③ 导出树含 `editable="true"`；④ 系统设置无标签搜索框自动命中唯一 `rid="android:id/input"` 完成 `focus` + `set_text("WLAN")`（`performed=true, verified=true`）且不提交，抖音搜索框（唯一 `rid`）`execute_input` 同样 `verified=true` 不提交；⑤ `launch_package` 显式拉起 3 个目标 App 均成功；⑥ 抖音单次可逆收藏实测 `未选中，收藏3341，按钮` → `已选中，收藏3342，按钮`（`performed=true, verified=true`, `favorite_flipped`, `ContentIdentity` 前后一致），二次调用返回 `performed=false, recovery="already_in_state"` 防误取消（按约定交人工取消测试收藏）。
  - **Task 2 五项探针与 3 项实机发现**：
    1. 桌面 `com.miui.home` 识别为 home ✅；抖音与小红书详情 3.5 秒前后 `ContentIdentity.same_as=true` ✅；
    2. **抖音搜索提交硬阻塞**：输入后右上角 `TextView("搜索")` 及 8 层祖先均 `clickable="false"`，而首条可点联想行 `ViewGroup` 与焦点 `EditText` 同名触发 `ambiguous_target`；
    3. **小红书输入框前缀**：搜索 `EditText` 保留 `"搜索, "` 前缀导致写入后变为 `"搜索, 端侧大模型"`，旧严格等值回读误判 `verified=false`（实际写入成功，且 `Button("搜索")` 可点击）；
    4. **小红书收藏文案**：详情页为裸 `"收藏 52"`（`checked=false`），按契约保持 `favorite_state="unknown"` 拒绝收藏，故 Session B Task 2 锁定抖音。
- **Session B 前置修复（分支 `fix/session-b-readiness`）**：
  - **桥升级 `v0.3.1`（`versionCode=12`）**：新增显式原生 `ime_enter` 命令（Android API 30+ `ACTION_IME_ENTER`，复用 `ActionIdentity.uniqueEditable`，永不由 `set_text` 隐式触发，绝不回退 `adb shell input`）；在 `a11y_bridge.py`、`a11y_runtime.py` 与 `runtime_adapter.py` 完成门禁接线（仅当无任何可点击提交按钮且焦点为唯一非阻塞搜索输入框时，将同名联想行 `ambiguous_target` 或已聚焦搜索框点击安全转派原生 `ime_enter`）。
  - **小红书前缀回读兼容**：`a11y_runtime.execute_input` 允许精确匹配 `text` 或短标点字段前缀 `before_text + text`，仍严格拒绝无关后缀与普通旧文本拼接。
  - **受控采集与真机 Prefill 放行**：`tools/a11y_tree_kit.py --live` 在保留 `--operator-ack authorized-session` 与 `--out` 门禁下补通只读采集与落盘前全量 PII 审计；`eval/bench_b04_prefill_ablation.py` 新增 `--adb-forwarded-phone`（强制核验本机无 `llama-server.exe`、存在对应端口 ADB 转发且手机端 `pidof llama-server` 存活后才放行回环 URL）。

## 2026-12-29 · C09 负责人交接

- anti 接替 Cursor，在 `feat/cursor-a11y` 继续维护 Android 无障碍桥、Python 执行器、回读验证和控件树脱敏。此前工作见 [Cursor 历史日志](cursor.md)。
- C09.3 交接提交为 `72a334a9180565701ea86c4a605c39dbc969c972`。下方记录从模型日志迁入，保留原署名和测试口径。后续桥接工作只更新本页。
- [Antigravity](antigravity.md) 维护 B04 模型与推理。[Codex](codex.md) 维护语音及任务控制。接入约定见 [C09 接口](../docs/a11y_c09.md)。已有 `cursor_*` 数据标识用于追溯历史样本，保持不变。
- 下一步由项目负责人复核 C09.3。真机验收待授权，模型实验仅在确认的 Colab 环境运行。

## 2026-12-28 · C09.3 · 离线验收记录（原署名 Antigravity）

- **接手范围与边界**：接手 `feat/cursor-a11y`（基线 `34f1d17`）的 A11y 执行、验证、脱敏与树工具架构（`a11y_identity.py` / `a11y_verify.py` / `a11y_runtime.py` / `a11y_sanitize.py` / `tools/a11y_tree_kit.py` / `android/a11y_bridge/`）。未连接手机、未装 APK、未改动 Hybrid、`social_agent.py`、`log.md` 或 B04 训练脚本，`--use-llm` 保持关闭。
- **缓存清理与实测归档**：将原 `eval_logs/` 中 3 份小米 13 C02 实测基准 JSON（`c02_cursor.json` / `c02_cursor_r3.json` / `c02_cursor_r20.json`）归档至总目录 `eval_logs/c02_cursor/`；清空 Cursor 临时排查脚本（`c02_*.py`、`_b04_d35a1a3/`、`_b04_loader_check.py`、`_c09*_repro.py`）、`__pycache__` 及本地 APK 构建缓存。
- **C09.3 修复清单（4 P0 + 2 P1 + 桥 `editable` 补齐）**：
  - **P0-1 脱敏全量递归审计与 fixture 止漏**：收紧 `_looks_like_node` 排除元数据字典，修复 `walk_node` 跳过非文本键导致的 `evidence`/`candidates`/JSON 节点额外字段漏审；补齐 `label`/`search_text`/`text_before`/`text_after` 脱敏与校验；`tools/a11y_tree_kit.py` 先脱敏 XML 再计算 `evidence`，重生成 `tests/fixtures/c09_mock_trees.jsonl` 消除 `mock_search_fail` 明文残留。
  - **P0-2 可点击父容器子语义保留**：`ControlIdentity` 捕获非可点击子节点标签 `descendant_labels`，`relocate` 对容器有效语义执行同等冲突否决，阻断同 `resource-id` 父行在 `stale_control` 后由「我的设备」误点「关注」，同时保留位移后的正常重定位。
  - **P0-3 `ContentIdentity` 与收藏校验闭环**：`snapshot_content` 跳过滚动容器（`ViewPager`/`RecyclerView`）、泛化容器词（如「视频」）及输入框文本；`ContentIdentity.same_as` 禁止 `container_id` 单独正向证明且拒绝跨字段缺位匹配；`action_verified(..., expect="favorite")` 拒绝 `content_changed`。
  - **P0-4 过期收藏节点防提前放行**：`execute_click` 先执行 `check_single_window` 与 `node_in_tree` 校验再判断 `already_in_state`，防止旧树「已收藏」节点在当前「未收藏」树上误报 `verified=True`。
  - **P1-1 非空输入框覆盖回读**：`execute_input` 以 `replace(identity, text=text)` 定位写入后的目标控件，修复覆盖旧文本时因旧 `text` 冲突恒报 `unverified` 的缺陷。
  - **P1-2 Feed 正常翻页收藏差异解耦**：`state_diff` 仅在同一内容下标记 `favorite_flipped`，修复从「未收藏」视频滑到「已收藏」视频时 `execute_scroll` 误判失败。
  - **桥导出补齐**：`TreeDumper.java` 补充导出 `editable` 属性，适配自定义/Compose/WebView 输入框。
- **验证与同步**：`tools\start.cmd` 通过；新增 [tests/test_a11y_c093.py](../tests/test_a11y_c093.py) 11/11 通过；全量 `python -X utf8 -m unittest discover -s tests` 共 306 项（305 通过，缺本地 `ui.xml` 跳过 1 项）；`tools/a11y_tree_kit.py --replay` 11/11 通过；`git diff --cached --check` 通过。按规范快进推送同名工作分支 `feat/cursor-a11y`，并在总览工作区 本地快进同步 `main`（未直推 `origin/main`）。真机项仍待获授权后实测；回退可在分支 `git revert` 本次提交。
