# anti · 无障碍桥工作日志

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
