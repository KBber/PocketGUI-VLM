# Cursor 历史工作日志

本页归档至 C09.2。自 C09.3 起由 [anti 接手并记录](anti.md)，历史署名不变。

## 2026-12-28 · Cursor · C09.2 内容身份、点击旁路与脱敏复核

- 目录 `feat/cursor-a11y`，基线 `4d7a001`。工作树开工时干净。未改 `main`、`log.md`、Hybrid、`social_agent.py`、`voice_control.py` 与 B04 训练脚本。只读参考 `d35a1a3` 的 `load_real_desensitized_trees`。未连接手机、未装 APK、未跑模型、未启动 Colab。
- P0-1：新增 `ContentIdentity`，绑定包名、标题、作者和稳定正文。`resource-id` 与 `bounds` 不能单独证明内容身份。修复前：笔记甲未收藏→笔记乙已收藏、当前 App 未收藏→其他 App 已收藏均判验证成功；`stale_control` 后内容已切换仍会点击新内容收藏。修复后上述验证均为假；内容切换后第二次点击 0 次，错误 `content_changed`；身份未知拒绝执行。同一笔记未收藏→已收藏仍可验证。
- P0-2：`text` / `content-desc` / `hint` 任一字段冲突即否决。修复前「搜索」变「关注」、`content-desc` 同为「工具栏」仍会再点关注。修复后 `semantic_conflict`，错误目标点击 0 次。同一棵树中不可点击「搜索」与「关注」几何重叠时，修复前会绑到关注；修复后 `not_clickable`。明确父子关系的内层文本仍绑定可点击父行。
- P0-3：XML 与 JSON 按节点上下文统一脱敏。修复前 `nodes=[{"password":true,"text":"SYNTHETIC_PIN"}]` 经 `sanitize_record` 后仍保留原文且 `sanitized=true`；普通 EditText 私人输入也会保留。修复后密码节点和输入框文本为 `[redacted]`，空输入与公开按钮保留。`review_sanitized` 独立复核，负例不能只靠标志位通过。
- P1：页面差分分开控件变化、内容更换、页面导航、滚动变化和噪声。未收藏→已收藏记为 `favorite_flipped` / `control_state_changed`，不再返回 `page_changed`，scroll 验证为假。Feed 内容更换仍可验证 scroll。
- P1：`target_label` / `target_bounds` 只保留在顶层。`target_action` 只含 `action` / `id` / `text`。`d35a1a3` 读取器实测 11/11 导入，训练答案无内嵌 `target_label`。
- `tools\start.cmd` 通过。`test_a11y_c092.py` 15 项、`test_a11y_c091.py` 18 项、`test_a11y_c09.py` 19 项、`test_a11y_b04_contract.py` 1 项通过。全量 295 项，294 通过，缺本地 `ui.xml` 跳过 1 项。等待合并审核。真机项仍未覆盖。未自行合并。

## 2026-12-28 · Cursor · C09.1 审计反例修复

- 目录 `feat/cursor-a11y`，基线 `e0529bf`。工作树开工时干净。未改 `main`、`log.md`、Hybrid、`social_agent.py`、`voice_control.py` 与 B04 训练脚本。只读参考 `d35a1a3` 的 `load_real_desensitized_trees`。未连接手机、未装 APK、未跑模型。
- P0-1：同 `resource-id` 下「未收藏」变「关注」时，修复前会第二次点击「关注」；修复后 `semantic_conflict`，错误目标点击 0 次。旧「搜索」节点传入新树时，修复前按中心点绑到「关注」；修复后 `stale_control`，点击 0 次。
- P0-2：已收藏再点、已收藏→未收藏判成功、无收藏控件后出现已收藏均已拦住。收藏前核验明确状态，已收藏跳过，未知拒绝。成功只认同一目标未收藏→已收藏。丢回执保持 `performed=None`，只回读。
- P0-3：`password="false"` 的 TreeDumper XML 可处理。JSON 密码、`password=true` 节点文本、私信字段会脱敏；仅有 `sanitized=true` 不能通过检查。
- P1-1：`WLAN` 不再匹配 `WLAN123`；错误 App 不验证成功；输入超时 `performed=None` 且保留 receipt；hint-only 输入框可绑定。focus 不再因 clickable 选中普通按钮，也不对普通按钮 `ACTION_CLICK`。
- P1-2：收藏计数 25→26 记为 `noise_only`，不再让 scroll 验证成功。`content_count` 只统计内容项，不含全部可点击控件。
- P1-3：Mock JSONL 补齐顶层 `target_label` / `target_bounds`。用 `d35a1a3` 读取器实测 11/11 导入，click/type 目标正确。未删除失败样例。
- `tools\start.cmd` 通过。本地构建 APK，未安装。`test_a11y_c091.py` 18 项、`test_a11y_c09.py` 19 项、`test_a11y_b04_contract.py` 1 项通过。全量 280 项，279 通过，缺本地 `ui.xml` 跳过 1 项。等待二次审核。真机项仍未覆盖。

## 2026-12-28 · Cursor · C09 执行可靠性、状态验证与脱敏树工具

- 目录 `feat/cursor-a11y`。开工后 `git fetch origin --prune`，工作树在同步前干净。当时 HEAD 已含此前合入记录，`origin/main` 为 `2607659`，`git merge --ff-only origin/main` 快进到 `26076595a62fadcc6952e73841baf04c9e24d0c3`。未 rebase、未强推、未合入其他 Agent 分支。只读 `logs/antigravity.md`，以及 `d35a1a3` 的 `docs/b04_v2_plan.md` 与 `scripts/build_b04_planner_data.py` 中的 `b04_real_tree_v1` 协议。未改 `hybrid_agent.py`、`hybrid_intent.py`、`social_agent.py`、`voice_control.py`、B04 训练/Planner 脚本、`main`、`log.md` 及其他 Agent 日志。未连接手机、未安装 APK、未启动模型。
- P0：新增 `a11y_identity.py` 按包名、resource-id、class、text、content-desc、父节点重定位；失效坐标不能单独授权点击。`stale_control` 后重取树，仅当目标唯一且语义一致才再执行一次。`ambiguous_target` 时由 `resolve_main_scroll` 识别唯一主滚动容器，否则返回结构化错误。收藏等非幂等动作在结果未知时只回读。输入拆成 `focus` / `set_text`，桥 v0.3.0 不发送回车。
- 独立验证：`a11y_verify.py` 提供稳定页面签名、`state_diff` 和 `readback_evidence`。点赞数、播放时间、弹幕等噪声不记为任务完成。空树、加载中、错误 App 的 `verified_success` 恒为假。`a11y_runtime.py` 统一返回 `performed` / `verified` / `target` / `before` / `after` / `state_diff` / `error` / `retryable` / `elapsed_ms` / `evidence`。连续无进展由 `ProgressGuard` 给出 `recovery=no_progress`。
- P1：`a11y_sanitize.py` 与 `tools/a11y_tree_kit.py` 对齐 `b04_real_tree_v1`。不能只信 `sanitized=true`。Mock 样例在 `tests/fixtures/c09_mock_trees.jsonl`，覆盖导航、系统搜索、抖音、小红书、B站、弹窗、直播、搜索失败、空树、错误页和恢复。`--live` 本轮拒绝。接口说明见 `docs/a11y_c09.md`。旧 `click` / `scroll` / `back` 保持 v0.2.1 兼容。
- `tools\start.cmd` 通过。`python android/a11y_bridge/build_apk.py` 产出本地 APK，未 `--install`。`python -X utf8 -m unittest discover -s tests -p test_a11y_c09.py` 19 项通过。全量 `python -X utf8 -m unittest discover -s tests` 共 261 项，260 通过，缺本地 `ui.xml` 跳过 1 项。
- 未覆盖真机：冷启动空树、推理期间 stale 重定位、抖音连续滑动歧义、桌面连续 back、输入不回车、错误 App 回读、真实脱敏采集。清单见交接。回退可 revert 本轮提交。

- 目录 `feat/cursor-a11y`。开工 HEAD `9fd3c0c`，工作树干净，hooks 为 `.githooks`。`git fetch origin --prune` 后 `origin/main` 为 `bcc8586`，`git merge --ff-only origin/main` 快进成功。未合入 `feat/codex-core`；只读 `897d8a1:logs/codex.md` 最近两轮，以及主线 `logs/antigravity.md`。主线已转向自然语音 → Hybrid → 抖音/小红书，未继续时钟设置补丁。
- 范围：Python 桥执行层 `a11y_executor.py`、独立测试 `tests/test_a11y_contract.py`、`docs/a11y_actions.md`。未改 `android/`、Hybrid、`social_agent.py`、模型脚本、`log.md`。未连接手机、麦克风或账户。`--use-llm` 保持关闭。
- 回执分类 `classify_receipt` 分开 `performed`、`changed` 与 `verified`。`verified` 在回执层恒为假。传输丢失时 `performed`/`changed` 为未知，不得当成未点击。`unconfirmed` 或丢回执只允许回读，禁止第二次点击；同一 `action_id` 重试不算新点击。
- 同边界 ViewPager：标签缺失或标签不唯一则 `ambiguous_target`，不派发滚动。仅当请求标签在该边界上唯一才绑定。无标签且最大面积并列时拒绝，不再静默挑选。
- 同名控件、空白标签、重复标签拒绝。页面变化后旧身份失效。
- 收藏证据只接受明确文案「未收藏 / 未选中 / 已收藏 / 已选中 / 取消收藏」。计数、计数增减、`checked`、`selected` 均保持 `unknown`。未知拒绝点击。`toggle_favorite_once` 最多点击一次；回读若只有计数变化，仍未验证。
- 兼容性建议写在 `docs/a11y_actions.md`：主线 `app_adapters.save_state` 仍信任 `checked`/`selected`；小红书 `checked` 不可靠时应由业务层后续改为只认明确文案。本轮不改该业务代码，也不采用未合并 Codex 提交中的星标像素判定。
- `tools\start.cmd` 通过。`python -X utf8 -m unittest discover -s tests -p test_a11y_contract.py` 通过。全量 `python -X utf8 -m unittest discover -s tests` 共 214 项，213 通过，缺本地 `ui.xml` 跳过 1 项。
- 未覆盖：真机树与点击、小红书实况 `checked` 抽样、星标视觉、社媒业务接线、`897d8a1` 合入、真人语音。回退可在本分支 revert 本轮提交。

## 2026-12-26 · Cursor · 复核修复：去掉收藏点击旁路并收紧语义

- 总负责人复核 `471d453`：`favorite_state` 用「未选中」等子串，会把「未选中，关注」「未选中，点赞」和正文中的「未收藏」当成收藏状态；`toggle_favorite_once` 只按同 bounds 和预传入 `observe_nodes` 验证，不能证明同一内容，也没有点击后新读。该点击函数未接入业务，已删除，避免无授权旁路。
- 保留 `classify_receipt`、原有 `click_node_a11y` / `a11y_bridge.click`、同边界翻页消歧。`favorite_state` 改为只读：节点须可点击，且自身或直接非可点子节点的整段标签完整匹配收藏控件语义。计数、纯选中、`checked`/`selected` 为未知。不点击、不根据预置树宣称已验证收藏。
- 负例覆盖关注、点赞、正文「未收藏」、单独选中文案。未改 `android/`、Hybrid、`social_agent.py`、`log.md`。未连接设备。
- `tools\start.cmd` 通过。契约测试 13 项通过。全量 `python -X utf8 -m unittest discover -s tests` 共 211 项，210 通过，缺本地 `ui.xml` 跳过 1 项。回退可 revert 本修复提交，必要时再 revert `471d453`。
