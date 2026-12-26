# Cursor 工作日志

## 2026-12-26 · Cursor · 离线桥契约：身份、回执与收藏证据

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
