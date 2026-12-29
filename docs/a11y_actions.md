# 无障碍桥原生动作接口

桥接协议仍是一行命令、一行 JSON 头，外加可选正文。默认 UI 后端不变。本接口只通过已授权的 USB 调试套接字执行，不回退到 `adb shell input tap/swipe/keyevent`。

对齐 Hybrid 约定：执行前在**活动窗口**重核包名、标签和边界；只有唯一定位的节点能动作；混合窗口、重复控件、过期边界一律拒绝；回执超时只允许用新观测判定，禁止对同一动作再点一次。

## 权限

- 套接字对端仍只接受 shell / root UID。
- 服务不声明 `canPerformGestures`，不接受裸坐标。
- 点击走节点 `ACTION_CLICK`，滚动走 `ACTION_SCROLL_FORWARD/BACKWARD`，返回走 `GLOBAL_ACTION_BACK`。
- 聚焦走 `ACTION_FOCUS`，仅可编辑输入框在聚焦失败时可补一次 `ACTION_CLICK`。普通按钮不能作为 focus 目标，也不发送回车。
- 写入文本走 `ACTION_SET_TEXT`，不触发 IME Enter，也不自动点击提交按钮。
- 显式提交（v0.3.1+）走原生 `ACTION_IME_ENTER`（`ime_enter` 命令，API 30+），仅允许可编辑、非密码、非评论/私信节点显式触发，绝不由 `set_text` 隐式触发，也不回退 `adb shell input`。
- 密码框拒绝点击。
- 控件必须 `enabled`；点击还要求 `clickable`。

## 命令

值一律 UTF-8 URL 编码。`action_id` 为 8–64 位 `[A-Za-z0-9._-]`，同一 id 在服务端只执行一次。

```
click pkg=<package> label=<text-or-desc> bounds=[l,t][r,b] action_id=<id> timeout_ms=2000 readback=1
scroll pkg=<package> dir=forward|backward action_id=<id> [label=...] [bounds=...] timeout_ms=2000 readback=1
back action_id=<id> [pkg=<package>] timeout_ms=2000 readback=1
focus pkg=<package> label=<text-or-desc> bounds=[l,t][r,b] action_id=<id> timeout_ms=2000 readback=1
set_text pkg=<package> label=<text-or-desc> bounds=[l,t][r,b] text=<utf8> action_id=<id> timeout_ms=2000 readback=1
ime_enter pkg=<package> label=<text-or-desc> bounds=[l,t][r,b] action_id=<id> timeout_ms=2000 readback=1
```

`focus` 与 `set_text` 自桥 v0.3.0 起提供；`ime_enter` 自桥 v0.3.1 起提供（显式提交搜索框，不自动随 `set_text` 触发）。旧服务对未知命令返回 `unknown_command`。C09 重定位、验证与数据工具见 [a11y_c09.md](a11y_c09.md)。

`timeout_ms` 限制在 50–5000。`readback=1` 时，动作后附带活动窗口的新鲜完整树；截断树不作为回读正文。

## 回执

JSON 字段：

| 字段 | 含义 |
| --- | --- |
| `ok` | 动作已发出。`unconfirmed` 时仍为 true，但界面变化未在时限内看到 |
| `performed` | 系统接受了该 action |
| `duplicate` | 这是同一 `action_id` 的重放，没有再次执行 |
| `changed` | 动作后事件序号前进 |
| `status` | 超时未见事件时为 `unconfirmed` |
| `error` | `missing_identity` / `ambiguous_target` / `stale_control` / `mixed_window` / `package_mismatch` / `target_missing` / `not_clickable` / `password_blocked` / `action_rejected` / `bad_action_id` 等 |
| `len` | 回读 XML 字节数 |

Python 客户端：

```python
import a11y_bridge
result = a11y_bridge.click("com.android.deskclock", "秒表", (100, 100, 400, 240))
# 传输重试复用 result["action_id"]。若 ok 但 changed 为假，只 dump 复核，不要再 click。
```

`a11y_bridge.scroll` / `a11y_bridge.back` 使用同一套 `action_id` 与回读约定。

## 回执与已验证状态

桥层必须把三件事分开，不能互相替代：

| 观察 | 含义 | 不能推出 |
| --- | --- | --- |
| `performed` | 系统是否接受了这次 action。传输丢失时未知 | 界面已切换，或收藏已完成 |
| `changed` | 动作后无障碍事件序号是否前进 | 目标控件身份仍在，或收藏已翻转 |
| 已验证状态 | 新树里同一边界控件给出明确语义 | 不能由计数、`checked`、`selected` 或单独的 `changed=true` 代替 |

`a11y_executor.classify_receipt` 只分类回执，`verified` 恒为假。点击仍走原有 `click_node_a11y` / `a11y_bridge.click`，不新增收藏专用点击入口。回执 `unconfirmed` 或丢失后只回读，不再点。同一 `action_id` 的传输重试不算第二次点击。`favorite_state` 只读标签，不点击。

## 离线契约

独立回放见 `tests/test_a11y_contract.py`，覆盖：

- 同名可点控件、空白标签、重复标签：身份不唯一则拒绝。
- 两个相同边界的 ViewPager：标签缺失或标签相同则拒绝；仅当请求标签在该边界上唯一时才绑定。
- 点击后页面变化：旧身份失效，结果保持未验证。
- 回执丢失或 `unconfirmed`：不发第二次点击。
- 小红书式「收藏 + 计数」：即使 `checked`/`selected` 为真或计数增加，也保持 `unknown`，不得当作已收藏。
- 「未选中，关注」「未选中，点赞」、正文里的「未收藏」、单独的「已选中 / 未选中」都不是收藏状态。

收藏状态只接受可点击控件上完整匹配的收藏标签，例如「未收藏」「已收藏」「取消收藏」「未选中，收藏25，按钮」「已选中，收藏26，按钮」。计数只说明热度。纯选中态、`checked` 和 `selected` 都保持未知。

## 兼容性建议（本轮不改 Android 与社媒业务）

- 原生 `ActionIdentity.uniqueClick` 在标签重复时即使边界不同也返回 `ambiguous_target`。Python 执行层保持同样拒绝，调用方不要靠坐标在同名按钮里挑一个。
- 原生 `uniqueScroll` 已能用 `label+bounds` 区分同边界分页。Python `scroll_nodes_a11y` 现同样要求同边界时标签唯一；无标签的最大面积并列也会拒绝，不再静默挑选。
- 主线 `app_adapters.save_state` 仍把 `checked`/`selected` 为真当作已收藏，并把 `checkable` 且未勾选当作未收藏。小红书若 `checked` 不可靠，业务层应改为只接受明确「已收藏 / 未收藏」文案；在改之前，未知状态必须停，禁止用计数差推断。
- 未合并的 Codex 分支曾用星标像素辅助小红书点击前判定。本轮桥契约不采用视觉，也不把该未合并提交合入。点击后仍须树回读到明确已收藏文案。
- 系统 `--use-llm` 保持关闭。桥层不授权评论、发帖、私信、关注或下单。

## 离线验证

```powershell
python -X utf8 -m unittest discover -s tests -p test_a11y_contract.py
python -X utf8 -m unittest discover -s tests -p test_a11y_actions.py
python -X utf8 -m unittest discover -s tests
```

本轮不连接真机。真机点击需另行授权，并在活动窗口复核包名与控件身份。
