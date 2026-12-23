# 无障碍桥原生动作接口

桥接协议仍是一行命令、一行 JSON 头，外加可选正文。默认 UI 后端不变。本接口只通过已授权的 USB 调试套接字执行，不回退到 `adb shell input tap/swipe/keyevent`。

对齐 Hybrid 约定：执行前在**活动窗口**重核包名、标签和边界；只有唯一定位的节点能动作；混合窗口、重复控件、过期边界一律拒绝；回执超时只允许用新观测判定，禁止对同一动作再点一次。

## 权限

- 套接字对端仍只接受 shell / root UID。
- 服务不声明 `canPerformGestures`，不接受裸坐标。
- 点击走节点 `ACTION_CLICK`，滚动走 `ACTION_SCROLL_FORWARD/BACKWARD`，返回走 `GLOBAL_ACTION_BACK`。
- 密码框拒绝点击。
- 控件必须 `enabled`；点击还要求 `clickable`。

## 命令

值一律 UTF-8 URL 编码。`action_id` 为 8–64 位 `[A-Za-z0-9._-]`，同一 id 在服务端只执行一次。

```
click pkg=<package> label=<text-or-desc> bounds=[l,t][r,b] action_id=<id> timeout_ms=2000 readback=1
scroll pkg=<package> dir=forward|backward action_id=<id> [label=...] [bounds=...] timeout_ms=2000 readback=1
back action_id=<id> [pkg=<package>] timeout_ms=2000 readback=1
```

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

## 离线验证

```powershell
python -X utf8 -m unittest discover -s tests -p test_a11y_actions.py
python -X utf8 -m unittest discover -s tests
python android/a11y_bridge/build_apk.py
```

本轮不连接真机。真机点击需另行授权，并在活动窗口复核包名与控件身份。
