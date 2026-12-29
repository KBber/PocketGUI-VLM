# ExecutionAdapter ↔ a11y_runtime contract (v1)

> **Status:** implemented in `runtime_adapter.py` and tested offline against a fake bridge; Session A smoke checks passed on Xiaomi 13 (`v0.3.0`). Bridge APK `v0.3.0` adds `focus`/`set_text` (and `rid` fallback); `v0.3.1` adds explicit native `ime_enter` (`ACTION_IME_ENTER`) for search boxes whose submit label is non-clickable (e.g. Douyin).

## Principles

1. **The runtime decides whether an action runs.** The planner only proposes.
2. **Fail closed.** Unknown actions, unclear controls and changed permissions are refused.
3. **Never blindly retry.** After an uncertain dispatch, read the screen; don't tap again.
4. **No `adb shell input`.** The adapter path has no tap, swipe or key-event fallback.

## One step

| # | Where | What happens |
| :--- | :--- | :--- |
| 1 | `prepare_step(nodes)` | Checks the execution gate, records the permission version, waits for a usable tree, runs recovery if needed. May stop the task before any LLM call. |
| 2 | Planner | Builds the prompt, calls the LLM, runs `parse_action`. |
| 3 | `execute_action(...)` | Uses up the proposal, takes a **fresh** tree, checks the package, finds the same control again with `relocate`. |
| 4 | `execute_action(...)` | Classifies the control: `click`, `favorite`, or a hard-blocked kind. |
| 5 | `a11y_runtime.execute_*` | Calls `gate()` immediately before **every** bridge call, dispatches, reads back. |
| 6 | Loop | Stops if `stop` is set. Otherwise writes history and continues. |

**Why the gate is inside `a11y_runtime`:** one action can make two bridge calls (`focus` then `set_text`, or a re-click after `stale_control`). A check in the adapter alone would miss a revocation between them. The new `gate` argument is optional, so existing callers are unaffected.

**One proposal, one dispatch attempt:** each `prepare_step` allows a single `execute_action`; a second returns `duplicate_action`. The planner does not produce action IDs. The bridge's own `action_id` covers transport retries.

## Actions

| Planner action | Runtime call | Notes |
| :--- | :--- | :--- |
| `click` | `execute_click(kind="click")` | Needs one unique match in the fresh tree |
| `click` on a bookmark control | `execute_click(kind="favorite")` | One-way: a saved item is never un-saved |
| `type` | `execute_input` | Never submits. Success needs exact readback (or app's short label prefix + text, e.g. `"搜索, "`). |
| `click` on Douyin-style search submit collision | `execute_ime_enter` | Only when no clickable submit button exists and the unique focused non-blocked search EditText collides with the clicked suggestion or is clicked while a passive submit label is visible (bridge `v0.3.1+`). |
| `swipe_up` | `execute_scroll` | Unclear container → `ambiguous_target`, no swipe |
| `back` | `execute_back` | Not sent on the home screen |
| `done` | `verify_done` | Needs evidence from a fresh tree |

**Fields with no label (`rid`).** `focus` and `set_text` accept a `resource-id`, only when the field has no text, description, hint or child label:
- The ID must be unique among all nodes of the package, including ones that cannot take text. Package, bounds, password and enabled checks still apply.
- The phone checks again that the field is still blank. If a label has appeared, it answers `semantic_conflict`.
- A missing ID gives `missing_identity`; a shared one gives `ambiguous_target`. An APK without `rid` support answers `missing_identity`.
- With no label to screen, the ID's name is checked for comment and message words. An obfuscated ID can get past this, but sending still needs a click on a send control, which is screened separately.
- **`click` never uses `rid`.**

**Recognising controls.** The planner only says `click`, so `classify_click` reads the label:
- Comment, post, message, follow, purchase and order controls are refused. So are comment and message input boxes.
- Short labels containing 收藏, save, bookmark, favorite or star count as bookmarks. If the state is unclear, the runtime returns `favorite_unknown` and does not tap.
- Labels are heuristic. An icon with a misleading label or an unlisted wording can get past them.
- Known over-blocking: a "关注" feed tab looks the same as a follow button, so it is refused.

## Result

`a11y_runtime` returns `performed`, `verified`, `error`, `recovery` and more. The adapter converts that to:

| Field | Values |
| :--- | :--- |
| `ok` | True only when `outcome` is `ok` |
| `outcome` | `ok`, `failed`, `unknown` |
| `dispatched` | `yes`, `no`, `maybe` |
| `verified` | Runtime confirmed the intended effect |
| `error` | Canonical code, or empty |
| `stop` | Ends the task: `permission_revoked`, `execution_disabled`, `unknown_command` (APK too old). A non-bookmark action whose permission version changed is replanned instead if the task is still running. |
| `snapshot_age_ms`, `stage_ms` | Timing; see `docs/device_window.md` |
| `planner_state` | Overrides `changed` / `unchanged` / `error` in history |
| `kind`, `recovery`, `elapsed_ms`, `detail` | For logs. `detail` has no labels or typed text. |

### Receipts, including `performed=None`

| Runtime result | `outcome` | `dispatched` | Next |
| :--- | :--- | :--- | :--- |
| `performed=False` | `failed` | `no` | Replan |
| `performed=False`, `already_in_state` | `ok` | `no` | Continue |
| `performed=True`, ordinary click, scroll or back | `ok` | `yes` | Loop compares screens |
| `performed=True`, bookmark or text not confirmed | `unknown` | `yes` | `verification_failed` |
| `performed=None`, readback confirms | `ok` | `maybe` | Continue |
| `performed=None`, not confirmed | `unknown` | `maybe` | `outcome_unknown` |

After an unconfirmed click, the same control on the same page is not tapped again. After an unconfirmed bookmark, no unsaved bookmark control is tapped for the rest of the task, because the toggle may still be settling. If a later tree shows it saved, that counts as success.

## Errors shown to the planner

`normalize_history_error()` in `scripts/exp_a11y_tree_planner.py` is the only translation point. Logs keep the original code.

| Runtime errors | Planner v2 sees |
| :--- | :--- |
| `stale_control`, `target_missing`, `semantic_conflict`, `package_mismatch`, `mixed_window`, `no_root`, `empty_tree`, `loading`, `wrong_app`, `content_changed`, `outcome_unknown`, `verification_failed`, `not_performed`, `action_rejected`, anything unlisted | `stale_control` (look again) |
| `ambiguous_target`, `missing_identity`, `unbound_target`, `not_clickable`, `not_enabled`, `not_editable`, `not_focusable`, `focus_failed`, `set_text_failed`, `password_blocked`, `favorite_unknown`, `content_unknown`, `blocked_action`, `back_on_home` | `ambiguous_target` (choose another control) |
| Any `done_rejected:*` | `done_rejected:em…` |

`back_on_home` is recorded as `back->unchanged`, so its error string is not shown.

**The 16-character bug.** `format_history_entry()` cut errors to 16 characters, so v2 learned the literal string `done_rejected:em…`. Fixing it outright would show v2 a string it never saw. So:
- `history_vocab="v2"` (default) keeps the trained strings byte for byte.
- `history_vocab="v3"` keeps whole codes, e.g. `missing_identity` or `done_rejected:save_not_verified`.
- **For v3 training data**, `scripts/build_b04_planner_data.py` must call `normalize_history_error(..., "v3")` and pass `error_limit=None`; this still has to be wired before v3 data generation.

Parse failures still use their old format (`parse->error(...)`), which v2 also never saw. The grammar should make them rare.

## Recovery (no LLM call)

Runs in `prepare_step` for a wrong app, a tree that stays empty or loading, or 3 steps in a row without progress.

1. Wait and re-read the screen.
2. `back` once. Skipped on the home screen or with no tree.
3. Relaunch `target_package` once, by explicit component. Skipped if none is set.
4. Stop with the original reason.

Every rung checks permission. A rung becomes available again only after a planner action makes real progress. Relaunching uses `adb shell am start`, which sends no input events.

Set `target_package` for real tasks. Without it, any app is accepted and there is no relaunch.

## Voice control

`VoicePermissionAdapter` (`voice_bridge.py`) gives any `VoiceTaskControl`-compatible object the `PermissionGuard` interface. An error or unexpected value from the controller is a denial.

| Voice event | Effect on the running task |
| :--- | :--- |
| `pause`, `cancel`, `pause_and_revoke_save` | Next bridge call is denied and the task stops. A call already in flight cannot be recalled. |
| `revoke_save` | A bookmark is denied and stops the task. Other actions replan under the new version. |
| Pause and resume within one step | The old proposal is dropped and replanned |
| Resume after the task stopped | The caller must run `run_task_loop` again. Use the same adapter, so its bookmark and retry safeguards carry over. |
| Resume after `pause_and_revoke_save` | Normal actions work; bookmarks stay denied until a new plan allows saving |
| A different plan starts | The old task stops with `plan_changed`. Use a new adapter for the new plan. |

- **Claims:** the controller lets each version be claimed once. If the voice runner claims first, it must pass its ticket: `VoicePermissionAdapter(control, ticket)`.
- **Not enforced here:** the plan's `app`, `limit` and `detail`. The runner must set `target_package` from the app and stop at the limit.

## Completion

`verify_done` needs a fresh tree in an allowed app that supports the claimed result, and:
- **Numbers:** every number of two or more characters in the claim, such as a version, must be on screen.
- **Bookmark goals:** this adapter confirmed the bookmark, a saved control is visible, and `ContentIdentity` still matches.

The second check matters because the shared `_has_verified_saved_state()` accepts any "已选中" text, such as a selected tab.

## Privacy

Step logs, printed output and the final report are sanitized on both execution paths. Each step record must pass `review_sanitized()` or its content is withheld. This removes phone numbers, emails, ID numbers, credentials and labelled account names, not ordinary search text or other names.

**Trace collection status:** `redact_text()` and `review_sanitized()` now redact and detect JSON-quoted secrets such as `"password":"..."` (covered in `tests/test_a11y_c093.py`).

**Prompts are not redacted.** They hold raw screen labels, so llama-server logs must be treated as sensitive.

## Open items

- [ ] **Blank search box:** fixed offline through `rid` (already wired in `TreeService.java` and verified by `ActionIdentityHostTest`). Still to do: rebuild/install the APK on the phone and confirm that the real box has a unique `resource-id`.
- [ ] **Bookmark wording.** `favorite_state()` only understands labels such as 未收藏, 已收藏 or 未选中，收藏. A bare 收藏 and all English labels are refused. Capture the real label before the main window.
- [ ] **Old path is still unsafe.** Without an adapter, `scripts/exp_a11y_tree_planner.py:execute_action` still falls back to `adb` swipe and back, and has no execution gate. It is unchanged so v1 and v2 baselines stay comparable. Retire it once the adapter is proven.
- [ ] **Setting switches** are treated as ordinary clicks. Decide whether to block them for read-only tasks.
- [ ] **Voice runner:** `voice-guard` still has to start the task loop with `VoicePermissionAdapter`. Untested with a live microphone.
- [ ] **Launching** by resolved component is untested on a phone.

## Tests

`python -X utf8 -m unittest discover -s tests -v`

`ContractTests` holds the 15 checks below; `RecoveryAndHistoryTests` covers recovery, history and `rid`. Only `a11y_bridge` is faked, plus scripted LLM replies and app launch where needed. Any `adb` use fails the test.

| # | Fault | Required result |
| :--- | :--- | :--- |
| 1 | Tree changes during inference | Found again or refused |
| 2 | Two controls match | No tap |
| 3 | Parent shares a `resource-id` | Correct child or no tap |
| 4 | Reply lost after dispatch | Read back, no second tap |
| 5 | Bookmark already on | No tap |
| 6 | Content changes before bookmarking | Refused |
| 7 | Permission revoked before dispatch | Nothing sent |
| 8 | Permission revoked mid-action | No later call sent |
| 9 | Unknown or blocked action | Refused |
| 10 | Same proposal run twice | Dispatched once |
| 11 | `type` alone | Text present, not submitted |
| 12 | Typed text the sanitizer would redact | Readback works, logs redacted |
| 13 | `back` on the home screen | Not sent; recovery relaunches |
| 14 | `done` without evidence | Rejected |
| 15 | Execution gate unset | No LLM call |

## Merge sequence

`v1-baseline` tag → `a11y-runtime` (including the `gate` argument) → `planner-eval` with `runtime_adapter.py` → `voice-guard`. After each merge, compare test IDs against both parents.
