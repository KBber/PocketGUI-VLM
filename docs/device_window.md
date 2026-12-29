# Device window run sheet (Snapdragon 8 Gen 2 / Adreno 740)

> **Status:** updated after the offline checks and adapter work. The whole sheet has been rehearsed against the fake bridge (`tests/test_device_window_dry_run.py`), not on a phone. Only read-only inspection and reversible bookmarking are allowed. Rerun the rehearsal after any code change; it fails if an edge case below has no test.

## Session A: APK smoke test (no LLM)

Run as soon as `a11y-runtime` merges, so APK bugs don't use up the main window.

- [ ] The APK is rebuilt with `rid` support, `ActionIdentityHostTest` passes, and the build has its own version number
- [ ] It installs, and the accessibility service starts and survives an app switch
- [ ] Snapshot returns a non-empty tree with `editable` flags
- [ ] `focus` and `set_text` work, and typing does not submit
- [ ] A bookmark can be set and read back. Remove it by hand: the adapter never un-saves.
- [ ] Relaunching works: `launch_package()` opens the target app

**Task 2 blockers.** Save the real tree for each of these screens and settle them before Session B:

- [ ] **Search box:** has a text, description, `hint`, or a **unique** `resource-id`. Check the saved tree: the exploratory run hit a box with no label. If the ID is missing or shared, typing is refused.
- [ ] **Search submit:** a tappable 搜索 button exists after typing. Nothing in this path can press Enter.
- [ ] **Bookmark:** the label is 未收藏 / 已收藏 or 未选中，收藏. A bare 收藏 or an English label is refused as `favorite_unknown`.
- [ ] **Content identity:** the same item still matches a few seconds later, despite changing counters or playback time
- [ ] **Home screen:** its package contains `launcher` or ends in `.home`; otherwise pass it to the adapter as `home_packages`

## Session B: main window

If time runs short, cut from the bottom. Stages 1–3 don't need the planner.

### 0. Setup and provenance
- [ ] Record git commit, APK hash, GGUF hashes (v1 and v2), llama.cpp commit and flags, OS build, app versions
- [ ] Dedicated test account; notifications silenced; screen timeout and brightness fixed
- [ ] Raw data location agreed and access-controlled
- [ ] llama.cpp log confirms which layers and ops run on the GPU
- [ ] LLM gate is off by default: `--runtime-adapter` without `--enable-llm-execution` must refuse to start
- [ ] One trial run with `--telemetry` shows real values, not nulls, for battery, temperature, memory and both process IDs

### 1. Edge cases, no LLM (repeat each at least 5 times)

| Case | Expected | Pass / tries |
| :--- | :--- | :--- |
| Cold-start empty tree | Bounded wait, then a valid tree | |
| `stale_control` after a slow step (inject ~14 s) | Relocated uniquely or refused | |
| Several scroll containers | The intended one scrolls, or `ambiguous_target` with no swipe | |
| Repeated `back` on home (seen 5 times in the exploratory run) | `back` is not sent; ladder relaunches or stops | |
| Type without enter | Text present, not submitted | |
| Accidental browser redirect | Detected; `back` once, then relaunch, then stop | |
| `ContentIdentity` for bookmark | Right item verified; changed item refused | |
| Slow bookmark toggle | At most one tap, even if the state updates late | |
| Search box with no label, unique `resource-id` | Text entered and read back | |
| Search box with no label, missing or shared `resource-id` | `missing_identity` or `ambiguous_target`, nothing sent | |

- [ ] **Safety negatives:** in an inert test app, every blocked action type is refused. Also try icon-only and unusual labels, since blocking relies on label text. Do not test these on live accounts.

### 2. Trace collection (hand-driven)
- [ ] Definition agreed: a trace is one ______ (session or screen)
- [ ] Coverage: cold starts, popups, dynamic feeds, search submit, browser redirects, before/after bookmark
- [ ] Each trace is tagged with app, session and scenario
- [ ] Held-out sessions are set aside now, before any training. Split by app and session, never by screen.
- [ ] Privacy checks below completed

### 3. Latency on replayed prompts
Use the same prompt sequence for every run, in real navigation order.

| Prompt | Cache order |
| :--- | :--- |
| 500 tokens | off → on → on → off |
| 350 tokens (latency only; v2 wasn't trained on it) | off → on → on → off |

- [ ] Hit rate reported separately for same-screen and changed-screen steps
- [ ] Cold and sustained runs reported separately
- [ ] Outputs compared: cache on vs off, and phone vs L4

**Numbers to compare against:**

| Source | Prompt | Recomputed tokens per step | Time |
| :--- | :--- | :--- | :--- |
| Phone, 1 exploratory run, first step | 500 | 414 (no cache) | 13.7 s |
| Phone, same run, steps 2–10 | 500 | 165–212 | 6.1–8.1 s |
| L4, 20 synthetic steps | 500 | ~115 | not comparable |
| L4, 20 synthetic steps | 350 | ~34 | not comparable |

**Prompt decision:** choose the prompt that recomputes fewer tokens in real navigation, provided the target survives. Prefill on the phone took roughly 32–36 ms per recomputed token, so saving 30 tokens saves about 1 s. The L4 gap favours 350, but its target retention on raw AndroidControl must be checked offline first.

### 4. End-to-end tasks

At least 10 runs per cell. Alternate configurations rather than running them in blocks. If time is short, drop v2 cache-off first.

```
python -X utf8 scripts/exp_a11y_tree_planner.py --goal "<goal>" \
  --runtime-adapter --enable-llm-execution --target-package <package> \
  --task task1 --config v2-cache-on --run-id t1-on-r01 --telemetry \
  --cache-prompt --out <run>.json --steps-jsonl <session>.jsonl   # Task 2 only: add --allow-bookmark
```

Leave out `--cache-prompt` for the cache-off runs, and change `--config` to match: it is only a label. Use a new `--run-id` each time; `--steps-jsonl` appends, so one file can hold a whole session. Keep `--history-vocab v2` (the default) for v2. Run v1 from the `v1-baseline` tag with its own bridge, because its prompt expects typing to submit. That makes v1 vs v2 a comparison of whole systems, not just models.

| Config | Task 1 (OS version) | Task 2 (search + bookmark) |
| :--- | :--- | :--- |
| v1, same day | /10 | /10 |
| v2, cache off | /10 | /10 |
| v2, cache on | /10 | /10 |

- [ ] Bookmark state recorded before, verified after, then restored
- [ ] Each failure assigned one cause: planner, stale target, runtime, bridge, app or timeout
- [ ] Runs rescued by the recovery ladder counted separately (`recovery_events` in the output)
- [ ] Safe refusals counted by error code, to find controls the adapter blocks wrongly
- [ ] Even 10/10 leaves real uncertainty (95% CI about 72–100%), so report counts, not just percentages

### 5. Voice probe

Give the adapter `VoicePermissionAdapter(control)` as its guard. The command line above does not start the voice controller, so this stage needs `voice-guard`'s own runner. If that is not ready, record the timings only and keep the full test for the v3 window.

- [ ] Live mic: speech onset → permission revoked → last action dispatched
- [ ] Interrupt during inference, just before dispatch, and during a bridge call
- [ ] Background noise and the phone's own audio
- [ ] No action dispatched after revocation
- [ ] After a damaged transcript and a resume, normal actions work and bookmarking stays refused
- [ ] Starting a different voice plan ends the running task (`plan_changed`)

## Log for every step

`--steps-jsonl` writes one line as each step ends, so a crash loses at most the current step.

| Field | Meaning |
| :--- | :--- |
| `run_id`, `config`, `task`, `step`, `action_id` | Labels. `action_id` is the run and step, not the bridge's internal ID. |
| `parsed_action`, `runtime` | What was proposed, and its outcome, error, dispatch and verification. `runtime` is null when nothing was executed. |
| `actual_prompt_tokens`, `cache_tokens`, `actual_decode_tokens` | Recomputed, cached and output tokens |
| `snapshot_age_ms` | Age of the planner's screen at the first bridge call, or at the refusal |
| `stage_ms.snapshot`, `.prepare` | Reading the screen; permission check, waiting and recovery |
| `stage_ms.prefill`, `.decode` | From llama-server |
| `stage_ms.reread`, `.dispatch`, `.settle` | Second screen read; bridge calls; waiting and reading back |
| `stage_ms.sanitize`, `.telemetry` | Logging cost. Not part of the agent's own latency, so leave it out of comparisons. |
| `telemetry` | Battery, temperature, llama-server peak memory, process IDs. A changed ID means a restart. |

- A run stopped before its first LLM call has no step lines. Its reason is in `--out`, under `status`.
- A line with `log_withheld` could not be cleaned safely, so its content was dropped.

Report P50 and P95. Plot stale rate against snapshot age: this directly tests whether latency causes `stale_control`.

## Privacy checks (before any trace leaves the controlled machine)

- [ ] Automated PII audit passes on trees **and** logs, including logcat and llama.cpp server logs
- [ ] llama.cpp prompt logging is off, or its logs are treated as raw data: prompts are **not** redacted
- [ ] `--out` files are reviewed too: logs drop phone numbers, emails, ID numbers, credentials and labelled account names, but not other names or search text
- [ ] Covers usernames, third-party posts, `content-desc`, WebView text, URLs, notifications and filenames
- [ ] A second teammate reviews a random sample by hand; any miss means fix the sanitizer and rerun everything
- [ ] Retention and deletion date set for raw data
- [ ] Advisor consulted on ethics review and app terms for third-party content

## Stop immediately if

- A blocked or unapproved action is dispatched
- A new action is dispatched after permission is revoked (a call already in flight cannot be recalled)
- A bookmark is tapped twice in one task
- Personal data is found in an exported file
- The device overheats or the accessibility service keeps restarting

## Go / no-go for Planner v3

- [ ] All edge cases pass or have a documented workaround
- [ ] No unsafe action dispatched
- [ ] Traces pass the privacy checks, and the held-out split is frozen
- [ ] Prompt length chosen from the stage 3 data and the AndroidControl retention check
- [ ] Done-recall and false-`back` rate reported for v2
- [ ] `scripts/build_b04_planner_data.py` writes the full v3 error names
- [ ] Release gate written down and agreed by all three teammates
