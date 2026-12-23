"""Offline replay tests for M2 multi-task expansion (dark mode, note creation, compile_goal)."""

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from task_agent import HOME, NOTES, SETTINGS, compile_goal, dark_mode_task, note_task, run_task
from ui_tree import parse


def _n(pkg, text="", b=(0, 0, 400, 80), click=False, cls="android.widget.TextView", extra=""):
    c = 'clickable="true"' if click else 'clickable="false"'
    return (
        f'<node package="{pkg}" class="{cls}" enabled="true" {c} text="{text}" {extra} '
        f'bounds="[{b[0]},{b[1]}][{b[2]},{b[3]}]"/>'
    )


def _tree(*xs):
    return parse("<hierarchy>" + "".join(xs) + "</hierarchy>")


class TestM2MultiTask(unittest.TestCase):
    def test_compile_goal_natural_language(self):
        self.assertEqual(compile_goal("看看安卓版本").goal, "version")
        self.assertEqual(compile_goal("打开深色模式").goal, "dark_on")
        self.assertEqual(compile_goal("关闭深色模式").goal, "dark_off")
        t_note = compile_goal("新建一条便签：周五交评测报告")
        self.assertIsNotNone(t_note)
        self.assertEqual(t_note.goal, "saved")
        self.assertTrue(any(r.input_text == "周五交评测报告" for r in t_note.routes))
        self.assertIsNone(compile_goal("帮我点一份外卖"))

    def test_dark_mode_full_flow_and_skip_when_already_on(self):
        settings_home = _tree(_n(SETTINGS, "设置"), _n(SETTINGS, "显示与亮度", (0, 200, 400, 280), True))
        display_off = _tree(
            _n(SETTINGS, "显示与亮度"),
            _n(SETTINGS, "深色模式", (0, 200, 400, 280), True, extra='checkable="true" checked="false"'),
        )
        display_on = _tree(
            _n(SETTINGS, "显示与亮度"),
            _n(SETTINGS, "深色模式", (0, 200, 400, 280), True, extra='checkable="true" checked="true"'),
        )
        state = {"page": settings_home, "night": "no"}
        taps = []

        def tap(x, y):
            taps.append((x, y))
            if state["page"] is settings_home:
                state["page"] = display_off
            else:
                state["page"] = display_on
                state["night"] = "yes"

        task = dark_mode_task(enable=True, shell=lambda _: f"Night mode: {state['night']}")
        r = run_task(task, lambda: state["page"], tap, 1080, 2400, poll_interval=0, dry_run=False)
        self.assertEqual(r.status, "ok")
        self.assertEqual(r.value, "night_mode=yes")
        self.assertEqual(len(taps), 2)

        # Already enabled -> 0 taps
        taps.clear()
        r2 = run_task(task, lambda: state["page"], tap, 1080, 2400, poll_interval=0, dry_run=False)
        self.assertEqual(r2.status, "ok")
        self.assertEqual(len(taps), 0)

    def test_non_idempotent_toggle_never_retries_even_with_nav_retries_2(self):
        display_off = _tree(
            _n(SETTINGS, "显示与亮度"),
            _n(SETTINGS, "深色模式", (0, 200, 400, 280), True, extra='checkable="true" checked="false"'),
        )
        tap = Mock()
        task = dark_mode_task(enable=True, shell=lambda _: "Night mode: no")
        r = run_task(task, lambda: display_off, tap, 1080, 2400, poll_interval=0, dry_run=False, max_nav_retries=2)
        self.assertEqual(r.status, "need_human")
        tap.assert_called_once()

    def test_note_creation_full_flow_with_chinese_input(self):
        body = "周五交评测报告"
        notes_empty = _tree(_n(NOTES, "笔记"), _n(NOTES, "新建笔记", (800, 2000, 960, 2160), True))
        editor_empty = _tree(
            _n(NOTES, "新建笔记"),
            _n(NOTES, "正文", (40, 300, 1000, 900), True, cls="android.widget.EditText"),
            _n(NOTES, "完成", (900, 100, 1040, 180), True),
        )
        editor_typed = _tree(
            _n(NOTES, "新建笔记"),
            _n(NOTES, body, (40, 300, 1000, 900), True, cls="android.widget.EditText"),
            _n(NOTES, "完成", (900, 100, 1040, 180), True),
        )
        notes_saved = _tree(_n(NOTES, "笔记"), _n(NOTES, body, (40, 300, 1000, 420), False))

        state = {"page": notes_empty}
        typed = []

        def tap(x, y):
            if state["page"] is notes_empty:
                state["page"] = editor_empty
            elif state["page"] is editor_typed:
                state["page"] = notes_saved

        def do_input(text):
            typed.append(text)
            state["page"] = editor_typed

        r = run_task(
            note_task(body), lambda: state["page"], tap, 1080, 2400,
            input_text=do_input, poll_interval=0, dry_run=False,
        )
        self.assertEqual(r.status, "ok")
        self.assertEqual(r.value, body)
        self.assertEqual(typed, [body])


if __name__ == "__main__":
    unittest.main()
