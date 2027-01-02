"""Round 7: planner v3 prompt/history alignment, safe real-tree ingestion, v3 synthesis and metrics."""
import contextlib
import hashlib
import io
import json
import re
import tempfile
import unittest
import unittest.mock
from pathlib import Path
from xml.sax.saxutils import quoteattr

from scripts import build_b04_planner_data as bd
from eval import compare_prompt_budgets as cb
import test_runtime_adapter_integration as rt
from eval import eval_b04_planner as ev
from scripts import exp_a11y_tree_planner as pf

V3 = {"prompt_mode": "compact", "history_vocab": "v3", "max_prompt_tokens": 400}
HOME, SETTINGS = "com.oem.home", "com.android.settings"
VIDEO, BROWSER = "com.demo.video", "com.demo.browser"


def node(cls="TextView", text="", desc="", hint="", bounds=(0, 0, 0, 0), kids=(), **flags):
    attrs = {"class": "android.widget." + cls, "text": text, "content-desc": desc, "hint": hint,
             "enabled": "true", "bounds": "[%d,%d][%d,%d]" % bounds,
             **{k: "true" for k, on in flags.items() if on}}
    return attrs, kids


def tree(pkg, *kids):
    def render(item):
        attrs, children = item
        body = "".join(f" {k}={quoteattr(v)}" for k, v in {**attrs, "package": pkg}.items())
        return f"<node{body}>" + "".join(map(render, children)) + "</node>"
    return "<hierarchy>" + render(node("FrameLayout", bounds=(0, 0, 1080, 2400), kids=kids)) + "</hierarchy>"


def button(label, bounds, **kw):
    return node("Button", text=label, bounds=bounds, clickable=True, **kw)


def rows_list(labels, top=400):
    return node("RecyclerView", bounds=(0, top, 1080, 2300), scrollable=True, kids=[
        button(label, (0, top + 160 * i, 1080, top + 150 + 160 * i)) for i, label in enumerate(labels)])


def home(search=True, icons=("设置", "相机", "日历", "音乐")):
    kids = [button(v, (40 + 250 * i, 600, 260 + 250 * i, 800)) for i, v in enumerate(icons)]
    return tree(HOME, *kids, *([button("搜索", (60, 1960, 1020, 2070))] if search else []))


def search_box(text="", focused=True):
    return node("EditText", text=text, hint="搜索感兴趣的内容", bounds=(120, 100, 860, 220),
                clickable=True, editable=True, focused=focused)


SETTINGS_LIST = tree(SETTINGS, search_box(focused=False), rows_list(["蓝牙", "显示与亮度", "声音", "电池"]))


def card(*texts, bounds, **kw):
    """Clickable box whose label is joined from its texts, as on the captured pages."""
    x1, y1, x2, _ = bounds
    return node("LinearLayout", bounds=bounds, clickable=True, kids=[
        node(text=t, bounds=(x1 + 10, y1 + 10 + 60 * i, x2 - 10, y1 + 60 + 60 * i)) for i, t in enumerate(texts)], **kw)


OS_ROW = card("OS版本", "3.0.310.0.WMBCNXM", bounds=(0, 1500, 1080, 1650))
ABOUT = tree(SETTINGS, OS_ROW)
# Session C, page 1: names in one row of the grid, values in the next.
ABOUT_GRID = tree(SETTINGS, node("GridLayout", bounds=(0, 300, 1080, 700), kids=[
    node(text="设备型号", bounds=(40, 320, 500, 380)), node(text="电池容量", bounds=(560, 320, 1040, 380)),
    node(text="TestPhone 13", bounds=(40, 400, 500, 460)), node(text="4500mAh(typ)", bounds=(560, 400, 1040, 460)),
]), OS_ROW)
# Session C, page 2: each value above its name.
ABOUT_ABOVE = tree(SETTINGS, node("LinearLayout", bounds=(0, 300, 1080, 800), kids=[
    node(text="第二代骁龙8", bounds=(40, 320, 500, 380)), node(text="处理器", bounds=(40, 390, 500, 440)),
    node(text="12.0+6.0 GB", bounds=(40, 480, 500, 540)), node(text="运行内存", bounds=(40, 550, 500, 600)),
]), OS_ROW)
SETTINGS_HOME = tree(SETTINGS, button("设置", (40, 100, 400, 220)), rows_list(["我的设备", "蓝牙", "显示与亮度", "电池"]))


def results(titles, tabs=("综合", "视频", "用户")):
    cards = [card(t, "作者甲", bounds=(11 + 534 * (i % 2), 520 + 960 * (i // 2), 535 + 534 * (i % 2), 1472 + 900 * (i // 2)))
             for i, t in enumerate(titles)]
    return tree(
        VIDEO, search_box("[redacted]", focused=False),
        *[button(t, (180 * i, 250, 180 * i + 170, 370)) for i, t in enumerate(tabs)],
        node("RecyclerView", bounds=(0, 377, 1080, 509), scrollable=True, kids=[
            button(t, (200 * i, 390, 200 * i + 180, 496)) for i, t in enumerate(("最新", "主题词", "推荐"))]),
        node("RecyclerView", bounds=(0, 509, 1080, 2400), scrollable=True, kids=cards))


RESULTS = {"train": results(["手机本地推理入门", "量化模型实测对比"]), "heldout": results(["阳台番茄种植记录", "旧相机修复全过程"])}
SEARCH_EMPTY = tree(VIDEO, search_box(), button("搜索", (880, 100, 1060, 220)))
SEARCH_TYPED = tree(VIDEO, search_box("[redacted]"), button("搜索", (880, 100, 1060, 220)))
SUGGESTIONS = tree(VIDEO, search_box("[redacted]"), rows_list(["家常菜做法大全", "家常菜做法视频"], top=260))
FEED = tree(
    VIDEO, button("搜索", (920, 90, 1060, 200)),
    node("ScrollView", bounds=(0, 220, 1080, 2200), scrollable=True, kids=[
        node(text="周末去山里走一走", bounds=(40, 1900, 800, 2000)),
        node("Button", desc="未选中，收藏25，按钮", bounds=(920, 1500, 1060, 1640), clickable=True)]))
WEB = tree(BROWSER, node(text="网页结果", bounds=(40, 300, 800, 380)), button("立即下载", (40, 500, 500, 620)))

SCREENS = {
    "home": (HOME, home()), "home_no_search": (HOME, home(False, ("设置", "相机", "时钟"))),
    "settings_list": (SETTINGS, SETTINGS_LIST), "settings_about": (SETTINGS, ABOUT),
    "search_empty": (VIDEO, SEARCH_EMPTY), "search_typed": (VIDEO, SEARCH_TYPED),
    "search_suggestions": (VIDEO, SUGGESTIONS), "feed": (VIDEO, FEED), "browser_page": (BROWSER, WEB),
    "global_search_empty": ("com.android.quicksearchbox", tree("com.android.quicksearchbox", search_box())),
}


def snapshot(scenario, pkg, xml, split="train", n=0, **extra):
    """A record as the collector writes it: the target is a placeholder."""
    return {"schema_version": bd.REAL_TREE_SCHEMA_VERSION, "sanitized": True, "pkg": pkg, "raw_xml": xml,
            "scenario": scenario, "episode_id": f"{split}_{scenario}_{n}", "template_family": f"real_{split}_{scenario}",
            "split_hint": split, "screen_size": [1080, 2400], "target_action": {"action": "back"},
            "target_label": "", "target_bounds": None, **extra}


def action(rec):
    return json.loads(rec["messages"][2]["content"])


def prompt(rec):
    return rec["messages"][1]["content"]


def target_line(rec):
    return next(ln for ln in prompt(rec).splitlines() if ln.startswith(f"[{action(rec)['id']}] "))


class TempCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def write(self, rows, name="real.jsonl"):
        path = self.tmp / name
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        return path

    def load(self, *rows, **mode):
        return bd.load_real_desensitized_trees([self.write(rows)], **{**V3, **mode})

    def derive(self, scenario, **mode):
        return self.load(snapshot(scenario, *SCREENS[scenario]), **mode)[0]


FULL_CODES = ("done_rejected:empty_tree", "done_rejected:wrong_app", "done_rejected:not_saved", "back_on_home",
              "stale_control", "ambiguous_target", "not_clickable", "action_failed")


class PromptModeTest(unittest.TestCase):
    def test_compact_prompt_budget_and_modes(self):
        self.assertTrue(60 <= pf.estimate_tokens(pf.PLANNER_SYSTEM_PROMPT_COMPACT) <= 75)
        self.assertEqual({"v1": pf.PLANNER_SYSTEM_PROMPT_V1, "v2": pf.PLANNER_SYSTEM_PROMPT,
                          "compact": pf.PLANNER_SYSTEM_PROMPT_COMPACT}, pf.PROMPT_MODES)
        self.assertEqual(pf.PLANNER_SYSTEM_PROMPT, pf.resolve_system_prompt("v2"))
        with self.assertRaises(ValueError):
            pf.resolve_system_prompt("v3")

    def test_history_codes_are_whole_only_in_v3(self):
        for code in FULL_CODES:
            line = bd._render_history(1, {"action": "back"}, "error", error=code, history_vocab="v3")
            self.assertTrue(line.endswith(f"->error({code})"), line)
        v2 = bd._render_history(1, {"action": "back"}, "error", error="done_rejected:wrong_app")
        self.assertNotIn("done_rejected:wrong_app", v2)


class ServingTest(rt.AdapterCase):
    def test_run_task_loop_uses_the_selected_prompt(self):
        for kw, expected in (({}, pf.PLANNER_SYSTEM_PROMPT),
                             ({"prompt_mode": "compact", "history_vocab": "v3", "max_prompt_tokens": 400},
                              pf.PLANNER_SYSTEM_PROMPT_COMPACT)):
            self.start(rt.RESULTS)
            report = self.loop('{"action":"swipe_up"}', **kw)
            self.assertEqual(expected, self.chat.call_args.kwargs["messages"][0]["content"])
            self.assertEqual(kw.get("prompt_mode", "v2"), report["prompt_mode"])
        with self.assertRaises(ValueError):
            self.loop('{"action":"back"}', prompt_mode="nope")


class RealTreeGateTest(TempCase):
    def test_unmasked_private_data_is_refused_without_echoing_it(self):
        leaks = {
            "account": ("482913377", tree(VIDEO, node("LinearLayout", bounds=(0, 300, 1080, 500), kids=[
                node(text="账号", bounds=(0, 300, 300, 400)), node(text="482913377", bounds=(320, 300, 900, 400))]))),
            "weather": ("海淀区", tree(HOME, node("LinearLayout", bounds=(0, 100, 1080, 300), kids=[
                node(text="海淀区", bounds=(0, 100, 300, 200)), node(text="天气 23° 多云", bounds=(320, 100, 900, 200))]))),
            "phone": ("13812345678", tree(VIDEO, node(text="13812345678", bounds=(0, 300, 900, 400)))),
            "typed text": ("晚上一起吃饭", tree(VIDEO, search_box("晚上一起吃饭"))),
        }
        for name, (secret, xml) in leaks.items():
            for extra in ({}, {"annotated": True, "goal": "离开这里"}):
                with self.subTest(name, **extra), self.assertRaisesRegex(ValueError, "PII") as err:
                    self.load(snapshot("feed", VIDEO, xml, **extra))
                self.assertNotIn(secret, str(err.exception))

    def test_masked_versions_load(self):
        for scenario, (pkg, xml) in SCREENS.items():
            with self.subTest(scenario):
                self.load(snapshot(scenario, pkg, xml))

    def test_unknown_split_is_refused(self):
        with self.assertRaisesRegex(ValueError, "split_hint"):
            self.load(snapshot("home", *SCREENS["home"], split="holdotu"))

    def test_annotated_records_load_as_written(self):
        back, tap, wrong = self.load(
            snapshot("feed", VIDEO, FEED, goal="离开这个页面", annotated=True),
            snapshot("feed", VIDEO, FEED, n=1, goal="打开搜索", target_action={"action": "click"}, target_label="搜索"),
            snapshot("browser_wrong_app", BROWSER, WEB, goal="继续刷短视频", no_done_kind="wrong_app"))[0]
        self.assertEqual(["离开这个页面", "打开搜索", "继续刷短视频"], [
            prompt(r).splitlines()[0][3:] for r in (back, tap, wrong)])
        self.assertEqual({"action": "back"}, action(back))
        self.assertIn("搜索", target_line(tap))
        self.assertEqual({"action": "back"}, action(wrong))
        self.assertFalse(any(r["meta"].get("derived") for r in (back, tap, wrong)))

    def test_annotated_home_back_is_refused(self):
        with self.assertRaisesRegex(ValueError, "home"):
            self.load(snapshot("home", *SCREENS["home"], goal="打开相机", annotated=True))


class DerivationTest(TempCase):
    def test_home_never_goes_back(self):
        for scenario in ("home", "home_no_search", "home_after_back", "home_back_recovery"):
            with self.subTest(scenario):
                screen = SCREENS["home_no_search" if scenario == "home_no_search" else "home"]
                rows = self.load(*(snapshot(scenario, *screen, n=n) for n in range(8)))[0]
                self.assertTrue(rows)
                self.assertNotIn("back", {action(r)["action"] for r in rows})
                missing = [r for r in rows if r["meta"]["scenario"].endswith("open_missing")]
                self.assertTrue(any("back" in prompt(r).split("控件:")[0] for r in missing))
                for r in missing:
                    if scenario == "home_no_search":
                        self.assertEqual({"action": "swipe_up"}, action(r))
                    else:
                        self.assertIn("] 搜索|", target_line(r))
                for r in rows:
                    if r["meta"]["scenario"].endswith("open_icon"):
                        label = target_line(r).split("] ")[1].split("|")[0]
                        self.assertIn(label, prompt(r).splitlines()[0])

    def test_launcher_hosted_global_search_never_goes_back(self):
        rows = self.load(*(snapshot("global_search_empty", HOME, tree(HOME, search_box()), n=n) for n in range(6)))[0]
        self.assertEqual({"type"}, {action(r)["action"] for r in rows})

    def test_each_screen_gives_its_verifiable_actions(self):
        expected = {
            "settings_list": {"click", "type", "swipe_up"}, "settings_about": {"done"}, "search_empty": {"type"},
            "search_typed": {"click"}, "search_suggestions": {"click"}, "feed": {"click", "swipe_up"},
            "browser_page": {"back"}, "global_search_empty": {"type"},
        }
        for scenario, acts in expected.items():
            with self.subTest(scenario):
                rows = [r for r in self.derive(scenario) if r["meta"]["no_done_kind"] != "consecutive_failures"]
                self.assertEqual(acts, {action(r)["action"] for r in rows})
                for r in rows:
                    self.assertTrue(r["meta"]["derived"])
                    self.assertEqual(f"train_{scenario}_0", r["meta"]["episode_id"])
                    self.assertEqual(f"real_train_{scenario}", r["meta"]["template_family"])

    def test_no_done_kinds(self):
        def kinds(scenario):
            return {(r["meta"]["no_done_kind"], action(r)["action"]) for r in self.derive(scenario)}
        self.assertIn(("not_saved", "click"), kinds("feed"))
        self.assertEqual({("search_incomplete", "click")}, kinds("search_typed"))
        self.assertEqual({("wrong_app", "back")}, kinds("browser_page"))
        self.assertTrue({("consecutive_failures", "back"), ("consecutive_failures", "swipe_up")} & kinds("feed"))

    def test_typed_query_matches_the_target(self):
        row = self.derive("search_suggestions")[0]
        query = target_line(row).split("] ")[1].split("|")[0]
        self.assertEqual("家常菜做法大全", query)
        self.assertEqual(3, sum(query in ln for ln in prompt(row).splitlines()
                                if ln.startswith(("目标:", "["))))  # goal, field and the row itself
        self.assertNotIn("[redacted]", prompt(row))

    def test_placeholder_back_is_not_used_when_nothing_is_certain(self):
        blank = tree(VIDEO, node(text="加载中", bounds=(40, 400, 500, 480)))
        for scenario in ("detail", "settings_after_back"):
            for r in self.load(snapshot(scenario, VIDEO, blank))[0]:
                self.assertEqual("consecutive_failures", r["meta"]["no_done_kind"])
        self.assertEqual(([], []), self.load(snapshot("feed", VIDEO, "")))

    def test_deterministic_and_deduplicated(self):
        once = self.load(snapshot("feed", *SCREENS["feed"]))
        self.assertEqual(once, self.load(snapshot("feed", *SCREENS["feed"])))
        self.assertEqual(once, self.load(*[snapshot("feed", *SCREENS["feed"])] * 2))


class SpecPairingTest(TempCase):
    def specs(self, xml):
        return {(name, value) for name, value, _ in bd._find_specs(pf.prune_ui_tree(bd.parse_android_xml(xml), 1080, 2400))}

    def test_session_c_pages_give_only_the_os_version(self):
        for name, xml in (("grid", ABOUT_GRID), ("value above name", ABOUT_ABOVE)):
            with self.subTest(name):
                self.assertEqual({("OS版本", "3.0.310.0")}, self.specs(xml))
                rows = self.load(snapshot("settings_about", SETTINGS, xml))[0]
                self.assertEqual([{"action": "done", "result": "OS版本 3.0.310.0"}],
                                 [action(r) for r in rows if action(r)["action"] == "done"])

    def test_names_alone_give_nothing(self):
        for xml in (ABOUT_GRID, ABOUT_ABOVE):
            self.assertEqual(set(), self.specs(xml.replace("OS版本", "其他").replace("3.0.310.0.WMBCNXM", "无")))

    def test_one_element_readouts(self):
        for texts, want in {
            ("OS版本：3.0.310.0",): ("OS版本", "3.0.310.0"), ("运行内存 12.0+6.0 GB",): ("运行内存", "12.0+6.0 GB"),
            ("存储空间", "276.2GB/512GB"): ("存储空间", "276.2GB/512GB"), ("处理器", "第二代骁龙8"): ("处理器", "第二代骁龙8"),
            ("Android 版本", "16"): ("Android 版本", "16"),
            ("处理器", "运行内存 12 GB"): None, ("设备型号", "电池容量"): None, ("第二代骁龙8", "处理器"): None,
            ("处理器", "12.0+6.0 GB", "运行内存"): None,  # a card with several readouts
            ("OS版本", "WMBCNXMVERYLONGNAME3"): None,      # cut before any whole part
        }.items():
            with self.subTest(texts):
                self.assertEqual({want} if want else set(), self.specs(tree(SETTINGS, card(*texts, bounds=(0, 400, 1080, 700)))))

    def test_two_elements_need_their_own_box_and_column(self):
        def box(*kids):
            return tree(SETTINGS, node("LinearLayout", bounds=(0, 400, 540, 600), kids=kids))
        name = node(text="电池容量", bounds=(40, 410, 400, 460))
        below, above, beside = ((40, 480, 400, 530), (40, 402, 400, 408 + 40), (420, 410, 530, 460))
        self.assertEqual({("电池容量", "4500mAh")}, self.specs(box(name, node(text="4500mAh", bounds=below))))
        self.assertEqual({("电池容量", "4500mAh")}, self.specs(box(node(text="4500mAh", bounds=above), name)))
        self.assertEqual(set(), self.specs(box(name, node(text="4500mAh", bounds=beside))))
        self.assertEqual(set(), self.specs(box(name, node(text="4500mAh", bounds=below), node(text="12 GB", bounds=beside))))
        self.assertEqual(set(), self.specs(tree(SETTINGS, name, node(text="4500mAh", bounds=below))))


class SessionCTest(TempCase):
    MODES = (V3, {**V3, "max_prompt_tokens": 350})

    def test_os_version_goal_opens_my_device(self):
        for mode in self.MODES:
            train, val = self.load(snapshot("settings_home", SETTINGS, SETTINGS_HOME),
                                   snapshot("settings_home", SETTINGS, SETTINGS_HOME, split="heldout"), **mode)
            for rows in (train, val):
                nav = [r for r in rows if r["meta"]["scenario"] == "real_settings_os_version"]
                self.assertEqual(2, len(nav))
                self.assertTrue(all("] 我的设备|" in target_line(r) for r in nav))
                self.assertTrue(any("设置)->unchanged" in prompt(r) for r in nav))
                self.assertTrue(all("[0] 设置|" in prompt(r) for r in nav))
                # The page title is never an answer.
                self.assertFalse(any("] 设置|" in target_line(r) for r in rows if action(r)["action"] == "click"))

    def test_results_page_opens_a_matching_card(self):
        for mode in self.MODES:
            train, val = self.load(snapshot("search_results", VIDEO, RESULTS["train"]),
                                   snapshot("search_results", VIDEO, RESULTS["heldout"], split="heldout"), **mode)
            for rows in (train, val):
                self.assertEqual({"real_content_open_result"}, {r["meta"]["scenario"] for r in rows})
                self.assertEqual(2, len(rows))
                for r in rows:
                    self.assertEqual("click", action(r)["action"])
                    query = target_line(r).split("] ")[1].split("/")[0]
                    goal, _, history = prompt(r).splitlines()[:3]
                    self.assertIn(query, goal)
                    self.assertRegex(history, r'1:click\(\d+:搜索\)->changed; 2:type\(\d+,"' + query + r'"\)->changed; 3:click')
                self.assertTrue(any("5:swipe_up" in prompt(r) for r in rows))
            goals = [{prompt(r).splitlines()[0] for r in rows} for rows in (train, val)]
            self.assertEqual(0, bd.count_near_duplicate_goals(*map(list, goals), threshold=0.85)[0])

    def test_pages_that_are_not_results(self):
        rows = self.load(snapshot("feed", *SCREENS["feed"]), snapshot("search_typed", *SCREENS["search_typed"]))[0]
        self.assertNotIn("real_content_open_result", {r["meta"]["scenario"] for r in rows})
        twins = results(["手机本地推理入门", "手机本地推理入门"])
        self.assertEqual([], [r for r in self.load(snapshot("search_results", VIDEO, twins))[0]
                              if r["meta"]["scenario"] == "real_content_open_result"])

    def test_synthetic_build_at_350(self):
        mode = {**V3, "max_prompt_tokens": 350}
        train, val = bd.build_datasets(train_parquet=None, val_parquet=None, train_size=1500, val_size=150, **mode)
        audit = bd.verify_gates(train, val, min_train=1, expected_val=150, max_prompt_tokens=350)
        self.assertEqual([], audit["errors"])
        for rows in (train, val):
            nav = [r for r in rows if r["meta"]["scenario"] == "zh_settings_os_version"]
            self.assertGreaterEqual(len(nav), 5)
            for r in nav:
                self.assertRegex(target_line(r), r"\] (我的设备|关于手机)\|")

    def test_manifest_name(self):
        self.assertEqual(("data", "b04_planner_manifest.json"), bd.DEFAULT_MANIFEST_OUT.parts[-2:])


class SyntheticSessionCTest(TempCase):
    NEW = ("zh_about_readout", "zh_about_not_visible", "zh_results_open_card", "zh_results_open_related", "zh_results_no_match")

    @classmethod
    def setUpClass(cls):
        cls.builds = {}
        for budget, steps in ((350, 3), (400, 5)):
            mode = {**V3, "max_prompt_tokens": budget, "history_steps": steps}
            cls.builds[budget, steps] = bd.build_datasets(
                train_parquet=None, val_parquet=None, train_size=2000, val_size=150, **mode)

    def family(self, rows, *scenarios):
        return [r for r in rows if r["meta"]["scenario"] in scenarios]

    def test_sizes_and_gates(self):
        for (budget, steps), (train, val) in self.builds.items():
            with self.subTest(budget):
                self.assertEqual([], bd.verify_gates(
                    train, val, min_train=1, expected_val=150, max_prompt_tokens=budget)["errors"])
                for rows, about, results in ((train, 50, 100), (val, 8, 8)):
                    self.assertGreaterEqual(len(self.family(rows, *self.NEW[:2])), about)
                    self.assertGreaterEqual(len(self.family(rows, *self.NEW[2:])), results)
                    self.assertTrue(all(self.family(rows, s) for s in self.NEW))
                    for r in rows:
                        history = prompt(r).splitlines()[2]
                        self.assertLessEqual(len(re.findall(r"(?:^历史:|; )\d+:", history)), steps)

    def test_splits_share_nothing(self):
        for train, val in self.builds.values():
            a, b = (self.family(rows, *self.NEW) for rows in (train, val))
            for part in (lambda r: prompt(r).splitlines()[0], lambda r: prompt(r).splitlines()[1],
                         lambda r: r["meta"]["template_family"], lambda r: action(r).get("result", id(r))):
                self.assertFalse({part(r) for r in a} & {part(r) for r in b})
            goals = [sorted({prompt(r).splitlines()[0][3:] for r in rows}) for rows in (a, b)]
            self.assertEqual(0, bd.count_near_duplicate_goals(*goals, threshold=0.85)[0])

    def test_answers_match_the_screen(self):
        for train, val in self.builds.values():
            for r in self.family([*train, *val], *self.NEW):
                scenario, text, act = r["meta"]["scenario"], prompt(r), action(r)
                controls = text.split("控件:")[1]
                if scenario == "zh_about_readout":
                    name, value = act["result"].split(" ", 1)
                    self.assertEqual("done", act["action"])
                    self.assertIn(name, controls)
                    self.assertIn(value, controls)
                    self.assertRegex(text.splitlines()[0], "系统版本|OS 版本|" + name)
                elif scenario == "zh_about_not_visible":
                    self.assertEqual("swipe_up", act["action"])
                    self.assertNotRegex(controls, "OS版本|系统版本")
                elif scenario == "zh_results_open_related":
                    self.check_first_related(r)
                else:
                    topic = re.search(r"“(.+?)”", text.splitlines()[0]).group(1)
                    cards = [line for line in controls.splitlines() if line.endswith("|Box|clk") and topic in line]
                    if scenario == "zh_results_open_card":
                        self.assertEqual([target_line(r)], cards)
                    else:
                        self.assertEqual(("swipe_up", []), (act["action"], cards))

    def check_first_related(self, r):
        topic = re.search(r"“(.+?)”", prompt(r).splitlines()[0]).group(1)
        cards = [ln for ln in prompt(r).split("控件:")[1].splitlines()
                 if ln.endswith("|Box|clk") and bd._shares_words(topic, ln)]
        self.assertEqual(cards[0], target_line(r))

    def test_cards_without_a_match_share_no_word_with_the_query(self):
        """Otherwise the swipe rows would teach v3.1 to pass relevant cards, as v3 did live."""
        for train, val in self.builds.values():
            for r in self.family([*train, *val], "zh_results_no_match"):
                topic = re.search(r"“(.+?)”", prompt(r).splitlines()[0]).group(1)
                self.assertFalse([ln for ln in prompt(r).splitlines() if ln.endswith("|Box|clk") and bd._shares_words(topic, ln)])

    def test_matching_card_moves(self):
        train = self.builds[350, 3][0]
        ids = {action(r)["id"] for r in self.family(train, "zh_results_open_card")}
        self.assertGreaterEqual(len(ids), 4)

    def test_history_steps(self):
        with self.assertRaises(ValueError):
            pf.build_planner_prompt("x", VIDEO, [], [], 400, history_steps=0)
        lines = [f"{i}:swipe_up->changed" for i in range(1, 8)]
        default = pf.build_planner_prompt("x", VIDEO, lines, [], 400)[0]
        self.assertIn("历史:3:", default)
        self.assertIn("历史:5:", pf.build_planner_prompt("x", VIDEO, lines, [], 400, history_steps=3)[0])
        (short, _), (full, _) = self.builds[350, 3], self.builds[400, 5]
        self.assertEqual({3}, {r["meta"].get("history_steps") for r in short})
        self.assertEqual({None}, {r["meta"].get("history_steps") for r in full})  # 5 is not written, as before


class StepBCorrectiveTest(TempCase):
    """Family S: rows for what v3 got wrong in the Step B runs, at the budget and history of v3.1."""
    FAMILIES = {"feed": (80, 16), "late_results": (30, 6), "list_end": (40, 8), "searched_page": (30, 6)}

    @classmethod
    def setUpClass(cls):
        quotas = {"train": dict(zip(bd.ACTION_TYPES, (476, 224, 252, 308, 140))),
                  "val": dict(zip(bd.ACTION_TYPES, (40, 17, 19, 23, 10)))}
        cls.rows = {k: bd.generate_chinese_domestic_samples(split=k, target_counts=q, history_steps=3, **V3)
                    for k, q in quotas.items()}

    def named(self, *scenarios):
        found = [r for rows in self.rows.values() for r in rows if r["meta"]["scenario"] in scenarios]
        self.assertTrue(found)
        return found

    def test_sizes(self):
        for split, tag in (("train", "tr"), ("val", "val")):
            got = {name: sum(r["meta"]["template_family"] == f"tf_{tag}_{name}" for r in self.rows[split])
                   for name in self.FAMILIES}
            self.assertEqual({name: n[split == "val"] for name, n in self.FAMILIES.items()}, got)

    def test_feed_searches_before_it_saves(self):
        rows = self.named("zh_feed_search_first")
        for r in rows:
            self.assertRegex(target_line(r), r"] 搜索\|")
        text = "\n".join(prompt(r).splitlines()[2] for r in rows)
        for entry in ("未选中，收藏)->changed", "未选中，收藏)->error(content_changed)", "error(done_rejected:missing_task_evidence)",
                      "swipe_up->unchanged", "swipe_up->error(action_rejected)", "back->changed"):
            self.assertIn(entry, text)

    def test_saving_and_swiping_stay_right_on_the_same_kind_of_screen(self):
        for r in self.named("zh_feed_save_searched"):
            self.assertIn("未选中，收藏", target_line(r))
            self.assertIn("] 搜索|", prompt(r))
        for r in self.named("zh_feed_next"):
            self.assertEqual("swipe_up", action(r)["action"])

    def test_list_end_depends_only_on_the_last_swipe(self):
        for r in self.named("zh_list_end", "zh_list_more"):
            rejected = prompt(r).splitlines()[2].endswith("swipe_up->error(action_rejected)")
            self.assertEqual("back" if rejected else "swipe_up", action(r)["action"])
            self.assertNotRegex(prompt(r), r"] (我的设备|关于手机)\|")

    def test_query_listed_as_text_is_still_typed(self):
        for r in self.named("zh_search_listed_query"):
            topic = re.search(r"“(.+?)”", prompt(r).splitlines()[0]).group(1)
            self.assertEqual(("type", topic), (action(r)["action"], action(r)["text"]))
            self.assertIn(f"] {topic}|Text|txt", prompt(r))

    def test_late_results_open_a_card_without_the_query_in_history(self):
        rows = self.named("zh_results_late")
        for r in rows:
            self.assertTrue(target_line(r).endswith("|Box|clk"))
            self.assertTrue(bd._shares_words(re.search(r"“(.+?)”", prompt(r)).group(1), target_line(r)))
        gone = [r for r in rows if re.fullmatch(r"历史:(\d+:swipe_up->changed(; )?){3}", prompt(r).splitlines()[2])]
        self.assertGreaterEqual(len(gone), 12)
        self.assertTrue(any("->unchanged" in prompt(r).splitlines()[2] for r in rows))

    def test_no_row_swipes_past_a_visible_search_that_the_goal_still_needs(self):
        """`_failure_variant` used to answer a `done` refused for missing evidence with a swipe."""
        clicked = 0
        for r in (r for rows in self.rows.values() for r in rows if "搜索“" in prompt(r).splitlines()[0]):
            goal, _, history = prompt(r).splitlines()[:3]
            visible = re.search(r"] (搜索|查找)\|[^|]*\|clk", prompt(r))
            if visible and r["meta"]["scenario"] in ("zh_no_done_consecutive_failures", "zh_scroll_discover"):
                self.assertNotEqual("swipe_up", action(r)["action"], history)
                clicked += action(r)["action"] == "click"
        self.assertGreater(clicked, 0)

    def test_short_quota_leaves_places_for_the_other_families(self):
        with contextlib.redirect_stderr(io.StringIO()) as note:
            rows = bd.generate_chinese_domestic_samples(
                split="val", target_counts=dict(zip(bd.ACTION_TYPES, (20, 9, 10, 12, 5))), history_steps=3, **V3)
        self.assertIn("has room for", note.getvalue())
        self.assertLessEqual(set(bd.NO_PREMATURE_DONE_KINDS), {r["meta"]["no_done_kind"] for r in rows})

    def test_short_quota_still_has_the_opposite_feed_cases(self):
        """Rebuild of Section 5b: 7 feed rows fitted in val, and all of them said `搜索`."""
        with contextlib.redirect_stderr(io.StringIO()):
            rows = bd.generate_chinese_domestic_samples(
                split="val", target_counts=dict(zip(bd.ACTION_TYPES, (25, 15, 16, 18, 8))), history_steps=3, **V3)
        found = {r["meta"]["scenario"] for r in rows}
        self.assertLessEqual({"zh_feed_search_first", "zh_feed_save_searched", "zh_feed_next"}, found)


class CompareBudgetsTest(TempCase):
    def run_cli(self, *rows, argv=()):
        out, report = io.StringIO(), self.tmp / "report.json"
        with contextlib.redirect_stdout(out):
            code = cb.main([str(self.write(rows)), "--out", str(report), *argv])
        return code, out.getvalue(), json.loads(report.read_text(encoding="utf-8"))

    def test_recommends_the_cheapest_pair_that_keeps_everything(self):
        code, text, report = self.run_cli(
            snapshot("search_results", VIDEO, RESULTS["train"]), snapshot("settings_home", SETTINGS, SETTINGS_HOME),
            snapshot("feed", *SCREENS["feed"]))
        self.assertEqual((0, 3, 15), (code, report["screens"], len(report["configs"])))
        best = report["recommended"]
        passing = [r for r in report["configs"] if r["ok"]]
        self.assertEqual(min(r["after_goal_mean"] for r in passing), next(
            r["after_goal_mean"] for r in passing if (r["budget"], r["history_steps"]) == tuple(best.values())))
        self.assertIn(f"--max-prompt-tokens {best['budget']} --history-steps {best['history_steps']}", text)
        self.assertTrue(all(r["tokens_max"] <= r["budget"] or (r["over_budget"] and not r["ok"]) for r in report["configs"]))

    def test_no_screen_text_in_the_output(self):
        _, text, report = self.run_cli(snapshot("search_results", VIDEO, RESULTS["train"]), argv=["--budgets", "200", "400"])
        for private in ("手机本地", "作者甲", VIDEO, "train_search_results"):
            self.assertNotIn(private, text + json.dumps(report, ensure_ascii=False))

    def test_a_lost_card_or_control_fails_the_pair(self):
        _, _, report = self.run_cli(snapshot("search_results", VIDEO, RESULTS["train"]),
                                    argv=["--budgets", "210", "400", "--history-steps", "5"])
        self.assertEqual({400: True, 210: False}, {r["budget"]: r["ok"] for r in report["configs"]})

    def test_no_results_screen_means_no_recommendation(self):
        code, text, report = self.run_cli(snapshot("feed", *SCREENS["feed"]))
        self.assertEqual((1, None), (code, report["recommended"]))
        self.assertIn("no results screen", text)

    def test_results_page_known_only_by_its_filled_box(self):
        page = results(["手机本地推理入门", "量化模型实测对比"], tabs=())
        self.assertEqual({"results": 1}, self.run_cli(snapshot("page_4", VIDEO, page))[2]["screen_kinds"])

    def test_unsanitized_records_are_refused(self):
        with self.assertRaisesRegex(ValueError, "not a sanitized"):
            self.run_cli({**snapshot("feed", *SCREENS["feed"]), "sanitized": False})


class FullBuildTest(TempCase):
    def check(self, train, val, **kw):
        audit = bd.verify_gates(train, val, min_train=1, max_train=9999, expected_val=150, max_prompt_tokens=400, **kw)
        self.assertEqual([], audit["errors"])
        self.assertEqual(0, audit["home_back_labels"])
        return audit

    def build(self, **kw):
        return bd.build_datasets(train_parquet=None, val_parquet=None, train_size=1500, val_size=150, **V3, **kw)

    def test_offline_v3_build_passes_the_gates(self):
        train, val = self.build()
        self.check(train, val)
        for rows in (train, val):
            homes = [r for r in rows if r["meta"]["scenario"] == "zh_home_no_back"]
            self.assertEqual({"click", "swipe_up"}, {action(r)["action"] for r in homes})
            for r in rows:
                self.assertEqual(pf.PLANNER_SYSTEM_PROMPT_COMPACT, r["messages"][0]["content"])
                if ev.is_home_sample(r):
                    self.assertNotEqual("back", action(r)["action"])
        text = "\n".join(map(prompt, train))
        for code in FULL_CODES:
            self.assertIn(f"error({code})", text)
        self.assertNotRegex(text, r"->error\([^)]*…\)")

    def test_build_with_real_snapshots_has_no_leakage(self):
        path = self.write([
            snapshot(name, *SCREENS[name], split=split, n=n)
            for split, count in (("train", 5), ("heldout", 2)) for name in SCREENS for n in range(count)
        ] + [
            snapshot(name, pkg, xml, split=split, n=n)
            for split, count in (("train", 3), ("heldout", 2)) for n in range(count) for name, pkg, xml in (
                ("search_results", VIDEO, RESULTS[split]), ("settings_home", SETTINGS, SETTINGS_HOME))])
        train, val = self.build(real_trees_paths=[path])
        self.check(train, val)
        self.assertEqual((1500, 150), (len(train), len(val)))
        for rows, prefix in ((train, "train_"), (val, "heldout_")):
            real = [r for r in rows if r["meta"].get("derived")]
            self.assertTrue(real)
            self.assertTrue(all(r["meta"]["episode_id"].startswith(prefix) for r in real))
            self.assertLessEqual({"real_content_open_result", "real_settings_os_version"}, {r["meta"]["scenario"] for r in real})

    def test_gates_catch_home_back_and_token_budget(self):
        train, val = self.build()
        bad = json.loads(json.dumps(next(r for r in train if r["meta"]["scenario"] == "zh_home_no_back")))
        bad["messages"][2]["content"], bad["meta"]["action_type"] = '{"action":"back"}', "back"
        audit = bd.verify_gates([*train, bad], val, min_train=1, expected_val=150, max_prompt_tokens=100)
        self.assertTrue(any("home_back_labels=1" in e for e in audit["errors"]))
        self.assertTrue(any("> 100" in e for e in audit["errors"]))

    def test_v2_defaults_are_unchanged(self):
        """Digest of the output before v3 existed."""
        rows = bd.build_datasets(train_parquet=None, val_parquet=None, train_size=300, val_size=100)
        digest = hashlib.sha256(json.dumps(list(rows), ensure_ascii=False).encode()).hexdigest()
        self.assertEqual("662a5fce74f21f5b", digest[:16])

    def test_cli_manifest_records_the_mode(self):
        paths = {k: self.tmp / f"{k}.json" for k in ("train-out", "val-out", "manifest-out")}
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), \
                unittest.mock.patch.object(bd, "extract_disjoint_android_control_splits", return_value=([], [])):
            bd.main([*(str(v) for k, p in paths.items() for v in (f"--{k}", p)), "--train-size", "4000", "--val-size", "300",
                     "--prompt-mode", "compact", "--history-vocab", "v3", "--max-prompt-tokens", "400",
                     "--train-parquet", str(self.tmp / "none"), "--val-parquet", str(self.tmp / "none")])
        manifest = json.loads(paths["manifest-out"].read_text(encoding="utf-8"))
        self.assertEqual(("compact", "v3"), (manifest["prompt_mode"], manifest["history_vocab"]))
        self.assertEqual(hashlib.sha256(pf.PLANNER_SYSTEM_PROMPT_COMPACT.encode()).hexdigest(),
                         manifest["system_prompt_sha256"])


class EvaluatorTest(TempCase):
    def test_home_false_back_rate(self):
        def rec(gold, pred, home):
            return {**self.record(gold, pred), "home_screen": home}
        got = ev.compute_metrics([rec("click", "back", True), rec("swipe_up", "swipe_up", True),
                                  rec("click", "back", False), rec("back", "back", True)])
        self.assertEqual((1, 2, 0.5), tuple(got[f"home_false_back_{k}"] for k in ("count", "denom", "rate")))
        self.assertIsNone(ev.compute_metrics([rec("click", "back", False)])["home_false_back_rate"])

    def record(self, gold, pred, **extra):
        import test_eval_planner as te
        def act(name):
            return te.click(0) if name == "click" else {"action": name}
        return te.rec(act(gold), act(pred), **extra)

    def test_dry_run_and_rescore(self):
        train, val = bd.build_datasets(train_parquet=None, val_parquet=None, train_size=600, val_size=100, **V3)
        tr, va, out = self.write(train, "tr.jsonl"), self.write(val, "va.jsonl"), self.tmp / "out.json"
        for mode in ("compact", "auto"):
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(0, ev.main(["--dry-run", "--prompt-mode", mode, "--train-jsonl", str(tr),
                                             "--eval-jsonl", str(va), "--out", str(out)]))
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual((mode, ["compact"]), (report["prompt_mode"], report["dataset_prompt_modes"]))
            self.assertNotIn("WARNING", err.getvalue())

        # Predictions saved before `home_screen` existed get it from the eval rows.
        homes = [i for i, r in enumerate(val, 1) if ev.is_home_sample(r)]
        preds = [self.record(action(val[i - 1])["action"], "back", sample_id=ev._sample_id("clean", i, val[i - 1]))
                 for i in homes[:3]]
        got = ev.rescore_predictions(preds, val)
        self.assertEqual(1.0, got["model"]["overall"]["home_false_back_rate"])


if __name__ == "__main__":
    unittest.main()
