"""Session B regressions, P0-1 to P1-5. See SESSION_B_REPORT.md. No phone, no adb, no model."""

import json
import time
import unittest
from unittest import mock

import a11y_bridge
import a11y_executor as ex
import a11y_runtime
from scripts import exp_a11y_tree_planner as pf
import ui_tree
from a11y_identity import RelocateError, resolve_main_scroll
from a11y_sanitize import (
    pii_hits, redact_text, review_sanitized, safe_log_record, sanitize_record, sanitize_xml,
)
from tests.test_runtime_adapter_integration import (
    APP, HOME, LAUNCHER, RESULTS, W, H, AdapterCase, FakeBridge, button, field, node, screen,
)

ACCOUNT = "1234567890"
QUERY = "端侧大模型"


def box(*children, cls="LinearLayout", **kw):
    return node(cls=cls, children="".join(children), **kw)


def tree(xml):
    return ui_tree.parse(xml)


# --------------------------------------------------------------------------- P0-1

class SanitizerContext(unittest.TestCase):
    def assert_redacted(self, xml, secret, placeholder):
        self.assertIn("unsanitized_raw_xml:" + placeholder.strip("[]"), review_sanitized({"raw_xml": xml}))
        clean = sanitize_xml(xml)
        self.assertNotIn(secret, clean)
        self.assertIn(placeholder, clean)
        self.assertEqual([], review_sanitized({"raw_xml": clean}))
        self.assertEqual(clean, sanitize_xml(clean))

    def assert_untouched(self, xml):
        self.assertEqual([], review_sanitized({"raw_xml": xml}))
        labels = [n.labels() for n in tree(xml)]
        self.assertEqual(labels, [n.labels() for n in tree(sanitize_xml(xml))])

    def test_account_id_in_xml(self):
        number = node(ACCOUNT)
        for name, xml in {
            "sibling": box(node("测试机账号"), number),
            "sibling after": box(number, node("云服务、会员")),
            "ID sibling": box(node("ID"), number),
            "parent description": box(number, desc="账号与云服务"),
            "own description": node(ACCOUNT, desc="会员"),
            "number in the description": box(node("帐号"), node(desc=ACCOUNT)),
            "each in its own wrapper": box(box(node("账号")), box(box(number))),
            "nickname beside it, meaning in the next row": box(box(node("某某"), number), box(node("云服务"))),
            "resource-id only": box(node("某某"), node(ACCOUNT, rid="com.x:id/account_no")),
        }.items():
            with self.subTest(name):
                self.assert_redacted(screen(xml), ACCOUNT, "[account_id]")

    def test_account_id_length_limits(self):
        for digits in ("1234567", "123456789012345"):
            with self.subTest(digits):
                self.assert_redacted(screen(box(node("账号"), node(digits))), digits, "[account_id]")
        self.assert_untouched(screen(box(node("账号"), node("123456"))))

    def test_account_id_in_the_same_string(self):
        for text in ("ID: 1234567890", "UID 1234567890", "1234567890 | 云服务", "会员号 1234567890"):
            with self.subTest(text):
                self.assertIn("account_id", pii_hits(text))
                self.assertNotIn(ACCOUNT, redact_text(text))
                self.assertEqual([], pii_hits(redact_text(text)))

    def test_account_id_in_json(self):
        label = {"text": "云服务", "class": "TextView"}
        number = {"text": ACCOUNT, "class": "TextView"}
        plain = {"text": "蓝牙", "class": "TextView"}
        for name, row in {
            "flat list": {"nodes": [plain, label, number]},
            "children": {"nodes": [{"class": "Box", "children": [label, plain, plain, plain, plain, number]}]},
            "parent": {"nodes": [{"class": "Box", "content-desc": "会员", "children": [number]}]},
            "content_desc key": {"nodes": [label, {"content_desc": ACCOUNT, "class": "View"}]},
            "dicts without node markers": {"items": [{"text": "账号"}, {"text": ACCOUNT}]},
            "plain strings": {"page_texts": ["账号", ACCOUNT]},
        }.items():
            with self.subTest(name):
                self.assertIn("unsanitized_node:account_id", review_sanitized(row))
                before = json.dumps(row)
                clean = sanitize_record(row)
                self.assertNotIn(ACCOUNT, json.dumps(clean))
                self.assertIn("[account_id]", json.dumps(clean))
                self.assertEqual(before, json.dumps(row))  # the input is not modified
                self.assertNotIn(ACCOUNT, json.dumps(safe_log_record(row)))

    def test_far_away_label_in_a_flat_list_is_not_context(self):
        row = {"nodes": [{"text": t, "class": "TextView"} for t in ("账号", "甲", "乙", "丙", "丁", ACCOUNT)]}
        self.assertEqual([], review_sanitized(row))

    def test_placeholder_is_not_account_context(self):
        row = {"nodes": [{"text": t, "class": "TextView"} for t in ("[account_id]", "[id]", ACCOUNT)]}
        self.assertEqual([], review_sanitized(row))

    def test_ordinary_numbers_are_kept(self):
        self.assert_untouched(screen(box(
            node("账号"), node("3.0.310.0"), node("OS 3.0.310.0.WNCCNXM"), node("85%"), node("12:30"),
            node("2026-12-30 08:15"), node("收藏3341"), node("3341"), node("1.2万"), node("会员 1234567人"),
        )))
        self.assert_untouched(screen(box(node("播放"), node("12345678"))))

    def test_weather_location_in_one_string(self):
        for text in ("海淀区, 多云", "某某市，晴", "北京市海淀区 23° 多云", "呼和浩特市 今天 小雨转晴",
                     "晴 23° 海淀区", "海淀区天气", "盐城市，阴", "杨浦区 -3℃"):
            with self.subTest(text):
                self.assertIn("location", pii_hits(text))
                clean = redact_text(text)
                self.assertIn("[location]", clean)
                self.assertNotRegex(clean, "[市区县]")
                self.assertEqual([], pii_hits(clean))
                self.assert_redacted(screen(node(desc=text)), text, "[location]")

    def test_weather_location_split_over_nodes(self):
        widget = screen(box(node("海淀区"), node("23°"), node("多云"), node("空气良")))
        self.assert_redacted(widget, "海淀区", "[location]")
        self.assertIn("多云", sanitize_xml(widget))
        self.assert_redacted(screen(box(box(node("某某县")), box(node("晴")))), "某某县", "[location]")
        row = {"nodes": [{"text": t, "class": "TextView"} for t in ("朝阳区", "晴", "23°")]}
        self.assertEqual(["unsanitized_node:location"], review_sanitized(row))
        self.assertNotIn("朝阳区", json.dumps(sanitize_record(row), ensure_ascii=False))

    def test_words_that_only_look_like_places(self):
        for text in ("评论区, 晴天壁纸", "热门城市 天气", "超市 小雨伞", "社区", "夜市美食", "海淀区", "多云转晴 23°"):
            with self.subTest(text):
                self.assertEqual([], pii_hits(text))
                self.assertEqual(text, redact_text(text))
        self.assert_untouched(screen(box(node("海淀区"), node("租房"))))

    def test_long_text_stays_fast(self):
        t0 = time.perf_counter()
        redact_text("市区县" * 2000)
        self.assertLess(time.perf_counter() - t0, 2)


# --------------------------------------------------------------------------- P0-2

class RelaunchWait(AdapterCase):
    def relaunch(self, frames, **kw):
        """Start on an app that is not allowed; the relaunch then shows `frames`, one per dump."""
        self.start(screen(button("下载", pkg=HOME + ".store")), allowed_packages=(HOME,), **kw)
        self.adapter._used_rungs.add("back")
        left = []

        def launch(pkg):
            left.extend(frames)
            return True
        self.adapter._launch = launch
        self.dumps = 0

        def dump(**_):
            self.dumps += 1
            if left:
                self.phone.xml = left.pop(0)
            return self.phone.xml
        self._patch(a11y_bridge, "dump_xml", dump)
        return self.adapter.prepare_step(tree(self.phone.xml))

    def test_waits_past_the_allowed_launcher(self):
        prep = self.relaunch([LAUNCHER, "", LAUNCHER, RESULTS])
        self.assertFalse(prep["stop"])
        self.assertEqual(APP, ui_tree.foreground_package(prep["nodes"]))
        self.assertTrue(self.adapter.events[-1]["recovered"])

    def test_target_loading_screen_is_not_ready(self):
        prep = self.relaunch([LAUNCHER, screen(node("加载中")), RESULTS])
        self.assertIn("端侧推理教程", [n.attr["text"] for n in prep["nodes"]])

    def test_timeout_is_not_a_recovery(self):
        prep = self.relaunch([LAUNCHER] * 50)
        self.assertTrue(prep["stop"])
        self.assertEqual([], prep["nodes"])
        self.assertIs(False, self.adapter.events[-2]["recovered"])
        self.assertLess(self.dumps, 15)

    def test_wait_ready_without_expected_pkg_accepts_any_allowed_app(self):
        self.start(LAUNCHER, allowed_packages=(HOME,))
        self.assertEqual(HOME, ui_tree.foreground_package(self.adapter._wait_ready(tree(LAUNCHER))))
        self.phone.xml = RESULTS
        nodes = self.adapter._wait_ready(tree(LAUNCHER), expected_pkg=APP)
        self.assertEqual(APP, ui_tree.foreground_package(nodes))


# --------------------------------------------------------------------------- P0-3

def pager(bounds, desc="", cls="androidx.viewpager.widget.ViewPager", children=""):
    x1, y1, x2, y2 = bounds
    return node(x=x1, y=y1, w=x2 - x1, h=y2 - y1, desc=desc, scrollable=True, children=children).replace(
        "android.widget.TextView", cls, 1)


FULL, MAIN, TABS = (0, 0, 1080, 2356), (0, 121, 1080, 2221), (138, 121, 937, 242)
RECYCLER = "androidx.recyclerview.widget.RecyclerView"
TAB_BAR = pager(TABS, cls="android.widget.HorizontalScrollView")
FEED = screen(pager(FULL, children=pager(FULL, children=TAB_BAR + pager(MAIN, desc="视频", children=node("标题", y=1900)))))
COLD = screen(pager(FULL, children=pager(FULL, children=TAB_BAR)))


def photo_post(title="水族馆", photo=1, photos_cls="androidx.viewpager.widget.ViewPager"):
    """A feed post whose photo carousel has the same bounds as the feed around it."""
    marks = "".join(button(f"图片{i}", x=40 * i, y=2171 - photo, w=36, h=50, selected=i == photo) for i in (1, 2, 3))
    photos = pager(MAIN, desc="photos", cls=photos_cls, children=node(title, y=1900))
    return screen(pager(FULL, children=TAB_BAR + pager(MAIN, desc="feed", children=photos)), button("搜索", y=121), marks)


class PhotoPostScroll(AdapterCase):
    """Step B: 19 of 31 feed swipes turned the photos of one post and were logged as `changed`."""

    def on_post(self, last_photo=3, **kw):
        self.start(photo_post(**kw))
        self.photo = 1

        def effect(*_):
            if self.phone.scrolled_desc == "feed":
                return photo_post("下一条视频")
            self.photo = min(self.photo + 1, last_photo)
            return photo_post(photo=self.photo, **kw)
        self.phone.effects["scroll"] = effect

    def swipe(self):
        result = self.do({"action": "swipe_up"})
        return self.phone.scrolled_desc, result["planner_state"], result["verified"]

    def test_second_swipe_moves_the_feed(self):
        self.on_post()
        self.assertEqual(("photos", "unchanged", False), self.swipe())
        self.assertEqual(1, self.adapter._failures)
        self.assertEqual(("feed", None, True), self.swipe())
        self.assertEqual(0, self.adapter._failures)
        # The next page starts from the innermost container again.
        self.assertEqual("photos", self.swipe()[0])

    def test_rejected_at_the_last_photo_also_steps_outward(self):
        self.on_post()
        self.phone.replies["scroll"] = [{"error": "action_rejected"}]
        self.assertEqual("action_rejected", self.do({"action": "swipe_up"})["error"])
        self.assertEqual(("feed", None, True), self.swipe())

    def test_containers_alternate_when_neither_moves(self):
        self.on_post()
        self.phone.effects["scroll"] = None
        self.assertEqual(["photos", "feed", "photos"], [self.swipe()[0] for _ in range(3)])

    def test_turning_photos_does_not_close_a_replan(self):
        self.on_post()
        self.adapter._failures = self.adapter.failure_limit
        self.swipe()
        self.assertIsNone(self.adapter.events[-1]["recovered"])
        self.swipe()
        self.assertIs(True, self.adapter.events[-1]["recovered"])

    def test_progress_elsewhere_forgets_the_page(self):
        self.on_post()
        self.swipe()
        self.phone.effects["click"] = RESULTS
        self.click("搜索")
        self.phone.xml = photo_post("另一条")
        self.assertEqual("photos", self.swipe()[0])

    def test_lost_reply_does_not_step_outward(self):
        self.on_post()
        self.phone.replies["scroll"] = [{"error": "timed out"}]
        self.do({"action": "swipe_up"})
        self.assertEqual("photos", self.swipe()[0])

    def test_end_of_a_list_never_reaches_the_tab_pager(self):
        box = (0, 377, 1080, 2400)
        self.start(screen(pager(box, desc="tabs", children=pager(box, desc="list", cls=RECYCLER, children=node("标题", y=900)))))
        for _ in range(3):
            self.assertEqual(("list", "unchanged", False), self.swipe())

    def test_older_service_scrolls_nothing_when_asked_outward(self):
        self.on_post()
        self.swipe()
        self.phone.knows_innermost = False
        result = self.do({"action": "swipe_up"})
        self.assertEqual(("ambiguous_target", 2), (result["error"], self.photo))

    def test_history_and_log_say_unchanged(self):
        self.on_post()
        report = self.loop(*['{"action":"swipe_up"}'] * 2)
        self.assertEqual(["unchanged", "changed"], [s["state_diff"] for s in report["steps"]])
        self.assertEqual("no_ui_change", report["steps"][0]["root_cause"])
        self.assertTrue(report["steps"][0]["ui_changed"])  # the raw comparison is still logged
        self.assertIn("1:swipe_up->unchanged", self.chat.call_args.kwargs["messages"][1]["content"])


class MainScroll(AdapterCase):
    def resolve(self, xml, **kw):
        return resolve_main_scroll(tree(xml), APP, **{"screen": (W, H), **kw}).bounds

    def refused(self, xml, **kw):
        with self.assertRaises(RelocateError) as caught:
            self.resolve(xml, **kw)
        return caught.exception.reason

    def test_feed_picks_the_vertical_pager(self):
        self.assertEqual(MAIN, self.resolve(FEED))
        self.assertEqual(MAIN, self.resolve(FEED, screen=None))
        self.start(FEED)
        self.do({"action": "swipe_up"})
        self.assertEqual([("scroll", MAIN)], self.phone.calls)

    def swipe(self, xml):
        self.start(xml.replace("</hierarchy>", node("标题") + "</hierarchy>"))
        return self.do({"action": "swipe_up"})

    def target(self, xml):
        found = resolve_main_scroll(tree(xml), APP, screen=(W, H))
        return found.attr["class"].rpartition(".")[2], found.attr["content-desc"]

    def test_nested_twin_pagers_use_the_inner_one(self):
        cold = screen(pager(FULL, desc="outer", children=pager(FULL, desc="inner", children=TAB_BAR)))
        self.assertEqual(("ViewPager", "inner"), self.target(cold))
        self.assertTrue(self.swipe(COLD)["ok"])
        self.assertEqual([("scroll", FULL)], self.phone.calls)

    def test_list_inside_a_same_size_pager(self):
        """Results pages: 29 of the 34 captures that used to fail."""
        box = (0, 377, 1080, 2400)
        rows = pager(box, desc="list", cls=RECYCLER, children=node("标题", y=900))
        inner = pager(box, children=rows)
        for name, xml in {
            "pager": screen(inner), "extra pager": screen(pager(box, children=inner)),
            "extra ScrollView": screen(pager(box, cls="android.widget.ScrollView", children=inner)),
            "larger outer pager": screen(pager((0, 0, 1080, 2400), children=inner)),
            "plain view between": screen(pager(box, children=node(y=377, h=2023, children=rows))),
        }.items():
            with self.subTest(name):
                self.assertEqual(("RecyclerView", "list"), self.target(xml))
                self.assertTrue(self.swipe(xml)["ok"])
                self.assertEqual("RecyclerView", self.phone.scrolled)

    def test_older_service_refuses_instead_of_guessing(self):
        box = (0, 377, 1080, 2400)
        self.start(screen(pager(box, children=pager(box, cls=RECYCLER, children=node("标题", y=900)))))
        self.phone.knows_innermost = False
        self.assertEqual("ambiguous_target", self.do({"action": "swipe_up"})["error"])

    def test_dropdowns_are_never_the_main_scroll(self):
        main = pager((0, 430, 1080, 2400), desc="list", cls=RECYCLER)
        drops = [pager((x, 300, x + 89, 396), cls="android.widget.Spinner") for x in (100, 500)]
        for size in ((W, H), None):
            with self.subTest(size):
                self.assertEqual((0, 430, 1080, 2400), self.resolve(screen(main, *drops), screen=size))
        self.assertEqual("target_missing", self.refused(screen(*drops)))

    def test_same_bounds_without_nesting_stay_ambiguous(self):
        xml = screen(pager(MAIN), pager(MAIN, cls=RECYCLER))
        self.assertEqual("ambiguous_target", self.refused(xml))
        self.assertEqual("ambiguous_target", self.swipe(xml)["error"])
        self.assertEqual([], self.phone.calls)

    def test_bridge_sends_innermost_only_when_needed(self):
        with mock.patch.object(a11y_bridge, "request", return_value=({"ok": True}, b"")) as request:
            a11y_bridge.scroll(APP, bounds=MAIN)
            self.assertNotIn("innermost", request.call_args.kwargs)
            a11y_bridge.scroll(APP, bounds=MAIN, innermost=True)
            self.assertEqual(1, request.call_args.kwargs["innermost"])

    def test_bridge_sends_outward_alone(self):
        """An older service ignores it and refuses, where `innermost` would turn the photo again."""
        with mock.patch.object(a11y_bridge, "request", return_value=({"ok": True}, b"")) as request:
            a11y_bridge.scroll(APP, bounds=MAIN, innermost=True, outward=True)
            self.assertEqual(1, request.call_args.kwargs["outward"])
            self.assertNotIn("innermost", request.call_args.kwargs)

    def test_strips_of_any_class_are_skipped(self):
        recycler = "androidx.recyclerview.widget.RecyclerView"
        main = pager(MAIN, cls=recycler)
        for strip in ((0, 300, 1080, 700), (0, 300, 400, 800)):  # flatter than w/2; under H/4
            with self.subTest(strip):
                self.assertEqual(MAIN, self.resolve(screen(main, pager(strip, cls=recycler))))

    def test_only_strips_means_no_scroll(self):
        self.assertEqual("target_missing", self.refused(screen(TAB_BAR)))

    def test_explicit_target_is_not_filtered(self):
        self.assertEqual(TABS, self.resolve(FEED, bounds=TABS))
        labelled = screen(pager(MAIN), pager(TABS, desc="频道", cls="android.widget.HorizontalScrollView"))
        self.assertEqual(TABS, self.resolve(labelled, label="频道"))

    def test_landscape_list_is_still_the_main_scroll(self):
        self.assertEqual((0, 100, 2400, 1080), self.resolve(screen(pager((0, 100, 2400, 1080))), screen=(2400, 1080)))


# --------------------------------------------------------------------------- P0-4

def edit(text=QUERY, **kw):
    return field(text, **{"y": 132, "h": 110, "x": 121, "w": 661, "focused": True, **kw})


def suggestion(label=QUERY, y=253, **kw):
    return node(y=y, h=121, cls="ViewGroup", clickable=True, children=node(label, y=y + 20, h=60, x=60, w=400), **kw)


PASSIVE_SEARCH = node("搜索", y=132, h=110, x=800, w=200)
SUGGEST = screen(edit(), PASSIVE_SEARCH, suggestion(), suggestion(QUERY + "部署", y=374))


class PhoneLikeBridge(FakeBridge):
    """click() follows ActionIdentity.uniqueClick, so ambiguity is judged on the phone side too."""

    def __init__(self, xml, old_apk=False):
        super().__init__(xml)
        self.old_apk = old_apk
        self.flags = []

    def click(self, package, label, bounds, *, non_editable=False, **_):
        self.flags.append(non_editable)

        def error():
            hits = [n for n in tree(self.xml)
                    if n.flag("clickable") and label in n.labels()
                    and not (non_editable and not self.old_apk and n.flag("editable"))]
            if len(hits) != 1:
                return "ambiguous_target" if hits else "target_missing"
            return None if hits[0].bounds == tuple(bounds) else "stale_control"
        return self._run("click", tuple(bounds), error=error)

    def ime_enter(self, package, label, bounds, **_):
        return self._run("ime_enter")  # accepted, no effect: what App A does


class NonEditableClick(AdapterCase):
    def start(self, xml, old_apk=False, **kw):
        super().start(xml, **kw)
        self.phone = PhoneLikeBridge(xml, old_apk)
        for name in ("dump_xml", "click", "focus", "set_text", "scroll", "back", "ime_enter"):
            self._patch(a11y_bridge, name, getattr(self.phone, name))
        self.phone.effects["click"] = RESULTS

    def pick(self, xml, cls, label=QUERY):
        nodes = tree(xml)
        return next(n for n in nodes if n.attr["class"].endswith(cls) and label in n.labels()), nodes

    def choose(self, cls):
        """The planner's click on the first element of class `cls` holding the query."""
        plan = self.plan({"action": "back"})
        idx = next(e.idx for e in plan[1] if e.node.attr["class"].endswith(cls) and QUERY in e.primary_label)
        return self.run_plan(({"action": "click", "id": idx}, *plan[1:]))

    def test_resolver_flags_the_row_and_not_the_field(self):
        row, nodes = self.pick(SUGGEST, "ViewGroup")
        self.assertEqual((APP, QUERY, row.bounds, True), ex.resolve_click_args(row, nodes, W, H, expected_pkg=APP))
        self.assertEqual((APP, QUERY, row.bounds), ex.resolve_click_for_node(row, nodes, W, H))
        box_, nodes = self.pick(screen(edit()), "EditText")
        self.assertIs(False, ex.resolve_click_args(box_, nodes, W, H)[3])

    def test_field_sharing_its_label_stays_ambiguous(self):
        box_, nodes = self.pick(screen(edit(hint=""), suggestion()), "EditText")
        with self.assertRaises(ex.A11yActionRejected) as caught:
            ex.resolve_click_args(box_, nodes, W, H)
        self.assertEqual("ambiguous_target", caught.exception.reason)

    def test_suggestion_row_is_clicked_directly(self):
        self.start(SUGGEST)
        result = self.choose("ViewGroup")
        self.assertTrue(result["ok"], result)
        self.assertEqual([("click", (0, 253, 1080, 374))], self.phone.calls)
        self.assertEqual([True], self.phone.flags)

    def test_click_on_the_field_uses_the_matching_row_before_ime_enter(self):
        self.start(SUGGEST)
        self.assertTrue(self.choose("EditText")["ok"])
        self.assertEqual([("click", (0, 253, 1080, 374))], self.phone.calls)

    def test_field_without_a_unique_plain_row_still_uses_ime_enter(self):
        for name, rows in {
            "no row": [suggestion(QUERY + "部署")],
            "two rows": [suggestion(), suggestion(y=374)],
            "result card": [node(y=253, h=400, cls="ViewGroup", clickable=True,
                                 children=node(QUERY, y=260) + node("作者甲", y=400))],
        }.items():
            with self.subTest(name):
                self.start(screen(edit(), PASSIVE_SEARCH, *rows))
                self.choose("EditText")
                self.assertEqual([("ime_enter",)], self.phone.calls)

    def test_blocked_word_is_not_clicked_as_a_suggestion(self):
        self.start(screen(edit("关注"), PASSIVE_SEARCH, suggestion("关注")))
        plan = self.plan({"action": "back"})
        idx = next(e.idx for e in plan[1] if e.editable)
        self.run_plan(({"action": "click", "id": idx}, *plan[1:]))
        self.assertEqual([], self.phone.sent("click"))

    def test_two_rows_or_buttons_fail_closed(self):
        self.start(screen(edit(), PASSIVE_SEARCH, suggestion(), suggestion(y=374)))
        self.assertEqual("ambiguous_target", self.choose("ViewGroup")["error"])
        self.assertEqual([], self.phone.calls)
        nodes = tree(screen(button("时钟", y=300), button("时钟", y=500)))
        result = a11y_runtime.execute_click(nodes[0], nodes, W, H, expected_pkg=APP, dump_fn=lambda: RESULTS)
        self.assertEqual("ambiguous_target", result["error"])
        self.assertEqual([], self.phone.calls)

    def test_second_row_appearing_at_dispatch_is_refused_by_the_phone(self):
        self.start(SUGGEST)
        row, nodes = self.pick(SUGGEST, "ViewGroup")
        self.phone.xml = screen(edit(), suggestion(), suggestion(y=374))
        result = a11y_runtime.execute_click(row, nodes, W, H, expected_pkg=APP, dump_fn=self.phone.dump_xml)
        self.assertEqual("ambiguous_target", result["error"])
        self.assertEqual(1, len(self.phone.calls))

    def test_stale_row_is_relocated_once_and_the_flag_is_kept(self):
        self.start(SUGGEST)
        row, nodes = self.pick(SUGGEST, "ViewGroup")
        self.phone.xml = screen(edit(), suggestion(y=600))
        result = a11y_runtime.execute_click(row, nodes, W, H, expected_pkg=APP, dump_fn=self.phone.dump_xml)
        self.assertTrue(result["performed"], result)
        self.assertEqual([("click", (0, 253, 1080, 374)), ("click", (0, 600, 1080, 721))], self.phone.calls)
        self.assertEqual([True, True], self.phone.flags)

    def test_stale_bounds_are_reported(self):
        self.start(SUGGEST)
        self.assertEqual("stale_control", a11y_bridge.click(APP, QUERY, (1, 1, 2, 2), non_editable=True)["error"])

    def test_old_apk_fails_closed_without_a_second_action(self):
        self.start(SUGGEST, old_apk=True)
        self.assertEqual("ambiguous_target", self.choose("ViewGroup")["error"])
        self.assertEqual(1, len(self.phone.calls))

    def test_lost_reply_is_not_repeated_through_the_field(self):
        self.start(SUGGEST)
        self.phone.replies["click"] = [{"error": "timed out"}]
        self.assertEqual("outcome_unknown", self.choose("ViewGroup")["error"])
        self.assertEqual("outcome_unknown", self.choose("EditText")["error"])
        self.assertEqual(1, len(self.phone.calls))

    def test_wire_format(self):
        with mock.patch.object(a11y_bridge, "request", return_value=({"ok": True, "performed": True}, b"")) as req:
            a11y_bridge.click(APP, QUERY, (0, 0, 1, 1), non_editable=True)
            self.assertEqual(1, req.call_args.kwargs["non_editable"])
            a11y_bridge.click(APP, QUERY, (0, 0, 1, 1))
            self.assertNotIn("non_editable", req.call_args.kwargs)

    def test_point_tap_passes_the_flag(self):
        self.start(SUGGEST)
        session = ex.A11ySession(W, H)
        session.read_nodes()
        session.tap_xy(540, 313)
        self.assertEqual([True], self.phone.flags)


# --------------------------------------------------------------------------- P1-5

ICONS = ("相机", "相册", "时钟", "日历", "天气", "应用商店", "主题", "音乐", "视频", "计算器", "便签", "设置")


def home_screen():
    weather = "".join(node(t, y=250 + 60 * i, h=50, x=60, w=500, pkg=HOME) for i, t in enumerate(
        ("23°", "多云转晴 今日最高气温二十六度", "空气良", "12月30日 周三", "降水概率百分之十")))
    icons = "".join(
        button(t, y=900 + 260 * (i // 4), h=220, x=30 + 260 * (i % 4), w=220, pkg=HOME) for i, t in enumerate(ICONS))
    dock = "".join(button(t, y=2130, h=220, x=30 + 260 * i, w=220, pkg=HOME)
                   for i, t in enumerate(("电话", "短信", "浏览器", "示例视频")))
    return screen(node(cls="ScrollView", y=0, h=2100, scrollable=True, pkg=HOME, children=weather + icons), dock)


def feed_screen():
    tabs = "".join(button(t, desc=t + "，按钮", y=121, h=121, x=138 + 130 * i, w=120)
                   for i, t in enumerate(("经验", "同城", "推荐")))
    side = "".join(button(t, y=1200 + 170 * i, h=150, x=930, w=150) for i, t in enumerate(
        ("未选中，喜欢1.2万，按钮", "评论33，按钮", "未选中，收藏3341，按钮", "分享，按钮")))
    lower = "".join(button(t, y=1900 + 70 * i, h=60, w=600) for i, t in enumerate(("相关搜索", "合集第三集")))
    nav = "".join(button(t, desc=t + "，按钮", y=2221, h=135, x=216 * i, w=216)
                  for i, t in enumerate(("首页", "朋友", "消息", "我")))
    return screen(tabs, side, node("端侧推理教程", y=1700, w=800), lower, nav)


CAPTION = "端侧推理教程第三集"
BOOKMARK = "未选中，收藏1127"
TAB_NAMES = ("热点", "直播", "团购", "经验", "同城", "关注", "推荐")
NAV = ("首页", "朋友", "拍摄", "消息", "我")


def tab_strip(names, selected="", **kw):
    tabs = "".join(button("", desc=t, y=121, h=121, x=138 + 114 * i, w=114, selected=t == selected)
                   for i, t in enumerate(names))
    return node(cls="HorizontalScrollView", y=121, h=121, x=138, w=799, scrollable=True, children=tabs, **kw)


def rail(desc, y, *inner):
    """Clickable action whose icon or counter children are clickable as well."""
    children = "".join(button(t, y=y + 90 + 5 * i, h=50, x=940, w=120) for i, t in enumerate(inner))
    return node(desc=desc + "，按钮", y=y, h=150, x=930, w=150, cls="LinearLayout", clickable=True, children=children)


def real_feed():
    """35 nodes, shaped like the captured App A feed in FEED_PRUNING_REPORT.md."""
    page = "".join((
        node(desc="暂停，按钮", y=121, h=2100, cls="FrameLayout", clickable=True),
        button("", desc="作者甲头像", y=880, h=140, x=940, w=130),
        rail("未点赞，喜欢1.4万", 1050, "1.4万"),
        rail("评论881", 1220, "评论881", "881"),
        rail("未选中，收藏1127", 1390, "1127"),
        rail("分享1780", 1560, "1780"),
        button("", desc="音乐唱片", y=1740, h=130, x=940, w=130),
        node("作者甲", y=1880, h=60, w=300),
        node("3天前", y=1880, h=60, x=320, w=200),
        node("作品含AI生成内容", y=1820, h=50, w=600),
        button(CAPTION, y=1950, h=200, w=880),
        node(desc="播放进度", y=2218, h=3, x=33, w=1014, cls="SeekBar", clickable=True),
    ))
    top = (button("", desc="侧边栏，按钮", y=121, h=121, w=138) + tab_strip(TAB_NAMES, selected="推荐")
           + button("", desc="搜索，按钮", y=121, h=121, x=937, w=143))
    nav = "".join(button("", desc=t + "，按钮", y=2221, h=135, x=216 * i, w=216) for i, t in enumerate(NAV))
    return screen(pager(FULL, children=pager(FULL, children=pager(MAIN, desc="视频", children=page) + top) + nav))


class Pruning(unittest.TestCase):
    HISTORY = ["1:click(3:搜索)->changed", '2:type(1,"端侧大模型")->changed', "3:back->unchanged", "4:swipe_up->changed"]

    def labels(self, raw):
        xml = screen(node(raw[0], cls="Button", clickable=True, desc=raw[1] if len(raw) > 1 else ""))
        return pf.prune_ui_tree(tree(xml), W, H)[0].label

    COMPACT = "x" * 86  # stands in for the ~62-token v3 system prompt

    def prompt(self, xml, history=(), budget=500, system=pf.PLANNER_SYSTEM_PROMPT):
        elements = pf.prune_ui_tree(tree(xml), W, H)
        text, kept = pf.build_planner_prompt(
            "查看系统版本", HOME, history, elements, budget, system_prompt=system)
        self.assertLessEqual(pf.estimate_tokens(system + text), budget)
        return elements, kept, text

    def test_joined_labels(self):
        for raw, want in {
            ("经验，按钮", "经验"): "经验", ("经验", "经验，按钮"): "经验", ("经验", "经验"): "经验",
            ("搜索，按钮",): "搜索", ("搜索, 按钮",): "搜索", ("未选中，收藏25，按钮", "25"): "未选中，收藏25",
            ("按钮",): "按钮", ("单选按钮",): "单选按钮", ("12/12",): "12/12", ("蓝牙", "已开启"): "蓝牙/已开启",
        }.items():
            with self.subTest(raw):
                self.assertEqual(want, self.labels(raw))

    def test_cap_and_untouched_click_label(self):
        self.assertEqual("字" * 18, self.labels(("字" * 18,)))
        self.assertEqual("字" * 17 + "…", self.labels(("字" * 30,)))
        el = pf.prune_ui_tree(tree(screen(button("经验，按钮"))), W, H)[0]
        self.assertEqual(("经验", "经验，按钮"), (el.label, el.primary_label))  # the bridge needs the raw one

    def priority(self, y, h):
        return pf.prune_ui_tree(tree(screen(button("项", y=y, h=h))), W, H)[0].priority

    def test_bottom_navigation_threshold(self):
        self.assertEqual(0, self.priority(2221, 135))
        self.assertEqual(1, self.priority(1950, 150))   # between 0.78 and 0.88
        self.assertEqual(1, self.priority(1200, 1000))  # tall card reaching the bottom

    def test_every_control_outranks_every_text(self):
        rows = "".join(button(f"条目{i}", y=400 + 100 * i, h=90) for i in range(15))
        xml = screen(node("状态横幅", y=20, h=60), node("底部提示", y=2300, h=60), node("说明", y=390, h=8),
                     node(cls="RecyclerView", scrollable=True, y=400, h=1600, children=rows))
        elements = pf.prune_ui_tree(tree(xml), W, H)
        self.assertLess(max(e.priority for e in elements if e.interactive),
                        min(e.priority for e in elements if not e.interactive))
        self.assertTrue(all(e.clickable for e in pf.prune_ui_tree(tree(xml), W, H, max_nodes=15)))

    def test_home_keeps_settings(self):
        for name, args in {
            "v2 prompt, first step": (),
            "compact prompt, long history": (self.HISTORY, 400, self.COMPACT),
        }.items():
            with self.subTest(name):
                _, kept, _ = self.prompt(home_screen(), *args)
                self.assertEqual(set(), set(ICONS) - {e.label for e in kept})

    def test_home_banner_never_displaces_an_icon(self):
        # 16 icons do not fit the v2 budget after 4 steps. No text may take a slot an icon needed.
        elements, kept, _ = self.prompt(home_screen(), self.HISTORY)
        self.assertLess(len(kept), len(elements))
        self.assertTrue(all(e.clickable for e in kept))

    def test_feed_keeps_title_and_bookmark(self):
        for name, args in {
            "v2 prompt, first step": (),
            "compact prompt, long history": (self.HISTORY, 350, self.COMPACT),
        }.items():
            with self.subTest(name):
                elements, kept, text = self.prompt(feed_screen(), *args)
                self.assertLessEqual({"经验", "首页", "未选中，收藏3341", "端侧推理教程"}, {e.label for e in kept})
                self.assertNotIn("按钮", text)
        self.assertEqual({"经验", "同城", "推荐", "首页", "朋友", "消息", "我"},
                         {e.label for e in elements if e.priority == 0})

    def test_feed_keeps_bookmark_with_v2_prompt_and_long_history(self):
        _, kept, _ = self.prompt(feed_screen(), self.HISTORY)
        self.assertIn("未选中，收藏3341", {e.label for e in kept})

    def by_label(self, *nodes):
        return {e.label: e for e in pf.prune_ui_tree(tree(screen(*nodes)), W, H)}

    def test_real_feed_fits_every_budget(self):
        self.assertEqual(35, len(tree(real_feed())))
        for name, args in {
            "compact@350": ((), 350, self.COMPACT), "compact@400": ((), 400, self.COMPACT), "v2@500": (),
            "compact@400, long history": (self.HISTORY, 400, self.COMPACT),
        }.items():
            with self.subTest(name):
                _, kept, _ = self.prompt(real_feed(), *args)
                self.assertEqual(set(), {"搜索", BOOKMARK, CAPTION, *NAV} - {e.label for e in kept})

    def test_real_feed_limit_with_long_history(self):
        # Known limit: 4 history steps leave 13-14 lines here, and the bookmark is 15th in line
        # (11 navigation controls, then the rail from the top). Raise the budget if this matters.
        for args in ((self.HISTORY, 350, self.COMPACT), (self.HISTORY,)):
            _, kept, _ = self.prompt(real_feed(), *args)
            labels = {e.label for e in kept}
            self.assertLessEqual({"搜索", CAPTION, *NAV}, labels)
            self.assertNotIn(BOOKMARK, labels)

    def test_real_feed_priorities(self):
        elements = pf.prune_ui_tree(tree(real_feed()), W, H)
        labels = [e.label for e in elements]
        prio = {e.label: e.priority for e in elements}
        self.assertEqual(len(labels), len(set(labels)))
        self.assertEqual(set(), {"1.4万", "881", "1127", "1780"} & set(labels))
        self.assertEqual({"侧边栏", "搜索", "推荐", "热点", "直播", CAPTION, *NAV}, {k for k, p in prio.items() if p == 0})
        self.assertEqual({"团购", "经验", "同城", "关注", "暂停", "播放进度"}, {k for k, p in prio.items() if p == 2})
        self.assertEqual(1, prio[BOOKMARK])

    CHIPS = ("最新", "主题词", "推荐", "半年内", "未看过")
    CARDS = ("端侧大模型部署实录", "手机跑大模型实测", "本地推理速度对比", "量化方案选择")
    SEARCHED = ["1:click(8:搜索)->changed", '2:type(0,"端侧大模型")->changed', "3:click(1:端侧大模型)->changed",
                "4:swipe_up->changed", "5:swipe_up->changed"]

    def results_page(self, strip="RecyclerView", chip_y=390, chip_h=106):
        """The Session C results page: search bar, 6 tabs, a 132 px chip strip, then tall cards."""
        tabs = "".join(button(t, y=250, h=120, x=180 * i, w=170)
                       for i, t in enumerate(("综合", "视频", "用户", "商品", "直播", "音乐")))
        chips = "".join(button(t, y=chip_y, h=chip_h, x=210 * i, w=200) for i, t in enumerate(self.CHIPS))
        cards = "".join(
            node(y=520 + 960 * (i // 2), h=952, x=11 + 534 * (i % 2), w=524, cls="LinearLayout", clickable=True, children="".join((
                node(t, y=1200 + 960 * (i // 2), h=80, x=20 + 534 * (i % 2), w=400),
                button(f"作者{i}主页", y=1300 + 960 * (i // 2), h=60, x=20 + 534 * (i % 2), w=200),
                button(f"点赞{i}", y=1300 + 960 * (i // 2), h=60, x=300 + 534 * (i % 2), w=200))))
            for i, t in enumerate(self.CARDS))
        return screen(
            button("返回", y=121, h=110, w=110), edit("端侧大模型", focused=False), button("搜索", y=132, h=110, x=800, w=200), tabs,
            node(cls=strip, y=377, h=132, scrollable=True, children=chips),
            node(cls="RecyclerView", y=509, h=1891, scrollable=True, children=cards))

    def test_filter_chips_do_not_displace_result_cards(self):
        for budget in (350, 400):
            # Chips can also fill the strip, which puts their top just above the top bar's limit.
            for kw in ({}, {"chip_y": 377, "chip_h": 132}, {"strip": "HorizontalScrollView"}):
                with self.subTest(budget, **kw):
                    elements, kept, _ = self.prompt(self.results_page(**kw), self.SEARCHED, budget, self.COMPACT)
                    prio = {e.label: e.priority for e in elements}
                    self.assertEqual({2}, {prio[c] for c in self.CHIPS})
                    self.assertEqual({1}, {prio[c] for c in self.CARDS[:2]})
                    self.assertLessEqual({"端侧大模型", "搜索", *self.CARDS[:2]}, {e.label for e in kept})

    def test_buttons_inside_cards_are_not_navigation(self):
        # The second row's author and like buttons reach the bottom bar's area.
        elements = pf.prune_ui_tree(tree(self.results_page()), W, H)
        self.assertEqual({2}, {e.priority for e in elements if e.label in ("作者2主页", "点赞3")})

    def test_clickable_top_bar_inside_pager_keeps_search_at_p0(self):
        # Real VideoApp home feed wraps its 121 px top bar in a clickable LinearLayout inside an outer ViewPager.
        top_bar = node(
            cls="LinearLayout", y=0, h=242, w=1080, clickable=True,
            children=(
                button("", desc="侧边栏，按钮", y=121, h=121, w=138)
                + tab_strip(TAB_NAMES, selected="推荐")
                + button("", desc="搜索，按钮", y=121, h=121, x=937, w=143)
            ),
        )
        page = "".join(
            button(f"互动{i}", y=900 + 120 * i, h=100, x=930, w=140) for i in range(10)
        )
        xml = screen(pager(FULL, children=top_bar + pager(MAIN, desc="视频", children=page)))
        elements, kept, _ = self.prompt(xml, self.HISTORY, 400, self.COMPACT)
        prio = {e.label: e.priority for e in elements}
        self.assertEqual(0, prio["搜索"])
        self.assertEqual(0, prio["侧边栏"])
        self.assertIn("搜索", {e.label for e in kept})

    def test_only_thin_sideways_rows_are_strips(self):
        rows = "".join(button(f"条目{i}", y=600 + 10 * i, h=100, x=300 * i, w=280) for i in range(3))
        for name, want, kw in (("carousel of cards", 1, {"h": 420}), ("narrow box", 1, {"h": 200, "w": 180}),
                               ("not scrollable", 1, {"h": 132, "scrollable": False}), ("chips", 2, {"h": 132})):
            with self.subTest(name):
                got = self.by_label(node(cls="RecyclerView", children=rows, **{"y": 600, "scrollable": True, **kw}))
                self.assertEqual({want}, {e.priority for label, e in got.items() if label.startswith("条目")})

    def test_strip_in_the_bottom_bar_is_still_navigation(self):
        got = self.by_label(node(cls="RecyclerView", y=2221, h=135, scrollable=True, children=button("首页", y=2221, h=135, w=216)))
        self.assertEqual(0, got["首页"].priority)

    def test_distinct_nested_controls_are_kept(self):
        card = dict(y=500, h=400, cls="FrameLayout", clickable=True)
        for name, outer, inner, want in (
            ("other action", "端侧推理教程", button("收藏", y=700), "收藏"),
            ("word inside the outer label", "收藏1127", button("收藏", y=700), "收藏"),
            ("counter that is only part of a number", "收藏1127", button("112", y=700), "112"),
            ("counter with another unit", "喜欢1.4万", button("1.4", y=700), "1.4"),
            ("counter the outer label lacks", "端侧推理教程", button("33", y=700), "33"),
            ("switch in a row of the same name", "蓝牙", button("蓝牙", y=700, checkable=True), "蓝牙"),
            ("text field", "搜索", field("搜索", hint="", y=700), "搜索"),
        ):
            with self.subTest(name):
                elements = pf.prune_ui_tree(tree(screen(node(desc=outer, children=inner, **card))), W, H)
                self.assertEqual([outer, want], [e.label for e in elements])

    def test_nested_control_is_kept_when_the_outer_one_is_not_usable(self):
        inner = button("评论881", y=700)
        for name, outer in {
            "disabled": node(desc="评论881", y=500, h=400, clickable=True, children=inner).replace(
                'enabled="true"', 'enabled="false"', 1),
            "passive": node(desc="评论881", y=500, h=400, children=inner),
            "centre off screen": node(desc="评论881", y=600, h=4000, clickable=True, children=inner),
        }.items():
            with self.subTest(name):
                self.assertIn((700, True), [(e.bounds[1], e.clickable) for e in pf.prune_ui_tree(tree(screen(outer)), W, H)])
        overlay = node(desc="评论881", y=121, h=2100, clickable=True, children=inner)
        self.assertEqual([2, 1], [e.priority for e in pf.prune_ui_tree(tree(screen(overlay)), W, H)])

    def test_long_labels_are_compared_before_the_cap(self):
        inner = button("字" * 30 + "乙", y=700)
        outer = node(desc="字" * 30 + "甲", y=500, h=400, clickable=True, children=inner)
        self.assertEqual(2, len(pf.prune_ui_tree(tree(screen(outer)), W, H)))

    def test_slivers_are_not_navigation(self):
        for y in (150, 1200, 2218):
            with self.subTest(y):
                self.assertEqual(2, self.priority(y, 3))
        self.assertEqual((2, 0), (self.priority(2218, 23), self.priority(2218, 24)))

    def test_overlay_does_not_use_a_list_place(self):
        rows = "".join(button(f"条目{i}", y=500 + 200 * i, h=90) for i in range(7))
        page = node("暂停", y=121, h=2100, clickable=True) + rows
        items = self.by_label(node(cls="RecyclerView", scrollable=True, y=0, h=2356, children=page))
        self.assertEqual([2] + [1] * 6 + [2], [items[k].priority for k in ("暂停", *(f"条目{i}" for i in range(7)))])

    def test_tab_strip_overflow(self):
        def top(names, selected=""):
            return [k for k, e in self.by_label(tab_strip(names, selected)).items() if e.priority == 0]
        self.assertEqual(["热点", "直播", "推荐"], top(TAB_NAMES, "推荐"))
        self.assertEqual(["热点", "直播", "团购"], top(TAB_NAMES))
        self.assertEqual(["热点", "直播", "团购"], top(TAB_NAMES[:3]))
        plain = [button(t, y=121, h=121, x=130 * i, w=120) for i, t in enumerate(TAB_NAMES)]
        self.assertEqual({0}, {e.priority for e in self.by_label(*plain).values()})  # not a scroll strip


SEARCH_PAGE = screen(field(), button("扫一扫", y=300))


class DoneGroundingGuard(AdapterCase):
    def _video_screen(self, title, fav_desc):
        return screen(pager(
            MAIN, desc="视频",
            children=node(title, y=1800, w=800) + button("", desc=fav_desc, y=1400, x=930, w=140, h=140),
        ))

    def test_unrelated_bookmarked_feed_video_rejected(self):
        goal = "打开视频应用，搜索“端侧大模型”，点进第一条相关视频并收藏后结束"
        unsaved = self._video_screen("日常美妆穿搭教程", "未选中，收藏10，按钮")
        saved = self._video_screen("日常美妆穿搭教程", "已选中，收藏11，按钮")
        self.start(unsaved)
        self.phone.effects["click"] = saved
        self.assertTrue(self.click("未选中，收藏10")["verified"])
        ok, reason = self.adapter.verify_done({"goal": goal, "result": "已收藏端侧大模型相关视频"})
        self.assertFalse(ok)
        self.assertIn("missing_task_evidence", reason)

    def test_generic_ui_chrome_only_claim_rejected(self):
        saved = self._video_screen("日常美妆穿搭教程", "已选中，收藏11，按钮")
        ok, reason = pf.default_done_verifier({
            "goal": "收藏这条视频",
            "result": "已收藏相关视频",
            "pkg": APP,
            "elements": [],
            "raw_nodes": tree(saved),
        })
        self.assertFalse(ok)
        self.assertIn("missing_task_evidence", reason)

    def test_matching_bookmarked_video_accepted(self):
        goal = "打开视频应用，搜索“端侧大模型”，点进第一条相关视频并收藏后结束"
        unsaved = self._video_screen("手机部署端侧AI模型实测", "未选中，收藏10，按钮")
        saved = self._video_screen("手机部署端侧AI模型实测", "已选中，收藏11，按钮")
        self.start(unsaved)
        self.phone.effects["click"] = saved
        self.assertTrue(self.click("未选中，收藏10")["verified"])
        ok, reason = self.adapter.verify_done({"goal": goal, "result": "已收藏端侧大模型相关视频"})
        self.assertTrue(ok, reason)

    def bookmark(self, title, goal, result, extra=""):
        unsaved, saved = (self._video_screen(title, t).replace("</hierarchy>", extra + "</hierarchy>")
                          for t in ("未选中，收藏10，按钮", "已选中，收藏11，按钮"))
        self.start(unsaved)
        self.phone.effects["click"] = saved
        self.assertTrue(self.click("未选中，收藏10")["verified"])
        return self.adapter.verify_done({"goal": goal, "result": result})

    def test_one_shared_word_is_not_the_topic(self):
        goal, result = "打开“示例视频”，搜索“端侧大模型”，点进第一条相关视频并收藏后结束", "已收藏端侧大模型相关视频"
        for title, want in {"汽车模型开箱": False, "三大模块讲解": False, "日常美妆穿搭教程": False,
                            "手机部署端侧AI模型实测": True, "大模型本地部署教程": True}.items():
            with self.subTest(title):
                self.assertEqual(want, self.bookmark(title, goal, result)[0])

    def test_query_left_in_the_search_box_is_not_evidence(self):
        box = edit("端侧大模型", focused=False)
        self.assertFalse(self.bookmark("日常美妆穿搭教程", "搜索“端侧大模型”并收藏", "已收藏端侧大模型相关视频", box)[0])

    def test_bare_claim_needs_a_goal_without_a_topic(self):
        self.assertEqual((True, "ok"), self.bookmark("日常美妆穿搭教程", "收藏这条视频", "已收藏"))
        self.assertFalse(self.bookmark("日常美妆穿搭教程", "收藏端侧大模型视频", "已收藏")[0])
        self.assertFalse(self.bookmark("日常美妆穿搭教程", "收藏这条视频", "已收藏端侧大模型")[0])
        # Saved before this run: not confirmed.
        self.start(self._video_screen("日常美妆穿搭教程", "已选中，收藏11，按钮"))
        self.assertFalse(self.adapter.verify_done({"goal": "收藏这条视频", "result": "已收藏"})[0])

    def test_quoted_app_name_need_not_be_on_the_last_screen(self):
        ok, reason = pf.default_done_verifier({
            "goal": "打开“设置”，查看 OS 版本号", "result": "OS版本 3.0.310.0", "pkg": APP, "elements": [],
            "raw_nodes": tree(screen(node("OS版本/3.0.310.0", y=300)))})
        self.assertTrue(ok, reason)

    def test_quoted_english_topic_requires_screen_grounding(self):
        goal = 'search "edge llm" and bookmark the first video'
        unrelated = self._video_screen("cooking vlog tutorial", "saved")
        matching = self._video_screen("fast edge llm quantization demo", "saved")
        ok1, r1 = pf.default_done_verifier({
            "goal": goal, "result": "saved edge llm video", "pkg": APP,
            "elements": [], "raw_nodes": tree(unrelated),
        })
        self.assertFalse(ok1)
        self.assertEqual("missing_task_evidence:quoted_topic_absent", r1)
        ok2, r2 = pf.default_done_verifier({
            "goal": goal, "result": "saved edge llm video", "pkg": APP,
            "elements": [], "raw_nodes": tree(matching),
        })
        self.assertTrue(ok2, r2)

    def test_query_repeated_in_a_search_bar_is_not_evidence(self):
        """Section 5b, q1: the opened video's page shows the query in a bar that is not a text field."""
        goal, result = "打开示例视频，搜索“端侧大模型”，点进第一条相关视频并收藏后结束", "已收藏端侧大模型相关视频"
        for bar in ("端侧大模型", "搜索：端侧大模型", "搜索 端侧大模型", "端侧大模型/搜索", "“端侧大模型”，按钮"):
            with self.subTest(bar):
                extra = button(bar, y=138)
                self.assertEqual((False, "missing_task_evidence:quoted_topic_absent"),
                                 self.bookmark("番茄炒蛋这样做才好吃", goal, result, extra))
                self.assertTrue(self.bookmark("不联网的千问｜端侧大模型实测", goal, result, extra)[0])
        self.assertTrue(self.bookmark("不联网的千问", goal, result, node("#端侧大模型", y=1900))[0])


class OpenedCardEvidence(AdapterCase):
    """Section 5b, q3: the page cuts the caption short, and the words that name the topic are cut off."""
    QUERY = "手机量化部署"
    GOAL = f"打开示例视频，搜索“{QUERY}”，点进第一条相关视频并收藏后结束"
    FULL = ("手机能跑 AI 大模型，靠什么？｜量化 DeepSeek 爆火那阵，好多人在自己电脑上搞本地部署，跑的大多是量化版。"
            "你在自己电脑上跑过大模型吗？ #量化  #DeepSeek本地部署  #大模型")
    CUT = "手机能跑 AI 大模型，靠什么？｜量化 DeepSeek 爆火那阵，好多人在自... 展开"
    OTHER = "手机拍夜景，靠什么？｜三脚架 DeepSeek 爆火那阵，好多人在自... 展开"

    def results(self, query=QUERY, title=FULL):
        card = node(y=500, h=900, cls="LinearLayout", clickable=True, children=node("00:59", y=600) + node(title, y=1200))
        return screen(field(query), button("综合", y=300), card)

    def video(self, caption=CUT, saved=False, bar="搜你想看的"):
        return screen(button(bar, y=138), node(caption, y=2054),
                      button("", desc="已选中，收藏6，按钮" if saved else "未选中，收藏5，按钮", y=1682, x=909, w=168, h=185))

    def finish(self, *, typed=QUERY, results=None, opened=None, caption=CUT, bar="搜你想看的", claim="已收藏", tap=True):
        """Type, open the card, bookmark, then claim `done`."""
        self.start(SEARCH_PAGE)
        self.phone.effects["set_text"] = lambda text: screen(field(text))
        if typed:
            self.assertTrue(self.do({"action": "type", "text": typed}, label="搜索内容")["verified"])
        self.phone.xml = results or self.results()
        if tap:
            self.phone.effects["click"] = opened or self.video(caption, bar=bar)
            self.assertTrue(self.click("00:59")["ok"])
        else:
            self.phone.xml = self.video(caption, bar=bar)
        self.phone.effects["click"] = self.video(caption, saved=True, bar=bar)
        self.assertTrue(self.click("未选中，收藏")["verified"])
        return self.adapter.verify_done({"goal": self.GOAL, "result": claim})

    def test_full_caption_of_the_opened_card_counts(self):
        for claim in ("已收藏", "已收藏手机量化部署相关视频"):
            with self.subTest(claim):
                self.assertEqual((True, "ok:opened_card"), self.finish(claim=claim))

    def test_every_condition_is_needed(self):
        absent = (False, "missing_task_evidence:quoted_topic_absent")
        for name, kw in {
            "query not typed in this run": {"typed": ""},
            "another query was typed": {"typed": "夜景摄影"},
            "card was not tapped": {"tap": False},
            "results of another query": {"results": self.results(query="夜景摄影")},
            "another video is open": {"caption": self.OTHER},
            "another video, query in the top bar": {"caption": self.OTHER, "bar": self.QUERY},
            "card itself is off topic": {
                "results": self.results(title="手机拍夜景，靠什么？｜三脚架 DeepSeek 爆火那阵，好多人在自己家楼顶拍星星"),
                "caption": self.OTHER},
            "too little caption to tell videos apart": {"caption": "手机能跑 AI... 展开"},
        }.items():
            with self.subTest(name):
                self.assertEqual(absent, self.finish(**kw))

    def test_bookmark_is_still_required(self):
        self.finish()
        self.phone.xml = self.video()
        self.assertEqual((False, "save_not_verified"), self.adapter.verify_done({"goal": self.GOAL, "result": "已收藏"}))
        self.adapter._bookmarked = None
        self.phone.xml = self.video(saved=True)
        self.assertEqual((False, "save_not_verified"), self.adapter.verify_done({"goal": self.GOAL, "result": "已收藏"}))

    def test_next_video_after_the_right_one(self):
        self.finish()
        self.phone.xml = self.video(self.OTHER, saved=True)
        self.assertFalse(self.adapter.verify_done({"goal": self.GOAL, "result": "已收藏"})[0])

    def test_other_taps_on_the_page_keep_the_card(self):
        self.finish(bar=self.QUERY)
        self.phone.xml = self.video(saved=True, bar=self.QUERY).replace("</hierarchy>", button("暂停视频", y=900) + "</hierarchy>")
        self.phone.effects["click"] = self.phone.xml
        self.click("暂停视频")
        self.assertEqual((True, "ok:opened_card"), self.adapter.verify_done({"goal": self.GOAL, "result": "已收藏"}))

    def test_whole_task_through_the_loop(self):
        """The loop has its own `done` check before the adapter's; both must see the card."""
        self.start(SEARCH_PAGE)
        pages = [self.results(), self.video()]

        def act(xml, label, name="click", **extra):
            _, elements = pf.build_planner_messages(
                self.GOAL, APP, [], pf.prune_ui_tree(tree(xml), W, H), max_prompt_tokens=400)
            idx = next(e.idx for e in elements if label in e.label)
            return json.dumps({"action": name, "id": idx, **extra}, ensure_ascii=False)

        def show_results():
            self.phone.effects["click"] = pages[1]

        def show_video():
            self.phone.effects["click"] = self.video(saved=True)
        self.phone.effects["set_text"] = pages[0]
        report = self.loop(
            act(SEARCH_PAGE, "搜索内容", "type", text=self.QUERY),
            (show_results, act(pages[0], "手机能跑")), (show_video, act(pages[1], "未选中，收藏")),
            '{"action":"done","result":"已收藏"}', goal=self.GOAL, max_prompt_tokens=400)
        self.assertEqual("done", report["status"], [s["exec_detail"] for s in report["steps"]])
        self.assertIn("verified=ok:opened_card", report["steps"][-1]["exec_detail"])


if __name__ == "__main__":
    unittest.main()
