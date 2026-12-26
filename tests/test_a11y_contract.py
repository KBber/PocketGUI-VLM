"""Offline bridge contract: identity, pager ambiguity, receipts, favorite evidence.

Never connects to a device. Does not exercise social_agent or rebuild the APK.
"""

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from a11y_executor import (
    A11yActionRejected,
    A11yReceiptUncertain,
    A11ySession,
    classify_receipt,
    favorite_state,
    resolve_click_for_node,
    resolve_scroll_target,
    scroll_nodes_a11y,
    toggle_favorite_once,
)
from tests.test_a11y_bridge import BridgeCase, PKG
from ui_tree import parse
import a11y_bridge

W, H = 1080, 2400
BOUNDS = (900, 1600, 1080, 1760)
PAGER = (0, 0, 1080, 2400)


def xml_nodes(*rows: str) -> str:
    return "<hierarchy>" + "".join(rows) + "</hierarchy>"


def n(
    *,
    text="",
    desc="",
    bounds="[0,0][10,10]",
    clickable="false",
    scrollable="false",
    enabled="true",
    checked="false",
    selected="false",
    checkable="false",
    cls="android.view.View",
    pkg=PKG,
    extra="",
) -> str:
    return (
        f'<node package="{pkg}" class="{cls}" text="{text}" content-desc="{desc}" '
        f'enabled="{enabled}" clickable="{clickable}" scrollable="{scrollable}" '
        f'checked="{checked}" selected="{selected}" checkable="{checkable}" '
        f'bounds="{bounds}"{extra}/>'
    )


class TestReceiptClassification(unittest.TestCase):
    def test_performed_changed_and_verified_are_distinct(self):
        changed = classify_receipt({
            "ok": True, "performed": True, "changed": True, "action_id": "chg00001",
        })
        self.assertEqual(changed["kind"], "performed_changed")
        self.assertTrue(changed["performed"])
        self.assertTrue(changed["changed"])
        self.assertFalse(changed["verified"])

        unconfirmed = classify_receipt({
            "ok": True, "performed": True, "changed": False, "status": "unconfirmed",
            "action_id": "unc00001",
        })
        self.assertEqual(unconfirmed["kind"], "performed_unconfirmed")
        self.assertTrue(unconfirmed["performed"])
        self.assertFalse(unconfirmed["changed"])
        self.assertFalse(unconfirmed["verified"])

        lost = classify_receipt({
            "ok": False, "performed": False, "changed": False, "error": "not_listening",
        })
        self.assertEqual(lost["kind"], "lost")
        self.assertIsNone(lost["performed"])
        self.assertIsNone(lost["changed"])
        self.assertFalse(lost["verified"])

        rejected = classify_receipt({
            "ok": False, "performed": False, "changed": False, "error": "ambiguous_target",
        })
        self.assertEqual(rejected["kind"], "rejected")
        self.assertFalse(rejected["performed"])
        self.assertFalse(rejected["verified"])


class TestIdentityContract(unittest.TestCase):
    def test_unique_label_and_bounds_match(self):
        nodes = parse(xml_nodes(n(text="收藏", clickable="true", bounds="[900,1600][1080,1760]")))
        pkg, label, bounds = resolve_click_for_node(nodes[0], nodes, W, H)
        self.assertEqual((pkg, label, bounds), (PKG, "收藏", BOUNDS))

    def test_same_name_controls_are_rejected_even_with_distinct_bounds(self):
        nodes = parse(xml_nodes(
            n(text="收藏", clickable="true", bounds="[900,1600][1080,1760]"),
            n(text="收藏", clickable="true", bounds="[40,1600][200,1760]"),
        ))
        with self.assertRaises(A11yActionRejected) as ctx:
            resolve_click_for_node(nodes[0], nodes, W, H)
        self.assertEqual(ctx.exception.reason, "ambiguous_target")

    def test_blank_or_duplicate_labels_are_rejected(self):
        blank = parse(xml_nodes(n(clickable="true", bounds="[900,1600][1080,1760]")))
        with self.assertRaises(A11yActionRejected) as ctx:
            resolve_click_for_node(blank[0], blank, W, H)
        self.assertEqual(ctx.exception.reason, "missing_identity")

        dup = parse(xml_nodes(
            n(desc="按钮", clickable="true", bounds="[900,1600][1080,1760]"),
            n(desc="按钮", clickable="true", bounds="[40,200][200,360]"),
        ))
        with self.assertRaises(A11yActionRejected) as ctx:
            resolve_click_for_node(dup[0], dup, W, H)
        self.assertEqual(ctx.exception.reason, "ambiguous_target")

    def test_page_change_makes_previous_identity_stale(self):
        before = parse(xml_nodes(n(text="收藏", clickable="true", bounds="[900,1600][1080,1760]")))
        after = parse(xml_nodes(n(text="首页", clickable="true", bounds="[40,2200][200,2360]")))
        resolve_click_for_node(before[0], before, W, H)
        with self.assertRaises(A11yActionRejected) as ctx:
            resolve_click_for_node(before[0], after, W, H)
        self.assertIn(ctx.exception.reason, {"not_clickable", "unbound_target", "target_missing", "ambiguous_target"})


class TestSameBoundsPager(unittest.TestCase):
    def _pagers(self, left_desc="", right_desc=""):
        return parse(xml_nodes(
            n(desc=left_desc, scrollable="true", cls="androidx.viewpager.widget.ViewPager",
              bounds="[0,0][1080,2400]"),
            n(desc=right_desc, scrollable="true", cls="androidx.viewpager.widget.ViewPager",
              bounds="[0,0][1080,2400]"),
        ))

    def test_same_bounds_without_unique_labels_are_rejected(self):
        nodes = self._pagers()
        with self.assertRaises(A11yActionRejected) as ctx:
            resolve_scroll_target(nodes, PKG, bounds=PAGER)
        self.assertEqual(ctx.exception.reason, "ambiguous_target")

        same = self._pagers("视频", "视频")
        with self.assertRaises(A11yActionRejected) as ctx:
            resolve_scroll_target(same, PKG, bounds=PAGER, label="视频")
        self.assertEqual(ctx.exception.reason, "ambiguous_target")

        with patch("a11y_bridge.scroll") as scroll:
            with self.assertRaises(A11yActionRejected):
                scroll_nodes_a11y(nodes, PKG, bounds=PAGER)
            scroll.assert_not_called()

    def test_same_bounds_unique_label_may_bind(self):
        nodes = self._pagers("视频", "图片")
        pkg, label, bounds = resolve_scroll_target(nodes, PKG, bounds=PAGER, label="视频")
        self.assertEqual((pkg, label, bounds), (PKG, "视频", PAGER))


class TestFavoriteEvidence(unittest.TestCase):
    def test_count_checked_or_selected_alone_stay_unknown(self):
        cases = [
            n(text="收藏 93", clickable="true", bounds="[900,1600][1080,1760]"),
            n(text="93", desc="收藏", clickable="true", checked="false", checkable="true",
              bounds="[900,1600][1080,1760]"),
            n(text="收藏 93", clickable="true", checked="true", checkable="true",
              bounds="[900,1600][1080,1760]"),
            n(text="收藏 94", clickable="true", selected="true", bounds="[900,1600][1080,1760]"),
        ]
        for row in cases:
            node = parse(xml_nodes(row))[0]
            self.assertEqual(favorite_state(node), "unknown", row)

    def test_explicit_markers_are_required(self):
        unsaved = parse(xml_nodes(n(
            desc="未选中，收藏25，按钮", clickable="true", bounds="[900,1600][1080,1760]",
        )))[0]
        saved = parse(xml_nodes(n(
            desc="已收藏", clickable="true", bounds="[900,1600][1080,1760]",
        )))[0]
        self.assertEqual(favorite_state(unsaved), "unsaved")
        self.assertEqual(favorite_state(saved), "saved")


class TestFavoriteToggleOnce(unittest.TestCase):
    def setUp(self):
        self.before = parse(xml_nodes(n(
            desc="未选中，收藏25，按钮", clickable="true", bounds="[900,1600][1080,1760]",
        )))
        self.after_saved = parse(xml_nodes(n(
            desc="已选中，收藏26，按钮", clickable="true", bounds="[900,1600][1080,1760]",
        )))
        self.after_count_only = parse(xml_nodes(n(
            text="收藏 26", clickable="true", checked="true", bounds="[900,1600][1080,1760]",
        )))

    def test_unknown_count_only_state_is_rejected_before_click(self):
        nodes = parse(xml_nodes(n(
            text="收藏 93", clickable="true", checked="false", bounds="[900,1600][1080,1760]",
        )))
        with patch("a11y_bridge.click") as click:
            with self.assertRaises(A11yActionRejected) as ctx:
                toggle_favorite_once(nodes[0], nodes, W, H)
            self.assertEqual(ctx.exception.reason, "save_state_unknown")
            click.assert_not_called()

    def test_unconfirmed_receipt_never_clicks_twice(self):
        receipt = {"ok": True, "performed": True, "changed": False, "status": "unconfirmed",
                   "action_id": "fav00001"}
        with patch("a11y_bridge.click", return_value=receipt) as click:
            row = toggle_favorite_once(
                self.before[0], self.before, W, H, observe_nodes=self.after_saved,
            )
        click.assert_called_once()
        self.assertEqual(row["clicks"], 1)
        self.assertTrue(row["performed"])
        self.assertFalse(row["changed"])
        self.assertTrue(row["verified"])
        self.assertEqual(row["receipt"]["kind"], "performed_unconfirmed")

    def test_lost_receipt_never_clicks_twice_and_count_does_not_verify(self):
        lost = {"ok": False, "performed": False, "changed": False, "error": "timed out",
                "action_id": "fav00002"}
        with patch("a11y_bridge.click", return_value=lost) as click:
            row = toggle_favorite_once(
                self.before[0], self.before, W, H, observe_nodes=self.after_count_only,
            )
        click.assert_called_once()
        self.assertEqual(row["clicks"], 1)
        self.assertTrue(row["uncertain"])
        self.assertIsNone(row["performed"])
        self.assertIsNone(row["changed"])
        self.assertFalse(row["verified"])
        self.assertEqual(row["favorite"], "unknown")

    def test_changed_event_without_saved_semantics_is_unverified(self):
        receipt = {"ok": True, "performed": True, "changed": True, "action_id": "fav00003"}
        with patch("a11y_bridge.click", return_value=receipt) as click:
            row = toggle_favorite_once(
                self.before[0], self.before, W, H, observe_nodes=self.after_count_only,
            )
        click.assert_called_once()
        self.assertTrue(row["performed"])
        self.assertTrue(row["changed"])
        self.assertFalse(row["verified"])
        self.assertEqual(row["favorite"], "unknown")

    def test_page_change_after_click_stays_unverified(self):
        other = parse(xml_nodes(n(text="首页", clickable="true", bounds="[40,2200][200,2360]")))
        receipt = {"ok": True, "performed": True, "changed": True, "action_id": "fav00004"}
        with patch("a11y_bridge.click", return_value=receipt) as click:
            row = toggle_favorite_once(
                self.before[0], self.before, W, H, observe_nodes=other,
            )
        click.assert_called_once()
        self.assertFalse(row["verified"])
        self.assertEqual(row["favorite"], "unknown")


class TestLostReceiptClient(BridgeCase):
    def test_timeout_is_uncertain_and_does_not_issue_a_second_click(self):
        fake = self.phone({})
        session = A11ySession(W, H)
        xml = xml_nodes(n(text="设置", clickable="true", bounds="[0,100][200,300]"))
        session.latest_nodes = parse(xml)
        with patch("ui_tree.adb") as adb:
            with self.assertRaises(A11yReceiptUncertain):
                session.tap_xy(100, 200)
        self.assertEqual(len(fake.requests), 2)
        self.assertEqual(fake.requests[0], fake.requests[1])
        self.assertIn("action_id=", fake.requests[0])
        adb.assert_not_called()
        row = a11y_bridge.click(PKG, "设置", (0, 100, 200, 300), action_id="lost0001", retries=1)
        classified = classify_receipt(row)
        self.assertEqual(classified["kind"], "lost")
        self.assertIsNone(classified["performed"])
        self.assertFalse(classified["verified"])


@unittest.skipUnless(shutil.which("javac") and shutil.which("java"), "needs a JDK")
class TestJavaPagerIdentity(unittest.TestCase):
    def test_same_bounds_scroll_requires_unique_label(self):
        android = ROOT / "android" / "a11y_bridge"
        driver = """
package dev.pocketgui.bridge;
import java.util.*;
public final class PagerHost {
    public static void main(String[] args) {
        ActionIdentity.Node a = new ActionIdentity.Node("pkg", "", "", "[0,0][1080,2400]", false, true, true, false);
        ActionIdentity.Node b = new ActionIdentity.Node("pkg", "", "", "[0,0][1080,2400]", false, true, true, false);
        ActionIdentity.Decision blank = ActionIdentity.uniqueScroll(Arrays.asList(a, b), "pkg", "", "[0,0][1080,2400]");
        if (!"ambiguous_target".equals(blank.error)) throw new AssertionError("blank");
        ActionIdentity.Node v1 = new ActionIdentity.Node("pkg", "", "视频", "[0,0][1080,2400]", false, true, true, false);
        ActionIdentity.Node v2 = new ActionIdentity.Node("pkg", "", "视频", "[0,0][1080,2400]", false, true, true, false);
        ActionIdentity.Decision dup = ActionIdentity.uniqueScroll(Arrays.asList(v1, v2), "pkg", "视频", "[0,0][1080,2400]");
        if (!"ambiguous_target".equals(dup.error)) throw new AssertionError("dup");
        ActionIdentity.Node pic = new ActionIdentity.Node("pkg", "", "图片", "[0,0][1080,2400]", false, true, true, false);
        ActionIdentity.Decision ok = ActionIdentity.uniqueScroll(Arrays.asList(v1, pic), "pkg", "视频", "[0,0][1080,2400]");
        if (!ok.ok) throw new AssertionError("unique");
        System.out.println("ok");
    }
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "PagerHost.java"
            src.write_text(driver, encoding="utf-8")
            subprocess.run(
                ["javac", "-encoding", "UTF-8", "-d", tmp,
                 str(android / "src" / "dev" / "pocketgui" / "bridge" / "ActionIdentity.java"),
                 str(src)],
                check=True, capture_output=True,
            )
            out = subprocess.run(
                ["java", "-cp", tmp, "dev.pocketgui.bridge.PagerHost"],
                check=True, capture_output=True, text=True,
            )
        self.assertIn("ok", out.stdout)


if __name__ == "__main__":
    unittest.main()
