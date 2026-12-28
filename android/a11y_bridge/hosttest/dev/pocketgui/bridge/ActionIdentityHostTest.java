package dev.pocketgui.bridge;

import java.util.ArrayList;
import java.util.List;

/** Desktop checks for Hybrid-aligned identity matching. Driven by tests/test_a11y_actions.py. */
public final class ActionIdentityHostTest {
    public static void main(String[] args) {
        int failed = 0;
        failed += check("unique click", click(nodes(
                n("pkg", "时钟", "", "[50,300][250,500]", true, true, false, false)),
                "pkg", "时钟", "[50,300][250,500]").ok);
        failed += check("duplicate label", "ambiguous_target".equals(click(nodes(
                n("pkg", "时钟", "", "[50,300][250,500]", true, true, false, false),
                n("pkg", "时钟", "", "[300,300][500,500]", true, true, false, false)),
                "pkg", "时钟", "[50,300][250,500]").error));
        failed += check("stale bounds", "stale_control".equals(click(nodes(
                n("pkg", "时钟", "", "[50,300][250,500]", true, true, false, false)),
                "pkg", "时钟", "[1,1][2,2]").error));
        failed += check("mixed window", "mixed_window".equals(click(nodes(
                n("pkg", "时钟", "", "[50,300][250,500]", true, true, false, false),
                n("other", "x", "", "[0,0][10,10]", true, true, false, false)),
                "pkg", "时钟", "[50,300][250,500]").error));
        failed += check("password", "password_blocked".equals(click(nodes(
                n("pkg", "密码", "", "[0,0][10,10]", true, true, false, true)),
                "pkg", "密码", "[0,0][10,10]").error));
        failed += check("not clickable", "not_clickable".equals(click(nodes(
                n("pkg", "时钟", "", "[50,300][250,500]", false, true, false, false)),
                "pkg", "时钟", "[50,300][250,500]").error));
        failed += check("composite clickable row", click(nodes(
                nc("pkg", "", "", java.util.Collections.singletonList("我的设备"),
                        "[0,100][1080,260]", true, true, false, false),
                n("pkg", "我的设备", "", "[60,140][320,220]", false, true, false, false)),
                "pkg", "我的设备", "[0,100][1080,260]").ok);
        failed += check("composite row stale child bounds", "stale_control".equals(click(nodes(
                nc("pkg", "", "", java.util.Collections.singletonList("我的设备"),
                        "[0,100][1080,260]", true, true, false, false),
                n("pkg", "我的设备", "", "[60,140][320,220]", false, true, false, false)),
                "pkg", "我的设备", "[60,140][320,220]").error));
        failed += check("duplicate composite rows", "ambiguous_target".equals(click(nodes(
                nc("pkg", "", "", java.util.Collections.singletonList("开关"),
                        "[0,100][1080,260]", true, true, false, false),
                nc("pkg", "", "", java.util.Collections.singletonList("开关"),
                        "[0,300][1080,460]", true, true, false, false)),
                "pkg", "开关", "[0,100][1080,260]").error));
        failed += check("unique scroll", scroll(nodes(
                n("pkg", "", "", "[0,0][100,100]", false, true, true, false)),
                "pkg", "", "").ok);
        failed += check("ambiguous scroll", "ambiguous_target".equals(scroll(nodes(
                n("pkg", "", "", "[0,0][100,100]", false, true, true, false),
                n("pkg", "", "", "[0,100][100,200]", false, true, true, false)),
                "pkg", "", "").error));
        failed += check("editable field", ActionIdentity.uniqueEditable(nodes(
                editable("pkg", "搜索", "", "[100,100][800,200]")),
                "pkg", "搜索", "[100,100][800,200]").ok);
        failed += check("set_text rejects non-editable", "not_editable".equals(
                ActionIdentity.uniqueEditable(nodes(
                n("pkg", "搜索", "", "[100,100][800,200]", true, true, false, false)),
                "pkg", "搜索", "[100,100][800,200]").error));
        failed += check("set_text rejects password", "password_blocked".equals(
                ActionIdentity.uniqueEditable(nodes(
                editablePassword("pkg", "密码", "", "[100,100][800,200]")),
                "pkg", "密码", "[100,100][800,200]").error));
        failed += check("non-clickable editable field", ActionIdentity.uniqueEditable(nodes(
                nonClickableEditable("pkg", "搜索", "", "[100,100][800,200]")),
                "pkg", "搜索", "[100,100][800,200]").ok);
        failed += check("focus unique field", ActionIdentity.uniqueFocusable(nodes(
                editable("pkg", "搜索", "", "[100,100][800,200]")),
                "pkg", "搜索", "[100,100][800,200]").ok);
        failed += check("focus rejects ordinary button", "not_focusable".equals(
                ActionIdentity.uniqueFocusable(nodes(
                n("pkg", "搜索", "", "[100,100][800,200]", true, true, false, false)),
                "pkg", "搜索", "[100,100][800,200]").error));
        failed += check("focus hint-only editable", ActionIdentity.uniqueFocusable(nodes(
                hintEditable("pkg", "搜索系统设置项", "[80,120][1000,220]")),
                "pkg", "搜索系统设置项", "[80,120][1000,220]").ok);
        failed += check("action id", ActionIdentity.validActionId("abcd1234")
                && !ActionIdentity.validActionId("short")
                && !ActionIdentity.validActionId("bad id!!"));
        final ActionIdentity.Ledger ledger = new ActionIdentity.Ledger();
        ledger.remember("abcd1234", "{\"performed\":true}");
        failed += check("ledger", "{\"performed\":true}".equals(ledger.seen("abcd1234")));
        if (failed != 0) {
            throw new AssertionError(failed + " identity checks failed");
        }
        System.out.println("ok");
    }

    private static ActionIdentity.Decision click(List<ActionIdentity.Node> nodes, String pkg,
            String label, String bounds) {
        return ActionIdentity.uniqueClick(nodes, pkg, label, bounds);
    }

    private static ActionIdentity.Decision scroll(List<ActionIdentity.Node> nodes, String pkg,
            String label, String bounds) {
        return ActionIdentity.uniqueScroll(nodes, pkg, label, bounds);
    }

    private static List<ActionIdentity.Node> nodes(ActionIdentity.Node... rows) {
        final List<ActionIdentity.Node> out = new ArrayList<>();
        for (ActionIdentity.Node row : rows) {
            out.add(row);
        }
        return out;
    }

    private static ActionIdentity.Node n(String pkg, String text, String desc, String bounds,
            boolean clickable, boolean enabled, boolean scrollable, boolean password) {
        return new ActionIdentity.Node(pkg, text, desc, bounds, clickable, enabled, scrollable, password);
    }

    private static ActionIdentity.Node nc(String pkg, String text, String desc,
            List<String> childLabels, String bounds, boolean clickable, boolean enabled,
            boolean scrollable, boolean password) {
        return new ActionIdentity.Node(pkg, text, desc, childLabels, bounds, clickable, enabled,
                scrollable, password);
    }

    private static ActionIdentity.Node editable(String pkg, String text, String desc, String bounds) {
        return new ActionIdentity.Node(pkg, text, desc, java.util.Collections.<String>emptyList(),
                bounds, true, true, false, false, true, true);
    }

    private static ActionIdentity.Node editablePassword(String pkg, String text, String desc,
            String bounds) {
        return new ActionIdentity.Node(pkg, text, desc, java.util.Collections.<String>emptyList(),
                bounds, true, true, false, true, true, true);
    }

    private static ActionIdentity.Node nonClickableEditable(String pkg, String text, String desc,
            String bounds) {
        return new ActionIdentity.Node(pkg, text, desc, java.util.Collections.<String>emptyList(),
                bounds, false, true, false, false, true, true);
    }

    private static ActionIdentity.Node hintEditable(String pkg, String hint, String bounds) {
        return new ActionIdentity.Node(pkg, "", "", java.util.Collections.singletonList(hint),
                bounds, true, true, false, false, true, true);
    }

    private static int check(String name, boolean ok) {
        if (!ok) {
            System.err.println("FAIL " + name);
            return 1;
        }
        return 0;
    }
}
