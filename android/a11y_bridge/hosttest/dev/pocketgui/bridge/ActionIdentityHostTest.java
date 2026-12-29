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
        failed += check("ime_enter editable wins over same-label suggestion row",
                ActionIdentity.uniqueEditable(nodes(
                        editable("pkg", "端侧大模型", "", "[121,132][782,242]"),
                        nc("pkg", "", "", java.util.Collections.singletonList("端侧大模型"),
                                "[0,253][1080,374]", true, true, false, false)),
                        "pkg", "端侧大模型", "[121,132][782,242]").ok);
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
        failed += ridChecks();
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

    /** resource-id fallback: blank fields only, unique only, and never for clicks. */
    private static int ridChecks() {
        final String box = "[100,100][800,200]";
        final String other = "[100,300][800,400]";
        final String id = "pkg:id/query";
        int failed = 0;
        for (boolean typing : new boolean[] {false, true}) {
            final String cmd = typing ? "set_text rid: " : "focus rid: ";
            failed += check(cmd + "unique blank field",
                    byRid(typing, nodes(field("", id, box)), "", id, box).ok);
            failed += check(cmd + "null label",
                    byRid(typing, nodes(field("", id, box)), null, id, box).ok);
            failed += check(cmd + "no label and no rid", "missing_identity".equals(
                    byRid(typing, nodes(field("", "", box)), "", "", box).error));
            failed += check(cmd + "null rid", "missing_identity".equals(
                    byRid(typing, nodes(field("", id, box)), "", null, box).error));
            failed += check(cmd + "no bounds", "missing_identity".equals(
                    byRid(typing, nodes(field("", id, box)), "", id, "").error));
            failed += check(cmd + "duplicate rid", "ambiguous_target".equals(
                    byRid(typing, nodes(field("", id, box), field("", id, other)),
                            "", id, box).error));
            failed += check(cmd + "rid shared with a non-editable node", "ambiguous_target".equals(
                    byRid(typing, nodes(field("", id, box),
                            withRid("", id, other, false, false, false, true)), "", id, box).error));
            failed += check(cmd + "different rid", "target_missing".equals(
                    byRid(typing, nodes(field("", "pkg:id/x", box)), "", id, box).error));
            failed += check(cmd + "stale bounds", "stale_control".equals(
                    byRid(typing, nodes(field("", id, box)), "", id, other).error));
            failed += check(cmd + "password", "password_blocked".equals(
                    byRid(typing, nodes(withRid("", id, box, true, true, true, true)),
                            "", id, box).error));
            failed += check(cmd + "disabled", "not_enabled".equals(
                    byRid(typing, nodes(withRid("", id, box, true, true, false, false)),
                            "", id, box).error));
            failed += check(cmd + "field is no longer blank", "semantic_conflict".equals(
                    byRid(typing, nodes(field("写评论", id, box)), "", id, box).error));
            failed += check(cmd + "plain view", (typing ? "not_editable" : "not_focusable").equals(
                    byRid(typing, nodes(withRid("", id, box, false, false, false, true)),
                            "", id, box).error));
            failed += check(cmd + "label wins over rid", "target_missing".equals(
                    byRid(typing, nodes(field("", id, box)), "搜索", id, box).error));
            failed += check(cmd + "other package", "mixed_window".equals(
                    byRid(typing, nodes(field("", id, box),
                            n("other", "x", "", other, true, true, false, false)),
                            "", id, box).error));
        }
        failed += check("click never accepts a blank label", "missing_identity".equals(
                click(nodes(field("", id, box)), "pkg", "", box).error));
        failed += check("click never matches a rid as label", "target_missing".equals(
                click(nodes(field("", id, box)), "pkg", id, box).error));
        return failed;
    }

    private static ActionIdentity.Decision byRid(boolean typing, List<ActionIdentity.Node> nodes,
            String label, String rid, String bounds) {
        return typing
                ? ActionIdentity.uniqueEditable(nodes, "pkg", label, rid, bounds)
                : ActionIdentity.uniqueFocusable(nodes, "pkg", label, rid, bounds);
    }

    private static ActionIdentity.Node field(String text, String rid, String bounds) {
        return withRid(text, rid, bounds, true, true, false, true);
    }

    private static ActionIdentity.Node withRid(String text, String rid, String bounds,
            boolean editable, boolean focusable, boolean password, boolean enabled) {
        return new ActionIdentity.Node("pkg", text, "",
                java.util.Collections.<String>emptyList(), bounds, true, enabled, false, password,
                editable, focusable, rid);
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
