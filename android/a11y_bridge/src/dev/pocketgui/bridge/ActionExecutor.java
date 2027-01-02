package dev.pocketgui.bridge;

import android.accessibilityservice.AccessibilityService;
import android.graphics.Point;
import android.graphics.Rect;
import android.hardware.display.DisplayManager;
import android.os.Build;
import android.os.Bundle;
import android.view.Display;
import android.view.accessibility.AccessibilityNodeInfo;

import org.json.JSONException;
import org.json.JSONObject;

import java.util.ArrayList;
import java.util.List;

/**
 * Dispatches ACTION_CLICK, scroll and BACK on the live active window after re-checking identity.
 * Never injects coordinates or falls back to shell input.
 */
final class ActionExecutor {
    static final class Outcome {
        JSONObject meta = new JSONObject();
        byte[] body = new byte[0];
    }

    private final TreeService svc;
    private final ActionIdentity.Ledger ledger;

    ActionExecutor(TreeService svc, ActionIdentity.Ledger ledger) {
        this.svc = svc;
        this.ledger = ledger;
    }

    /** {@code nonEditable} leaves text fields out of the uniqueness check. */
    Outcome click(String pkg, String label, String bounds, boolean nonEditable, String actionId,
            long timeoutMs, boolean readback) throws JSONException, InterruptedException {
        return run("click", pkg, label, null, bounds, null, null, nonEditable, ActionIdentity.UNNESTED, actionId,
                timeoutMs, readback);
    }

    /** {@code level} picks one of nested scrollables that share {@code bounds}, see ActionIdentity. */
    Outcome scroll(String pkg, String label, String bounds, String direction, int level,
            String actionId, long timeoutMs, boolean readback)
            throws JSONException, InterruptedException {
        return run("scroll", pkg, label, null, bounds, direction, null, false, level, actionId,
                timeoutMs, readback);
    }

    Outcome back(String pkg, String actionId, long timeoutMs, boolean readback)
            throws JSONException, InterruptedException {
        return run("back", pkg, null, null, null, null, null, actionId, timeoutMs, readback);
    }

    /** {@code rid} identifies the field only when {@code label} is blank. */
    Outcome focus(String pkg, String label, String rid, String bounds, String actionId,
            long timeoutMs, boolean readback) throws JSONException, InterruptedException {
        return run("focus", pkg, label, rid, bounds, null, null, actionId, timeoutMs, readback);
    }

    /** {@code rid} identifies the field only when {@code label} is blank. */
    Outcome setText(String pkg, String label, String rid, String bounds, String text,
            String actionId, long timeoutMs, boolean readback)
            throws JSONException, InterruptedException {
        return run("set_text", pkg, label, rid, bounds, null, text, actionId, timeoutMs, readback);
    }

    /** Explicit native ACTION_IME_ENTER on a unique editable node. Never implied by set_text. */
    Outcome imeEnter(String pkg, String label, String rid, String bounds, String actionId,
            long timeoutMs, boolean readback) throws JSONException, InterruptedException {
        return run("ime_enter", pkg, label, rid, bounds, null, null, actionId, timeoutMs, readback);
    }

    private Outcome run(String cmd, String pkg, String label, String rid, String bounds,
            String direction, String text, String actionId, long timeoutMs, boolean readback)
            throws JSONException, InterruptedException {
        return run(cmd, pkg, label, rid, bounds, direction, text, false, ActionIdentity.UNNESTED, actionId, timeoutMs,
                readback);
    }

    private Outcome run(String cmd, String pkg, String label, String rid, String bounds,
            String direction, String text, boolean nonEditable, int level,
            String actionId, long timeoutMs, boolean readback)
            throws JSONException, InterruptedException {
        final Outcome cached = replay(actionId);
        if (cached != null) {
            return cached;
        }
        final Outcome out = new Outcome();
        final JSONObject meta = out.meta;
        meta.put("cmd", cmd);
        meta.put("action_id", actionId);
        meta.put("duplicate", false);
        meta.put("performed", false);
        meta.put("changed", false);
        meta.put("ok", false);

        if (!ActionIdentity.validActionId(actionId)) {
            meta.put("error", "bad_action_id");
            return out;
        }

        final Snapshot snap = snapshot();
        if (snap.error != null) {
            meta.put("error", snap.error);
            return remember(actionId, out);
        }
        meta.put("pkg", snap.pkg);
        final long seqBefore = svc.eventSeq();
        meta.put("seq_before", seqBefore);

        final boolean performed;
        if ("back".equals(cmd)) {
            if (pkg != null && !pkg.isEmpty() && !pkg.equals(snap.pkg)) {
                meta.put("error", "package_mismatch");
                return remember(actionId, out);
            }
            performed = svc.performGlobalAction(AccessibilityService.GLOBAL_ACTION_BACK);
        } else if ("click".equals(cmd)) {
            final ActionIdentity.Decision decision =
                    ActionIdentity.uniqueClick(snap.nodes, pkg, label, bounds, nonEditable);
            if (!decision.ok) {
                meta.put("error", decision.error);
                return remember(actionId, out);
            }
            performed = snap.refs.get(decision.index).performAction(AccessibilityNodeInfo.ACTION_CLICK);
        } else if ("focus".equals(cmd)) {
            final ActionIdentity.Decision decision =
                    ActionIdentity.uniqueFocusable(snap.nodes, pkg, label, rid, bounds);
            if (!decision.ok) {
                meta.put("error", decision.error);
                return remember(actionId, out);
            }
            final AccessibilityNodeInfo target = snap.refs.get(decision.index);
            if (!target.isEditable() && !target.isFocusable()) {
                meta.put("error", "not_focusable");
                return remember(actionId, out);
            }
            boolean focused = target.performAction(AccessibilityNodeInfo.ACTION_FOCUS);
            if (!focused && target.isEditable()) {
                // Clicking an EditText may focus it. Ordinary buttons are never clicked here.
                focused = target.performAction(AccessibilityNodeInfo.ACTION_CLICK);
            }
            performed = focused;
        } else if ("set_text".equals(cmd)) {
            if (text == null) {
                meta.put("error", "missing_identity");
                return remember(actionId, out);
            }
            final ActionIdentity.Decision decision =
                    ActionIdentity.uniqueEditable(snap.nodes, pkg, label, rid, bounds);
            if (!decision.ok) {
                meta.put("error", decision.error);
                return remember(actionId, out);
            }
            final Bundle args = new Bundle();
            args.putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, text);
            performed = snap.refs.get(decision.index)
                    .performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, args);
            // Intentionally no IME_ENTER / submit. Callers must click an explicit submit control
            // or issue an explicit ime_enter command.
        } else if ("ime_enter".equals(cmd)) {
            final ActionIdentity.Decision decision =
                    ActionIdentity.uniqueEditable(snap.nodes, pkg, label, rid, bounds);
            if (!decision.ok) {
                meta.put("error", decision.error);
                return remember(actionId, out);
            }
            performed = snap.refs.get(decision.index).performAction(
                    AccessibilityNodeInfo.AccessibilityAction.ACTION_IME_ENTER.getId());
        } else {
            if (!"forward".equals(direction) && !"backward".equals(direction)) {
                meta.put("error", "bad_direction");
                return remember(actionId, out);
            }
            final ActionIdentity.Decision decision =
                    ActionIdentity.uniqueScroll(snap.nodes, snap.parents, pkg, label, bounds, level);
            if (!decision.ok) {
                meta.put("error", decision.error);
                return remember(actionId, out);
            }
            final int action = "forward".equals(direction)
                    ? AccessibilityNodeInfo.ACTION_SCROLL_FORWARD
                    : AccessibilityNodeInfo.ACTION_SCROLL_BACKWARD;
            performed = snap.refs.get(decision.index).performAction(action);
        }

        meta.put("performed", performed);
        if (!performed) {
            meta.put("error", "action_rejected");
            if (readback) {
                attachReadback(out);
            }
            return remember(actionId, out);
        }

        final boolean changed = svc.waitEvent(seqBefore, timeoutMs);
        meta.put("changed", changed);
        meta.put("ok", true);
        if (!changed) {
            // Hybrid: a lost or late receipt is judged only by a fresh observation, never by repeating.
            meta.put("status", "unconfirmed");
        }
        if (readback) {
            attachReadback(out);
        }
        return remember(actionId, out);
    }

    private Outcome replay(String actionId) throws JSONException {
        if (!ActionIdentity.validActionId(actionId)) {
            return null;
        }
        final String cached = ledger.seen(actionId);
        if (cached == null) {
            return null;
        }
        final Outcome out = new Outcome();
        final JSONObject meta = new JSONObject(cached);
        meta.put("duplicate", true);
        out.meta = meta;
        return out;
    }

    private Outcome remember(String actionId, Outcome out) {
        if (ActionIdentity.validActionId(actionId) && out.meta.optBoolean("performed")) {
            ledger.remember(actionId, out.meta.toString());
        }
        return out;
    }

    private void attachReadback(Outcome out) throws JSONException {
        final TreeDumper.Result dump = svc.dump(false, true, 5000, 3000, TreeDumper.DEFAULT_PREFETCH);
        out.meta.put("readback_ok", dump.error == null && !dump.truncated);
        out.meta.put("readback_pkg", dump.pkg);
        out.meta.put("readback_nodes", dump.nodes);
        if (dump.error != null) {
            out.meta.put("readback_error", dump.error);
        }
        if (dump.truncated) {
            out.meta.put("readback_error", "truncated");
            out.body = new byte[0];
            return;
        }
        out.body = dump.xml;
    }

    private Snapshot snapshot() {
        final Snapshot snap = new Snapshot();
        readDisplay(snap);
        if (Build.VERSION.SDK_INT >= 33) {
            svc.clearCache();
        }
        final AccessibilityNodeInfo root = Build.VERSION.SDK_INT >= 33
                ? svc.getRootInActiveWindow(TreeDumper.DEFAULT_PREFETCH)
                : svc.getRootInActiveWindow();
        if (root == null) {
            snap.error = "no_root";
            return snap;
        }
        snap.pkg = str(root.getPackageName());
        walk(root, snap, -1);
        return snap;
    }

    private void readDisplay(Snapshot snap) {
        final DisplayManager dm =
                (DisplayManager) svc.getSystemService(android.content.Context.DISPLAY_SERVICE);
        if (dm == null) {
            return;
        }
        final Display display = dm.getDisplay(Display.DEFAULT_DISPLAY);
        if (display == null) {
            return;
        }
        final Point size = new Point();
        display.getRealSize(size);
        snap.width = size.x;
        snap.height = size.y;
    }

    private static boolean actionable(AccessibilityNodeInfo node) {
        return node.isEnabled() && (node.isClickable() || node.isCheckable());
    }

    private static void collectDescendantLabels(AccessibilityNodeInfo node, List<String> out,
            int depth) {
        if (depth > 24) {
            return;
        }
        final int count = node.getChildCount();
        for (int i = 0; i < count; i++) {
            final AccessibilityNodeInfo child = Build.VERSION.SDK_INT >= 33
                    ? node.getChild(i, TreeDumper.DEFAULT_PREFETCH)
                    : node.getChild(i);
            if (child == null || !child.isVisibleToUser() || actionable(child)) {
                continue;
            }
            final String t = str(child.getText()).trim();
            if (!t.isEmpty() && !out.contains(t)) {
                out.add(t);
            }
            final String d = str(child.getContentDescription()).trim();
            if (!d.isEmpty() && !out.contains(d)) {
                out.add(d);
            }
            collectDescendantLabels(child, out, depth + 1);
        }
    }

    private void walk(AccessibilityNodeInfo node, Snapshot snap, int parent) {
        final int index = snap.nodes.size();
        final List<String> childLabels = new ArrayList<>();
        if (node.isClickable()) {
            collectDescendantLabels(node, childLabels, 0);
        }
        if (node.isEditable()) {
            final String hint = str(node.getHintText()).trim();
            if (!hint.isEmpty() && !childLabels.contains(hint)) {
                childLabels.add(hint);
            }
        }
        snap.nodes.add(new ActionIdentity.Node(
                str(node.getPackageName()),
                str(node.getText()),
                str(node.getContentDescription()),
                childLabels,
                bounds(node, snap.width, snap.height),
                node.isClickable(),
                node.isEnabled(),
                node.isScrollable(),
                node.isPassword(),
                node.isEditable(),
                node.isFocusable(),
                str(node.getViewIdResourceName())));
        snap.refs.add(node);
        snap.parents.add(parent);
        final int count = node.getChildCount();
        for (int i = 0; i < count; i++) {
            final AccessibilityNodeInfo child = Build.VERSION.SDK_INT >= 33
                    ? node.getChild(i, TreeDumper.DEFAULT_PREFETCH)
                    : node.getChild(i);
            if (child == null || !child.isVisibleToUser()) {
                continue;
            }
            walk(child, snap, index);
        }
    }

    private static String bounds(AccessibilityNodeInfo node, int width, int height) {
        final Rect rect = new Rect();
        node.getBoundsInScreen(rect);
        if (width > 0 && height > 0) {
            rect.intersect(0, 0, width, height);
        }
        return "[" + rect.left + "," + rect.top + "][" + rect.right + "," + rect.bottom + "]";
    }

    private static String str(CharSequence cs) {
        return cs == null ? "" : cs.toString();
    }

    private static final class Snapshot {
        String pkg = "";
        String error;
        int width;
        int height;
        final List<ActionIdentity.Node> nodes = new ArrayList<>();
        final List<AccessibilityNodeInfo> refs = new ArrayList<>();
        final List<Integer> parents = new ArrayList<>();
    }
}
