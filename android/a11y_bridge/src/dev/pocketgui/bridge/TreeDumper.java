package dev.pocketgui.bridge;

import android.accessibilityservice.AccessibilityService;
import android.graphics.Point;
import android.graphics.Rect;
import android.hardware.display.DisplayManager;
import android.os.Build;
import android.os.SystemClock;
import android.view.Display;
import android.view.accessibility.AccessibilityNodeInfo;
import android.view.accessibility.AccessibilityWindowInfo;

import java.nio.charset.StandardCharsets;
import java.util.List;

/**
 * Serialises the live accessibility tree in the same XML dialect as `uiautomator dump`, so the
 * existing Python parser needs no changes.
 *
 * Unlike the CLI this never waits for the UI to go idle, which is what makes `uiautomator dump`
 * time out on screens with continuous animation.
 *
 * One instance per dump; not thread-safe.
 */
final class TreeDumper {
    /** Hybrid descendant prefetch that a following request may not cut short (API 33+). */
    static final int DEFAULT_PREFETCH = 0x04 | 0x20;
    private static final int MAX_DEPTH = 200;

    static final class Result {
        byte[] xml = new byte[0];
        String error;
        String pkg = "";
        int nodes;
        int windows;
        int nullChildren;
        int invisibleSkipped;
        boolean truncated;
        int rotation;
        int width;
        int height;
        double ms;
    }

    private final AccessibilityService svc;
    private final boolean allWindows;
    private final boolean fresh;
    private final int maxNodes;
    private final long budgetMs;
    private final int prefetch;

    private final Result res = new Result();
    private final Rect rect = new Rect();
    private XmlOut out;
    private long deadline;

    TreeDumper(AccessibilityService svc, boolean allWindows, boolean fresh, int maxNodes, long budgetMs,
            int prefetch) {
        this.svc = svc;
        this.allWindows = allWindows;
        this.fresh = fresh;
        this.maxNodes = maxNodes;
        this.budgetMs = budgetMs;
        this.prefetch = prefetch;
    }

    Result dump() {
        final long t0 = SystemClock.elapsedRealtimeNanos();
        try {
            run();
        } catch (RuntimeException e) {
            // Nodes can vanish mid-walk; report it instead of returning a tree with a hole in it.
            res.error = "exception:" + e.getClass().getSimpleName();
            res.xml = new byte[0];
        }
        res.ms = (SystemClock.elapsedRealtimeNanos() - t0) / 1e6;
        return res;
    }

    private void run() {
        deadline = SystemClock.uptimeMillis() + budgetMs;
        readDisplay();

        // The node cache is only as current as the events this service has been delivered. Dropping it
        // makes the snapshot reflect the screen now; prefetching then refills it in large batches.
        if (fresh && Build.VERSION.SDK_INT >= 33) {
            svc.clearCache();
        }

        out = new XmlOut(64 * 1024);
        out.raw("<?xml version='1.0' encoding='UTF-8' standalone='yes' ?><hierarchy");
        out.attr("rotation", res.rotation);
        out.raw(">");

        if (allWindows) {
            // Front-most first. Lets the caller see overlays, the keyboard and system bars.
            final List<AccessibilityWindowInfo> windows = svc.getWindows();
            int index = 0;
            for (AccessibilityWindowInfo w : windows) {
                final AccessibilityNodeInfo root =
                        Build.VERSION.SDK_INT >= 33 ? w.getRoot(prefetch) : w.getRoot();
                if (root == null) {
                    continue;
                }
                if (w.isActive()) {
                    res.pkg = str(root.getPackageName());
                }
                res.windows++;
                node(root, index++, 0, w);
            }
        } else {
            // Same scope as `uiautomator dump`: the window the user is interacting with.
            final AccessibilityNodeInfo root = Build.VERSION.SDK_INT >= 33
                    ? svc.getRootInActiveWindow(prefetch)
                    : svc.getRootInActiveWindow();
            if (root != null) {
                res.pkg = str(root.getPackageName());
                res.windows = 1;
                node(root, 0, 0, null);
            }
        }

        if (res.windows == 0) {
            res.error = "no_root";
            return;
        }
        out.raw("</hierarchy>");
        res.xml = out.toString().getBytes(StandardCharsets.UTF_8);
    }

    private void readDisplay() {
        final DisplayManager dm = (DisplayManager) svc.getSystemService(android.content.Context.DISPLAY_SERVICE);
        final Display display = dm.getDisplay(Display.DEFAULT_DISPLAY);
        final Point size = new Point();
        display.getRealSize(size);
        res.width = size.x;
        res.height = size.y;
        res.rotation = display.getRotation();
    }

    private void node(AccessibilityNodeInfo n, int index, int depth, AccessibilityWindowInfo window) {
        res.nodes++;
        out.raw("<node");
        out.attr("index", index);
        out.attr("text", n.getText());
        out.attr("resource-id", n.getViewIdResourceName());
        out.attr("class", n.getClassName());
        out.attr("package", n.getPackageName());
        out.attr("content-desc", n.getContentDescription());
        out.attr("checkable", n.isCheckable());
        out.attr("checked", n.isChecked());
        out.attr("clickable", n.isClickable());
        out.attr("enabled", n.isEnabled());
        out.attr("focusable", n.isFocusable());
        out.attr("focused", n.isFocused());
        out.attr("scrollable", n.isScrollable());
        out.attr("long-clickable", n.isLongClickable());
        out.attr("password", n.isPassword());
        out.attr("selected", n.isSelected());
        out.attr("editable", n.isEditable());
        bounds(n);
        out.attr("drawing-order", n.getDrawingOrder());
        out.attr("hint", n.getHintText());
        if (window != null) {
            out.attr("window-id", window.getId());
            out.attr("window-type", window.getType());
            out.attr("window-layer", window.getLayer());
            out.attr("window-active", window.isActive());
        }
        out.raw(">");

        final int count = n.getChildCount();
        for (int i = 0; i < count; i++) {
            if (res.nodes >= maxNodes || depth >= MAX_DEPTH || SystemClock.uptimeMillis() > deadline) {
                res.truncated = true;
                break;
            }
            final AccessibilityNodeInfo child =
                    Build.VERSION.SDK_INT >= 33 ? n.getChild(i, prefetch) : n.getChild(i);
            if (child == null) {
                res.nullChildren++;
                continue;
            }
            // uiautomator omits these too; keeping the child index makes the two dumps line up.
            if (!child.isVisibleToUser()) {
                res.invisibleSkipped++;
                continue;
            }
            node(child, i, depth + 1, null);
        }
        out.raw("</node>");
    }

    /** Screen bounds clipped to the display, formatted as [left,top][right,bottom]. */
    private void bounds(AccessibilityNodeInfo n) {
        n.getBoundsInScreen(rect);
        // Leaves the rect untouched when it lies wholly off screen, as uiautomator does.
        rect.intersect(0, 0, res.width, res.height);
        out.raw(" bounds=\"[").raw(Integer.toString(rect.left)).raw(",").raw(Integer.toString(rect.top))
                .raw("][").raw(Integer.toString(rect.right)).raw(",").raw(Integer.toString(rect.bottom))
                .raw("]\"");
    }

    private static String str(CharSequence cs) {
        return cs == null ? "" : cs.toString();
    }
}
