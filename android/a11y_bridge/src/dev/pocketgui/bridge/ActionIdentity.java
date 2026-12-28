package dev.pocketgui.bridge;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Pure identity checks for native actions. Hybrid requires a unique package + label + bounds
 * match in the active window; duplicates, stale bounds and mixed packages never dispatch.
 */
final class ActionIdentity {
    static final class Node {
        final String pkg;
        final String text;
        final String desc;
        final List<String> childLabels;
        final String bounds;
        final boolean clickable;
        final boolean enabled;
        final boolean scrollable;
        final boolean password;
        final boolean editable;
        final boolean focusable;

        Node(String pkg, String text, String desc, String bounds, boolean clickable,
                boolean enabled, boolean scrollable, boolean password) {
            this(pkg, text, desc, Collections.<String>emptyList(), bounds, clickable, enabled,
                    scrollable, password, false, false);
        }

        Node(String pkg, String text, String desc, List<String> childLabels, String bounds,
                boolean clickable, boolean enabled, boolean scrollable, boolean password) {
            this(pkg, text, desc, childLabels, bounds, clickable, enabled, scrollable, password,
                    false, false);
        }

        Node(String pkg, String text, String desc, List<String> childLabels, String bounds,
                boolean clickable, boolean enabled, boolean scrollable, boolean password,
                boolean editable, boolean focusable) {
            this.pkg = pkg == null ? "" : pkg;
            this.text = text == null ? "" : text;
            this.desc = desc == null ? "" : desc;
            this.childLabels = childLabels == null
                    ? Collections.<String>emptyList()
                    : Collections.unmodifiableList(new ArrayList<>(childLabels));
            this.bounds = bounds == null ? "" : bounds;
            this.clickable = clickable;
            this.enabled = enabled;
            this.scrollable = scrollable;
            this.password = password;
            this.editable = editable;
            this.focusable = focusable;
        }

        boolean labelled(String label) {
            return label.equals(text) || label.equals(desc) || childLabels.contains(label);
        }
    }

    static final class Decision {
        final boolean ok;
        final String error;
        final int index;

        Decision(boolean ok, String error, int index) {
            this.ok = ok;
            this.error = error;
            this.index = index;
        }

        static Decision fail(String error) {
            return new Decision(false, error, -1);
        }

        static Decision hit(int index) {
            return new Decision(true, null, index);
        }
    }

    private ActionIdentity() {
    }

    static boolean validActionId(String id) {
        if (id == null || id.length() < 8 || id.length() > 64) {
            return false;
        }
        for (int i = 0; i < id.length(); i++) {
            final char c = id.charAt(i);
            if (!(c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9'
                    || c == '.' || c == '_' || c == '-')) {
                return false;
            }
        }
        return true;
    }

    static String mixedWindow(List<Node> nodes, String expectedPkg) {
        String seen = expectedPkg == null ? "" : expectedPkg;
        for (Node node : nodes) {
            if (node.pkg.isEmpty()) {
                continue;
            }
            if (seen.isEmpty()) {
                seen = node.pkg;
            } else if (!seen.equals(node.pkg)) {
                return "mixed_window";
            }
        }
        if (expectedPkg != null && !expectedPkg.isEmpty() && !seen.isEmpty() && !expectedPkg.equals(seen)) {
            return "package_mismatch";
        }
        return null;
    }

    static Decision uniqueClick(List<Node> nodes, String pkg, String label, String bounds) {
        if (pkg == null || pkg.isEmpty() || label == null || label.isEmpty()
                || bounds == null || bounds.isEmpty()) {
            return Decision.fail("missing_identity");
        }
        final String mixed = mixedWindow(nodes, pkg);
        if (mixed != null) {
            return Decision.fail(mixed);
        }
        final List<Integer> clickableHits = new ArrayList<>();
        final List<Integer> passiveHits = new ArrayList<>();
        for (int i = 0; i < nodes.size(); i++) {
            final Node node = nodes.get(i);
            if (pkg.equals(node.pkg) && node.labelled(label)) {
                if (node.clickable) {
                    clickableHits.add(i);
                } else {
                    passiveHits.add(i);
                }
            }
        }
        final List<Integer> hits = !clickableHits.isEmpty() ? clickableHits : passiveHits;
        if (hits.isEmpty()) {
            return Decision.fail("target_missing");
        }
        if (hits.size() != 1) {
            return Decision.fail("ambiguous_target");
        }
        final Node node = nodes.get(hits.get(0));
        if (!bounds.equals(node.bounds)) {
            return Decision.fail("stale_control");
        }
        if (node.password) {
            return Decision.fail("password_blocked");
        }
        if (!node.enabled) {
            return Decision.fail("not_enabled");
        }
        if (!node.clickable) {
            return Decision.fail("not_clickable");
        }
        return Decision.hit(hits.get(0));
    }

    static Decision uniqueEditable(List<Node> nodes, String pkg, String label, String bounds) {
        return uniqueCapable(nodes, pkg, label, bounds, true, false);
    }

    static Decision uniqueFocusable(List<Node> nodes, String pkg, String label, String bounds) {
        return uniqueCapable(nodes, pkg, label, bounds, false, true);
    }

    /** Unique labelled node that can receive set_text or focus. Clickable is not required. */
    private static Decision uniqueCapable(List<Node> nodes, String pkg, String label, String bounds,
            boolean requireEditable, boolean requireFocusable) {
        if (pkg == null || pkg.isEmpty() || label == null || label.isEmpty()
                || bounds == null || bounds.isEmpty()) {
            return Decision.fail("missing_identity");
        }
        final String mixed = mixedWindow(nodes, pkg);
        if (mixed != null) {
            return Decision.fail(mixed);
        }
        final List<Integer> preferred = new ArrayList<>();
        final List<Integer> labelled = new ArrayList<>();
        for (int i = 0; i < nodes.size(); i++) {
            final Node node = nodes.get(i);
            if (!pkg.equals(node.pkg) || !node.labelled(label)) {
                continue;
            }
            labelled.add(i);
            if (requireEditable && node.editable) {
                preferred.add(i);
            } else if (requireFocusable && (node.focusable || node.editable || node.clickable)) {
                preferred.add(i);
            }
        }
        final List<Integer> hits = !preferred.isEmpty() ? preferred : labelled;
        if (hits.isEmpty()) {
            return Decision.fail("target_missing");
        }
        if (hits.size() != 1) {
            return Decision.fail("ambiguous_target");
        }
        final Node node = nodes.get(hits.get(0));
        if (!bounds.equals(node.bounds)) {
            return Decision.fail("stale_control");
        }
        if (node.password) {
            return Decision.fail("password_blocked");
        }
        if (!node.enabled) {
            return Decision.fail("not_enabled");
        }
        if (requireEditable && !node.editable) {
            return Decision.fail("not_editable");
        }
        if (requireFocusable && !node.focusable && !node.editable && !node.clickable) {
            return Decision.fail("not_focusable");
        }
        return Decision.hit(hits.get(0));
    }

    static Decision uniqueScroll(List<Node> nodes, String pkg, String label, String bounds) {
        if (pkg == null || pkg.isEmpty()) {
            return Decision.fail("missing_identity");
        }
        final String mixed = mixedWindow(nodes, pkg);
        if (mixed != null) {
            return Decision.fail(mixed);
        }
        final List<Integer> hits = new ArrayList<>();
        for (int i = 0; i < nodes.size(); i++) {
            final Node node = nodes.get(i);
            if (!pkg.equals(node.pkg) || !node.scrollable || !node.enabled) {
                continue;
            }
            if (label != null && !label.isEmpty() && !node.labelled(label)) {
                continue;
            }
            if (bounds != null && !bounds.isEmpty() && !bounds.equals(node.bounds)) {
                continue;
            }
            hits.add(i);
        }
        if (hits.isEmpty()) {
            return Decision.fail("target_missing");
        }
        if (hits.size() != 1) {
            return Decision.fail("ambiguous_target");
        }
        return Decision.hit(hits.get(0));
    }

    /** Remembers completed action ids so a retried socket write cannot click twice. */
    static final class Ledger {
        private static final int CAP = 64;
        private final LinkedHashMap<String, String> done = new LinkedHashMap<String, String>() {
            @Override
            protected boolean removeEldestEntry(Map.Entry<String, String> eldest) {
                return size() > CAP;
            }
        };

        synchronized String seen(String actionId) {
            return done.get(actionId);
        }

        synchronized void remember(String actionId, String resultJson) {
            done.put(actionId, resultJson);
        }
    }
}
