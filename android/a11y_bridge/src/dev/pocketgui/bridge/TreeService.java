package dev.pocketgui.bridge;

import android.accessibilityservice.AccessibilityService;
import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.os.Build;
import android.os.SystemClock;
import android.view.accessibility.AccessibilityEvent;

/**
 * Accessibility bridge: exposes the UI tree and executes identity-checked node actions.
 * It declares no gesture capability and never injects raw coordinates.
 */
public final class TreeService extends AccessibilityService {
    private static volatile boolean connected;

    private final Object eventLock = new Object();
    private final Object dumpLock = new Object();
    private long eventSeq;
    private long lastEventUptime;
    private volatile long connectedAtUptime;
    private BridgeServer server;
    private final ActionIdentity.Ledger actionLedger = new ActionIdentity.Ledger();
    private static final int FG_ID = 1;
    private static final String FG_CHANNEL = "pocketgui_bridge";

    static boolean isConnected() {
        return connected;
    }

    @Override
    protected void onServiceConnected() {
        connectedAtUptime = SystemClock.uptimeMillis();
        synchronized (eventLock) {
            lastEventUptime = connectedAtUptime;
        }
        stopServer();
        startBridgeForeground();
        startKeepAlive();
        server = new BridgeServer(this);
        server.start();
        connected = true;
    }

    /** HyperOS freezes cached accessibility processes while a third-party app is foreground. */
    private void startBridgeForeground() {
        if (Build.VERSION.SDK_INT >= 26) {
            final NotificationManager nm = getSystemService(NotificationManager.class);
            if (nm != null && nm.getNotificationChannel(FG_CHANNEL) == null) {
                nm.createNotificationChannel(new NotificationChannel(
                        FG_CHANNEL, "PocketGUI Bridge", NotificationManager.IMPORTANCE_LOW));
            }
        }
        final Notification.Builder b = Build.VERSION.SDK_INT >= 26
                ? new Notification.Builder(this, FG_CHANNEL)
                : new Notification.Builder(this);
        final Notification notification = b
                .setContentTitle("PocketGUI Bridge")
                .setContentText("只读控件树，仅响应 USB 调试连接")
                .setSmallIcon(android.R.drawable.ic_menu_view)
                .setOngoing(true)
                .build();
        try {
            if (Build.VERSION.SDK_INT >= 34) {
                startForeground(FG_ID, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE);
            } else {
                startForeground(FG_ID, notification);
            }
        } catch (RuntimeException e) {
            android.util.Log.w("PocketGuiBridge", "startForeground failed", e);
        }
    }

    private void stopBridgeForeground() {
        try {
            stopForeground(true);
        } catch (RuntimeException ignored) {
            // Service already torn down.
        }
    }

    /** Must stay O(1): apps with continuous animation deliver a steady stream of these. */
    @Override
    public void onAccessibilityEvent(AccessibilityEvent event) {
        synchronized (eventLock) {
            eventSeq++;
            lastEventUptime = SystemClock.uptimeMillis();
            eventLock.notifyAll();
        }
    }

    @Override
    public void onInterrupt() {
    }

    @Override
    public boolean onUnbind(Intent intent) {
        connected = false;
        stopServer();
        stopKeepAlive();
        stopBridgeForeground();
        return false;
    }

    @Override
    public void onDestroy() {
        connected = false;
        stopServer();
        stopKeepAlive();
        stopBridgeForeground();
        super.onDestroy();
    }

    private void startKeepAlive() {
        try {
            final Intent intent = new Intent(this, KeepAliveService.class);
            if (Build.VERSION.SDK_INT >= 26) {
                startForegroundService(intent);
            } else {
                startService(intent);
            }
        } catch (RuntimeException e) {
            android.util.Log.w("PocketGuiBridge", "KeepAlive start failed", e);
        }
    }

    private void stopKeepAlive() {
        try {
            stopService(new Intent(this, KeepAliveService.class));
        } catch (RuntimeException ignored) {
            // Service already gone.
        }
    }

    private synchronized void stopServer() {
        if (server != null) {
            server.stop();
            server = null;
        }
    }

    /** One walk at a time: concurrent walks would clear each other's node cache. */
    TreeDumper.Result dump(boolean allWindows, boolean fresh, int maxNodes, long budgetMs, int prefetch) {
        synchronized (dumpLock) {
            return new TreeDumper(this, allWindows, fresh, maxNodes, budgetMs, prefetch).dump();
        }
    }

    ActionExecutor.Outcome click(String pkg, String label, String bounds, boolean nonEditable,
            String actionId, long timeoutMs, boolean readback)
            throws org.json.JSONException, InterruptedException {
        synchronized (dumpLock) {
            return new ActionExecutor(this, actionLedger)
                    .click(pkg, label, bounds, nonEditable, actionId, timeoutMs, readback);
        }
    }

    ActionExecutor.Outcome scroll(String pkg, String label, String bounds, String direction,
            boolean innermost, String actionId, long timeoutMs, boolean readback)
            throws org.json.JSONException, InterruptedException {
        synchronized (dumpLock) {
            return new ActionExecutor(this, actionLedger)
                    .scroll(pkg, label, bounds, direction, innermost, actionId, timeoutMs, readback);
        }
    }

    ActionExecutor.Outcome back(String pkg, String actionId, long timeoutMs, boolean readback)
            throws org.json.JSONException, InterruptedException {
        synchronized (dumpLock) {
            return new ActionExecutor(this, actionLedger).back(pkg, actionId, timeoutMs, readback);
        }
    }

    ActionExecutor.Outcome focus(String pkg, String label, String rid, String bounds,
            String actionId, long timeoutMs, boolean readback)
            throws org.json.JSONException, InterruptedException {
        synchronized (dumpLock) {
            return new ActionExecutor(this, actionLedger)
                    .focus(pkg, label, rid, bounds, actionId, timeoutMs, readback);
        }
    }

    ActionExecutor.Outcome setText(String pkg, String label, String rid, String bounds,
            String text, String actionId, long timeoutMs, boolean readback)
            throws org.json.JSONException, InterruptedException {
        synchronized (dumpLock) {
            return new ActionExecutor(this, actionLedger)
                    .setText(pkg, label, rid, bounds, text, actionId, timeoutMs, readback);
        }
    }

    ActionExecutor.Outcome imeEnter(String pkg, String label, String rid, String bounds,
            String actionId, long timeoutMs, boolean readback)
            throws org.json.JSONException, InterruptedException {
        synchronized (dumpLock) {
            return new ActionExecutor(this, actionLedger)
                    .imeEnter(pkg, label, rid, bounds, actionId, timeoutMs, readback);
        }
    }

    long connectedAtUptime() {
        return connectedAtUptime;
    }

    long eventSeq() {
        synchronized (eventLock) {
            return eventSeq;
        }
    }

    long lastEventAgeMs() {
        synchronized (eventLock) {
            return SystemClock.uptimeMillis() - lastEventUptime;
        }
    }

    /** Blocks until a UI event newer than {@code since} has arrived. Returns false on timeout. */
    boolean waitEvent(long since, long timeoutMs) throws InterruptedException {
        final long deadline = SystemClock.uptimeMillis() + timeoutMs;
        synchronized (eventLock) {
            while (eventSeq <= since) {
                final long remaining = deadline - SystemClock.uptimeMillis();
                if (remaining <= 0) {
                    return false;
                }
                eventLock.wait(remaining);
            }
            return true;
        }
    }

    /** Blocks until no UI event has arrived for {@code quietMs}. Returns false on timeout. */
    boolean waitIdle(long quietMs, long timeoutMs) throws InterruptedException {
        final long deadline = SystemClock.uptimeMillis() + timeoutMs;
        synchronized (eventLock) {
            while (true) {
                final long now = SystemClock.uptimeMillis();
                final long quietFor = now - lastEventUptime;
                if (quietFor >= quietMs) {
                    return true;
                }
                if (now >= deadline) {
                    return false;
                }
                eventLock.wait(Math.max(1, Math.min(quietMs - quietFor, deadline - now)));
            }
        }
    }
}
