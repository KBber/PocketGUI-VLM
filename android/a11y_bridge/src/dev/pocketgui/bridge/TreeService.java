package dev.pocketgui.bridge;

import android.accessibilityservice.AccessibilityService;
import android.content.Intent;
import android.os.SystemClock;
import android.view.accessibility.AccessibilityEvent;

/**
 * Read-only accessibility service: exposes the UI tree and a change counter to the computer over the
 * bridge socket. It declares no gesture capability and performs no actions on nodes.
 */
public final class TreeService extends AccessibilityService {
    private static volatile boolean connected;

    private final Object eventLock = new Object();
    private final Object dumpLock = new Object();
    private long eventSeq;
    private long lastEventUptime;
    private volatile long connectedAtUptime;
    private BridgeServer server;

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
        server = new BridgeServer(this);
        server.start();
        connected = true;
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
        return false;
    }

    @Override
    public void onDestroy() {
        connected = false;
        stopServer();
        super.onDestroy();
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
