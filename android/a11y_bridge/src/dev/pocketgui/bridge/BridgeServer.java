package dev.pocketgui.bridge;

import android.net.LocalServerSocket;
import android.net.LocalSocket;
import android.net.LocalSocketAddress;
import android.os.Build;
import android.os.Process;
import android.os.SystemClock;
import android.util.Log;

import org.json.JSONException;
import org.json.JSONObject;

import java.io.BufferedInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.SynchronousQueue;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;

/**
 * Serves the bridge protocol on an abstract Unix socket, reached from the computer with
 * `adb forward tcp:PORT localabstract:pocketgui_a11y`.
 *
 * Abstract sockets have no file permissions, so any app on the phone can connect. Peers are therefore
 * authenticated by kernel-reported UID: only adbd (shell) and root are served, which keeps the trust
 * boundary at "whoever already has USB debugging".
 *
 * Protocol, UTF-8, any number of requests per connection:
 *   request:  COMMAND [key=value ...] LF
 *   response: one-line JSON object LF, then exactly `len` body bytes (the JSON carries `len`)
 *
 * Each accepted connection is handled on its own thread. Ping stays on that thread so one stalled
 * write cannot queue every later ping behind a shared worker. Dump still takes {@code dumpLock}.
 */
final class BridgeServer implements Runnable {
    static final String SOCKET_NAME = "pocketgui_a11y";
    static final int PROTOCOL = 1;

    private static final String TAG = "PocketGuiBridge";
    private static final int UID_ROOT = 0;
    private static final int UID_SHELL = 2000;
    private static final int MAX_REQUEST_BYTES = 4096;
    private static final long MAX_ACTION_TIMEOUT_MS = 5_000;
    private static final int MAX_CONNECTIONS = 8;
    private static final int FIRST_READ_TIMEOUT_MS = 3_000;
    private static final int READ_TIMEOUT_MS = 15_000;
    /** After a reply the Python client closes; do not keep the socket for a second command. */
    private static final int NEXT_READ_TIMEOUT_MS = 400;
    private static final int WRITE_STALL_MS = 3_000;
    private static final int IDLE_TIMEOUT_MS = 2_000;
    private static final int WATCHDOG_PERIOD_MS = 500;
    private static final long MAX_WAIT_MS = 30_000;
    private static final long MAX_DUMP_BUDGET_MS = 10_000;
    private static final int MAX_NODES_CAP = 20_000;

    private final TreeService svc;
    /** One thread per live connection; ping never leaves this thread. */
    private final ExecutorService connections = new ThreadPoolExecutor(
            0, MAX_CONNECTIONS, 30, TimeUnit.SECONDS, new SynchronousQueue<Runnable>(),
            Executors.defaultThreadFactory(), new ThreadPoolExecutor.AbortPolicy());
    private final Thread acceptor = new Thread(this, "pocketgui-accept");
    private final Thread watchdog = new Thread(new Runnable() {
        @Override
        public void run() {
            watch();
        }
    }, "pocketgui-watch");
    private final Object liveLock = new Object();
    private final LinkedHashMap<LocalSocket, Session> live = new LinkedHashMap<>();
    private volatile boolean running = true;
    private volatile LocalServerSocket server;

    BridgeServer(TreeService svc) {
        this.svc = svc;
    }

    void start() {
        acceptor.start();
        watchdog.start();
    }

    void stop() {
        running = false;
        // Closing a LocalServerSocket does not wake a thread blocked in accept(); a connection does.
        try (LocalSocket wake = new LocalSocket()) {
            wake.connect(new LocalSocketAddress(SOCKET_NAME));
        } catch (IOException ignored) {
            // Nothing was listening.
        }
        closeServer();
        closeAllClients();
        connections.shutdownNow();
        watchdog.interrupt();
    }

    @Override
    public void run() {
        final LocalServerSocket s = bind();
        if (s == null) {
            return;
        }
        server = s;
        while (running) {
            final LocalSocket client;
            try {
                client = s.accept();
            } catch (IOException e) {
                if (running) {
                    Log.w(TAG, "accept failed", e);
                }
                break;
            }
            if (!running) {
                close(client);
                break;
            }
            evictIfFull();
            final Session session = track(client);
            try {
                connections.execute(new Runnable() {
                    @Override
                    public void run() {
                        serve(session);
                    }
                });
            } catch (RejectedExecutionException e) {
                Log.w(TAG, "dropping connection: pool full");
                untrack(client);
                close(client);
            }
        }
        closeServer();
        closeAllClients();
    }

    /** The name can stay taken for a moment when the service is rebound inside a live process. */
    private LocalServerSocket bind() {
        for (int attempt = 0; running && attempt < 20; attempt++) {
            try {
                return new LocalServerSocket(SOCKET_NAME);
            } catch (IOException e) {
                SystemClock.sleep(250);
            }
        }
        Log.e(TAG, "could not bind " + SOCKET_NAME);
        return null;
    }

    private void serve(Session session) {
        final LocalSocket client = session.socket;
        try {
            final int uid = client.getPeerCredentials().getUid();
            if (uid != UID_SHELL && uid != UID_ROOT) {
                if (uid != Process.myUid()) {
                    Log.w(TAG, "rejected peer uid " + uid);
                }
                return;
            }
            client.setSoTimeout(FIRST_READ_TIMEOUT_MS);
            final InputStream in = new BufferedInputStream(client.getInputStream());
            final OutputStream out = client.getOutputStream();
            String line = readLine(in);
            boolean first = true;
            while (running && line != null) {
                session.touch();
                if (first) {
                    client.setSoTimeout(READ_TIMEOUT_MS);
                    first = false;
                }
                final long t0 = SystemClock.uptimeMillis();
                session.handling = true;
                final Reply reply;
                try {
                    reply = handle(line.trim());
                } finally {
                    session.handling = false;
                }
                reply.meta.put("queue_ms", 0);
                reply.meta.put("handle_ms", SystemClock.uptimeMillis() - t0);
                reply.meta.put("lane", line.trim().startsWith("ping") ? "conn" : "work");
                reply.meta.put("len", reply.body.length);
                session.writingSince = SystemClock.uptimeMillis();
                try {
                    out.write((reply.meta.toString() + "\n").getBytes(StandardCharsets.UTF_8));
                    out.write(reply.body);
                    out.flush();
                } finally {
                    session.writingSince = 0;
                    session.touch();
                }
                if ("ping".equals(reply.meta.optString("cmd"))) {
                    Log.i(TAG, "ping handle_ms=" + reply.meta.optLong("handle_ms")
                            + " seq=" + reply.meta.optLong("seq")
                            + " live=" + liveCount());
                } else if ("dump".equals(reply.meta.optString("cmd"))) {
                    Log.i(TAG, "dump ok=" + reply.meta.optBoolean("ok")
                            + " nodes=" + reply.meta.optInt("nodes")
                            + " walk_ms=" + reply.meta.opt("ms")
                            + " handle_ms=" + reply.meta.optLong("handle_ms"));
                }
                // One-shot clients close after the reply. A short wait drops leftover sockets
                // instead of holding a pool thread until READ_TIMEOUT_MS.
                client.setSoTimeout(NEXT_READ_TIMEOUT_MS);
                try {
                    line = readLine(in);
                } catch (IOException e) {
                    break;
                }
            }
        } catch (IOException | JSONException e) {
            Log.d(TAG, "connection ended: " + e);
        } finally {
            untrack(client);
            close(client);
        }
    }

    private void watch() {
        while (running) {
            SystemClock.sleep(WATCHDOG_PERIOD_MS);
            final long now = SystemClock.uptimeMillis();
            final ArrayList<LocalSocket> stale = new ArrayList<>();
            synchronized (liveLock) {
                for (Session session : live.values()) {
                    final boolean writeStuck = session.writingSince > 0
                            && now - session.writingSince > WRITE_STALL_MS;
                    final boolean idleStuck = !session.handling
                            && session.writingSince == 0
                            && now - session.lastActivity > IDLE_TIMEOUT_MS;
                    if (writeStuck || idleStuck) {
                        stale.add(session.socket);
                    }
                }
            }
            for (LocalSocket socket : stale) {
                Log.w(TAG, "closing stalled connection");
                close(socket);
            }
        }
    }

    private Session track(LocalSocket client) {
        final Session session = new Session(client);
        synchronized (liveLock) {
            live.put(client, session);
        }
        return session;
    }

    private void untrack(LocalSocket client) {
        synchronized (liveLock) {
            live.remove(client);
        }
    }

    private int liveCount() {
        synchronized (liveLock) {
            return live.size();
        }
    }

    private void evictIfFull() {
        LocalSocket victim = null;
        synchronized (liveLock) {
            if (live.size() < MAX_CONNECTIONS) {
                return;
            }
            Session idle = null;
            Session oldest = null;
            for (Session session : live.values()) {
                if (oldest == null) {
                    oldest = session;
                }
                if (!session.handling && session.writingSince == 0) {
                    idle = session;
                    break;
                }
            }
            final Session drop = idle != null ? idle : oldest;
            if (drop != null) {
                victim = drop.socket;
                live.remove(victim);
            }
        }
        if (victim != null) {
            Log.w(TAG, "evicting leftover connection");
            close(victim);
        }
    }

    private void closeAllClients() {
        final ArrayList<LocalSocket> sockets;
        synchronized (liveLock) {
            sockets = new ArrayList<>(live.keySet());
            live.clear();
        }
        for (LocalSocket socket : sockets) {
            close(socket);
        }
    }

    private static final class Session {
        final LocalSocket socket;
        volatile long lastActivity = SystemClock.uptimeMillis();
        volatile long writingSince;
        volatile boolean handling;

        Session(LocalSocket socket) {
            this.socket = socket;
        }

        void touch() {
            lastActivity = SystemClock.uptimeMillis();
        }
    }

    private static final class Reply {
        final JSONObject meta = new JSONObject();
        byte[] body = new byte[0];
    }

    private Reply handle(String line) throws JSONException {
        final String[] parts = line.split("\\s+");
        final String cmd = parts[0];
        final Map<String, String> args = new HashMap<>();
        for (int i = 1; i < parts.length; i++) {
            final int eq = parts[i].indexOf('=');
            if (eq > 0) {
                args.put(parts[i].substring(0, eq), decode(parts[i].substring(eq + 1)));
            }
        }

        final Reply reply = new Reply();
        final JSONObject meta = reply.meta;
        meta.put("v", PROTOCOL);
        meta.put("cmd", cmd);
        meta.put("ok", true);
        try {
            switch (cmd) {
                case "ping":
                    meta.put("api", Build.VERSION.SDK_INT);
                    meta.put("pid", Process.myPid());
                    meta.put("uptime_ms", SystemClock.uptimeMillis() - svc.connectedAtUptime());
                    break;
                case "dump":
                    dump(args, reply);
                    break;
                case "click":
                    act(svc.click(args.get("pkg"), args.get("label"), args.get("bounds"),
                            "1".equals(args.get("non_editable")), args.get("action_id"),
                            num(args, "timeout_ms", 2000, 50, MAX_ACTION_TIMEOUT_MS),
                            !"0".equals(args.get("readback"))), reply);
                    break;
                case "scroll":
                    act(svc.scroll(args.get("pkg"), args.get("label"), args.get("bounds"),
                            args.get("dir"),
                            "1".equals(args.get("outward")) ? ActionIdentity.OUTWARD
                                    : "1".equals(args.get("innermost")) ? ActionIdentity.INNERMOST
                                    : ActionIdentity.UNNESTED,
                            args.get("action_id"),
                            num(args, "timeout_ms", 2000, 50, MAX_ACTION_TIMEOUT_MS),
                            !"0".equals(args.get("readback"))), reply);
                    break;
                case "back":
                    act(svc.back(args.get("pkg"), args.get("action_id"),
                            num(args, "timeout_ms", 2000, 50, MAX_ACTION_TIMEOUT_MS),
                            !"0".equals(args.get("readback"))), reply);
                    break;
                case "focus":
                    act(svc.focus(args.get("pkg"), args.get("label"), args.get("rid"),
                            args.get("bounds"), args.get("action_id"),
                            num(args, "timeout_ms", 2000, 50, MAX_ACTION_TIMEOUT_MS),
                            !"0".equals(args.get("readback"))), reply);
                    break;
                case "set_text":
                    act(svc.setText(args.get("pkg"), args.get("label"), args.get("rid"),
                            args.get("bounds"), args.get("text"), args.get("action_id"),
                            num(args, "timeout_ms", 2000, 50, MAX_ACTION_TIMEOUT_MS),
                            !"0".equals(args.get("readback"))), reply);
                    break;
                case "ime_enter":
                    act(svc.imeEnter(args.get("pkg"), args.get("label"), args.get("rid"),
                            args.get("bounds"), args.get("action_id"),
                            num(args, "timeout_ms", 2000, 50, MAX_ACTION_TIMEOUT_MS),
                            !"0".equals(args.get("readback"))), reply);
                    break;
                case "wait_event": {
                    final long since = num(args, "since", -1, -1, Long.MAX_VALUE);
                    final long timeout = num(args, "timeout_ms", 1000, 0, MAX_WAIT_MS);
                    meta.put("changed", svc.waitEvent(since, timeout));
                    break;
                }
                case "wait_idle": {
                    final long quiet = num(args, "quiet_ms", 300, 0, MAX_WAIT_MS);
                    final long timeout = num(args, "timeout_ms", 3000, 0, MAX_WAIT_MS);
                    final long t0 = SystemClock.uptimeMillis();
                    meta.put("idle", svc.waitIdle(quiet, timeout));
                    meta.put("waited_ms", SystemClock.uptimeMillis() - t0);
                    break;
                }
                default:
                    meta.put("ok", false);
                    meta.put("error", "unknown_command");
            }
        } catch (NumberFormatException e) {
            meta.put("ok", false);
            meta.put("error", "bad_argument");
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            meta.put("ok", false);
            meta.put("error", "interrupted");
        }
        meta.put("seq", svc.eventSeq());
        meta.put("last_event_age_ms", svc.lastEventAgeMs());
        return reply;
    }

    private void dump(Map<String, String> args, Reply reply) throws JSONException {
        final boolean allWindows = "all".equals(args.get("windows"));
        final boolean fresh = !"0".equals(args.get("fresh"));
        final int maxNodes = (int) num(args, "max_nodes", 5000, 1, MAX_NODES_CAP);
        final long budget = num(args, "budget_ms", 3000, 50, MAX_DUMP_BUDGET_MS);
        final int prefetch = (int) num(args, "prefetch", TreeDumper.DEFAULT_PREFETCH, 0, 0x3f);

        final TreeDumper.Result r = svc.dump(allWindows, fresh, maxNodes, budget, prefetch);
        final JSONObject meta = reply.meta;
        if (r.error != null) {
            meta.put("ok", false);
            meta.put("error", r.error);
        }
        meta.put("pkg", r.pkg);
        meta.put("nodes", r.nodes);
        meta.put("windows", r.windows);
        meta.put("truncated", r.truncated);
        meta.put("null_children", r.nullChildren);
        meta.put("invisible_skipped", r.invisibleSkipped);
        meta.put("rotation", r.rotation);
        meta.put("w", r.width);
        meta.put("h", r.height);
        meta.put("ms", Math.round(r.ms * 10) / 10.0);
        reply.body = r.xml;
    }

    private void act(ActionExecutor.Outcome outcome, Reply reply) throws JSONException {
        final JSONObject src = outcome.meta;
        final JSONObject meta = reply.meta;
        final String[] keys = {
            "ok", "error", "action_id", "duplicate", "performed", "changed", "status",
            "pkg", "seq_before", "readback_ok", "readback_pkg", "readback_nodes", "readback_error"
        };
        for (String key : keys) {
            if (src.has(key)) {
                meta.put(key, src.get(key));
            }
        }
        reply.body = outcome.body;
    }

    private static String decode(String raw) {
        try {
            return java.net.URLDecoder.decode(raw, "UTF-8");
        } catch (Exception e) {
            return raw;
        }
    }

    private static long num(Map<String, String> args, String key, long fallback, long min, long max) {
        final String raw = args.get(key);
        if (raw == null) {
            return fallback;
        }
        return Math.max(min, Math.min(max, Long.parseLong(raw)));
    }

    /** Returns null at end of stream; rejects oversized requests by ending the connection. */
    private static String readLine(InputStream in) throws IOException {
        final byte[] buf = new byte[MAX_REQUEST_BYTES];
        int n = 0;
        while (true) {
            final int b = in.read();
            if (b < 0) {
                return null;
            }
            if (b == '\n') {
                return new String(buf, 0, n, StandardCharsets.UTF_8);
            }
            if (n == buf.length) {
                throw new IOException("request too long");
            }
            buf[n++] = (byte) b;
        }
    }

    private void closeServer() {
        final LocalServerSocket s = server;
        server = null;
        if (s != null) {
            try {
                s.close();
            } catch (IOException ignored) {
                // Already closed.
            }
        }
    }

    private static void close(LocalSocket socket) {
        try {
            socket.close();
        } catch (IOException ignored) {
            // Already closed.
        }
    }
}
