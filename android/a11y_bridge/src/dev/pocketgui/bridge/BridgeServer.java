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
import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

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
 */
final class BridgeServer implements Runnable {
    static final String SOCKET_NAME = "pocketgui_a11y";
    static final int PROTOCOL = 1;

    private static final String TAG = "PocketGuiBridge";
    private static final int UID_ROOT = 0;
    private static final int UID_SHELL = 2000;
    private static final int MAX_REQUEST_BYTES = 512;
    private static final int READ_TIMEOUT_MS = 60_000;
    private static final long MAX_WAIT_MS = 30_000;
    private static final long MAX_DUMP_BUDGET_MS = 10_000;
    private static final int MAX_NODES_CAP = 20_000;

    private final TreeService svc;
    private final ExecutorService workers = Executors.newFixedThreadPool(4);
    private final Thread acceptor = new Thread(this, "pocketgui-accept");
    private volatile boolean running = true;
    private volatile LocalServerSocket server;

    BridgeServer(TreeService svc) {
        this.svc = svc;
    }

    void start() {
        acceptor.start();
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
        workers.shutdownNow();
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
            try {
                workers.execute(new Runnable() {
                    @Override
                    public void run() {
                        serve(client);
                    }
                });
            } catch (RuntimeException e) {
                close(client);
            }
        }
        closeServer();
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

    private void serve(LocalSocket client) {
        try {
            final int uid = client.getPeerCredentials().getUid();
            if (uid != UID_SHELL && uid != UID_ROOT) {
                if (uid != Process.myUid()) {
                    Log.w(TAG, "rejected peer uid " + uid);
                }
                return;
            }
            client.setSoTimeout(READ_TIMEOUT_MS);
            final InputStream in = new BufferedInputStream(client.getInputStream());
            final OutputStream out = client.getOutputStream();
            String line;
            while (running && (line = readLine(in)) != null) {
                final Reply reply = handle(line.trim());
                reply.meta.put("len", reply.body.length);
                out.write((reply.meta.toString() + "\n").getBytes(StandardCharsets.UTF_8));
                out.write(reply.body);
                out.flush();
            }
        } catch (IOException | JSONException e) {
            Log.d(TAG, "connection ended: " + e);
        } finally {
            close(client);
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
                args.put(parts[i].substring(0, eq), parts[i].substring(eq + 1));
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
