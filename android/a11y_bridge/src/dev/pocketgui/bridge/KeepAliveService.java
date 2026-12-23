package dev.pocketgui.bridge;

import android.app.AlarmManager;
import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.content.pm.ServiceInfo;
import android.os.Build;
import android.os.Handler;
import android.os.IBinder;
import android.os.Looper;
import android.os.SystemClock;

/**
 * Started foreground service that keeps the bridge process out of HyperOS Greeze.
 *
 * A single start thaws the process, then Greeze freezes it again after about 3 s
 * ({@code fz_timeout} is 5 s). Repeating the start keeps ping reachable while a
 * third-party app is in the foreground. The handler covers the thawed window; the
 * alarm is the wake path if Greeze still freezes the process.
 */
public final class KeepAliveService extends Service {
    static final String CHANNEL = "pocketgui_bridge";
    static final String ACTION_TICK = "dev.pocketgui.bridge.KEEPALIVE_TICK";
    static final int NOTE_ID = 2;
    static final int TICK_MS = 2_000;

    private final Handler handler = new Handler(Looper.getMainLooper());
    private final Runnable tick = new Runnable() {
        @Override
        public void run() {
            pulse();
            handler.postDelayed(this, TICK_MS);
        }
    };
    private final BroadcastReceiver alarmTick = new BroadcastReceiver() {
        @Override
        public void onReceive(Context context, Intent intent) {
            pulse();
        }
    };
    private boolean receiverRegistered;

    @Override
    public void onCreate() {
        super.onCreate();
        final IntentFilter filter = new IntentFilter(ACTION_TICK);
        if (Build.VERSION.SDK_INT >= 33) {
            registerReceiver(alarmTick, filter, Context.RECEIVER_NOT_EXPORTED);
        } else {
            registerReceiver(alarmTick, filter);
        }
        receiverRegistered = true;
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        pulse();
        handler.removeCallbacks(tick);
        handler.postDelayed(tick, TICK_MS);
        return START_STICKY;
    }

    @Override
    public void onDestroy() {
        handler.removeCallbacks(tick);
        cancelAlarm();
        if (receiverRegistered) {
            try {
                unregisterReceiver(alarmTick);
            } catch (RuntimeException ignored) {
                // Already unregistered.
            }
            receiverRegistered = false;
        }
        super.onDestroy();
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }

    private void pulse() {
        startKeepAliveForeground();
        scheduleAlarm();
    }

    private void startKeepAliveForeground() {
        if (Build.VERSION.SDK_INT >= 26) {
            final NotificationManager nm = getSystemService(NotificationManager.class);
            if (nm != null && nm.getNotificationChannel(CHANNEL) == null) {
                nm.createNotificationChannel(new NotificationChannel(
                        CHANNEL, "PocketGUI Bridge", NotificationManager.IMPORTANCE_LOW));
            }
        }
        final Notification.Builder b = Build.VERSION.SDK_INT >= 26
                ? new Notification.Builder(this, CHANNEL)
                : new Notification.Builder(this);
        final Notification notification = b
                .setContentTitle("PocketGUI Bridge")
                .setContentText("只读控件树，仅响应 USB 调试连接")
                .setSmallIcon(android.R.drawable.ic_menu_view)
                .setOngoing(true)
                .build();
        if (Build.VERSION.SDK_INT >= 34) {
            startForeground(NOTE_ID, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE);
        } else {
            startForeground(NOTE_ID, notification);
        }
    }

    private PendingIntent tickIntent() {
        final Intent intent = new Intent(ACTION_TICK).setPackage(getPackageName());
        int flags = PendingIntent.FLAG_UPDATE_CURRENT;
        if (Build.VERSION.SDK_INT >= 23) {
            flags |= PendingIntent.FLAG_IMMUTABLE;
        }
        return PendingIntent.getBroadcast(this, 1, intent, flags);
    }

    private void scheduleAlarm() {
        final AlarmManager am = getSystemService(AlarmManager.class);
        if (am == null) {
            return;
        }
        final long when = SystemClock.elapsedRealtime() + TICK_MS;
        final PendingIntent pi = tickIntent();
        try {
            if (Build.VERSION.SDK_INT >= 23) {
                am.setExactAndAllowWhileIdle(AlarmManager.ELAPSED_REALTIME_WAKEUP, when, pi);
            } else {
                am.setExact(AlarmManager.ELAPSED_REALTIME_WAKEUP, when, pi);
            }
        } catch (RuntimeException e) {
            try {
                if (Build.VERSION.SDK_INT >= 23) {
                    am.setAndAllowWhileIdle(AlarmManager.ELAPSED_REALTIME_WAKEUP, when, pi);
                } else {
                    am.set(AlarmManager.ELAPSED_REALTIME_WAKEUP, when, pi);
                }
            } catch (RuntimeException ignored) {
                // Handler still ticks while the process is thawed.
            }
        }
    }

    private void cancelAlarm() {
        final AlarmManager am = getSystemService(AlarmManager.class);
        if (am != null) {
            am.cancel(tickIntent());
        }
    }
}
