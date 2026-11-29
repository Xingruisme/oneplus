package com.screenbloodflow.onepluscap;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.os.Build;
import android.os.IBinder;
import android.os.PowerManager;
import android.util.Log;

import androidx.annotation.Nullable;
import androidx.core.app.NotificationCompat;

/**
 * Foreground-service front-camera PPG streamer that survives screen-off.
 *
 * <p>Must be started from a visible activity ({@link CameraPpgServiceLauncher})
 * because CAMERA is a while-in-use permission. Holds a partial wake lock so the
 * ISP keeps running with the display off.
 */
public class CameraPpgService extends Service {
    private static final String TAG = "OnePlusCamPpgSvc";

    public static final String ACTION_START = "com.screenbloodflow.onepluscap.action.START_CAM_PPG";
    public static final String ACTION_STOP = "com.screenbloodflow.onepluscap.action.STOP_CAM_PPG";
    public static final String EXTRA_PORT = "port";
    public static final String EXTRA_ROI = "roi";

    private static final String CHANNEL_ID = "camera_ppg";
    private static final int NOTIFICATION_ID = 5057;

    private CameraPpgEngine engine;
    private PowerManager.WakeLock wakeLock;

    public static Intent startIntent(Context context, int port, float roi) {
        Intent intent = new Intent(context, CameraPpgService.class);
        intent.setAction(ACTION_START);
        intent.putExtra(EXTRA_PORT, port);
        intent.putExtra(EXTRA_ROI, roi);
        return intent;
    }

    public static Intent stopIntent(Context context) {
        Intent intent = new Intent(context, CameraPpgService.class);
        intent.setAction(ACTION_STOP);
        return intent;
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        if (intent != null && ACTION_STOP.equals(intent.getAction())) {
            stopSelfSafely();
            return START_NOT_STICKY;
        }

        int port = intent != null
                ? intent.getIntExtra(EXTRA_PORT, CameraPpgEngine.DEFAULT_PORT)
                : CameraPpgEngine.DEFAULT_PORT;
        float roi = intent != null
                ? intent.getFloatExtra(EXTRA_ROI, CameraPpgEngine.DEFAULT_ROI)
                : CameraPpgEngine.DEFAULT_ROI;

        ensureChannel();
        Notification notification = buildNotification(port);
        if (Build.VERSION.SDK_INT >= 34) {
            startForeground(
                    NOTIFICATION_ID,
                    notification,
                    ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA);
        } else {
            startForeground(NOTIFICATION_ID, notification);
        }

        acquireWakeLock();
        if (engine == null || !engine.isRunning()) {
            if (engine != null) {
                engine.stop();
            }
            engine = new CameraPpgEngine(this, port, roi, null);
            engine.start();
            Log.i(TAG, "Camera PPG service started (port=" + port + ", roi=" + roi + ")");
        }
        return START_STICKY;
    }

    @Override
    public void onDestroy() {
        if (engine != null) {
            engine.stop();
            engine = null;
        }
        releaseWakeLock();
        Log.i(TAG, "Camera PPG service destroyed");
        super.onDestroy();
    }

    @Nullable
    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }

    private void stopSelfSafely() {
        if (engine != null) {
            engine.stop();
            engine = null;
        }
        releaseWakeLock();
        stopForeground(true);
        stopSelf();
    }

    private void acquireWakeLock() {
        if (wakeLock != null && wakeLock.isHeld()) {
            return;
        }
        PowerManager pm = (PowerManager) getSystemService(POWER_SERVICE);
        wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "OnePlusCamPpg::cpu");
        wakeLock.setReferenceCounted(false);
        wakeLock.acquire();
    }

    private void releaseWakeLock() {
        if (wakeLock != null && wakeLock.isHeld()) {
            wakeLock.release();
        }
        wakeLock = null;
    }

    private void ensureChannel() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) {
            return;
        }
        NotificationManager nm = getSystemService(NotificationManager.class);
        if (nm.getNotificationChannel(CHANNEL_ID) != null) {
            return;
        }
        NotificationChannel channel = new NotificationChannel(
                CHANNEL_ID,
                "Front-camera PPG",
                NotificationManager.IMPORTANCE_LOW);
        channel.setDescription("Keeps front-camera PPG streaming with the screen off");
        channel.setShowBadge(false);
        nm.createNotificationChannel(channel);
    }

    private Notification buildNotification(int port) {
        Intent stop = stopIntent(this);
        PendingIntent stopPi = PendingIntent.getService(
                this,
                0,
                stop,
                PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE);

        return new NotificationCompat.Builder(this, CHANNEL_ID)
                .setContentTitle("Front-camera PPG")
                .setContentText("Streaming ROI means on port " + port + " (screen may be off)")
                .setSmallIcon(android.R.drawable.ic_menu_camera)
                .setOngoing(true)
                .setOnlyAlertOnce(true)
                .addAction(0, "Stop", stopPi)
                .build();
    }
}
