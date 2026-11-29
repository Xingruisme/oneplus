package com.screenbloodflow.onepluscap;

import android.Manifest;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.os.Build;
import android.os.Bundle;
import android.util.Log;
import android.view.WindowManager;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.app.ActivityCompat;
import androidx.core.content.ContextCompat;

/**
 * Brief visible activity that starts {@link CameraPpgService}, then finishes.
 *
 * <p>Android only allows starting a camera foreground service while the app is
 * in the foreground (while-in-use CAMERA permission). Host launch:
 * <pre>
 *   adb shell am start -n com.screenbloodflow.onepluscap/.CameraPpgServiceLauncher \
 *       --ei port 5057 --ef roi 0.6
 * </pre>
 * After this returns, the host may turn the screen off; the service keeps the
 * camera stream alive.
 */
public class CameraPpgServiceLauncher extends AppCompatActivity {
    private static final String TAG = "OnePlusCamPpgLaunch";
    private static final int CAMERA_PERMISSION_REQUEST = 43;

    private int port = CameraPpgEngine.DEFAULT_PORT;
    private float roi = CameraPpgEngine.DEFAULT_ROI;

    @Override
    protected void onCreate(@Nullable Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        // Wake / unlock briefly so the FGS can be started even if the pad was asleep.
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O_MR1) {
            setShowWhenLocked(true);
            setTurnScreenOn(true);
        }
        getWindow().addFlags(
                WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON
                        | WindowManager.LayoutParams.FLAG_SHOW_WHEN_LOCKED
                        | WindowManager.LayoutParams.FLAG_TURN_SCREEN_ON);

        if (getIntent() != null) {
            port = getIntent().getIntExtra(CameraPpgService.EXTRA_PORT, CameraPpgEngine.DEFAULT_PORT);
            roi = getIntent().getFloatExtra(CameraPpgService.EXTRA_ROI, CameraPpgEngine.DEFAULT_ROI);
            // Also accept the same extras names used by CameraPpgActivity.
            if (getIntent().hasExtra("port")) {
                port = getIntent().getIntExtra("port", port);
            }
            if (getIntent().hasExtra("roi")) {
                roi = getIntent().getFloatExtra("roi", roi);
            }
        }

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
                != PackageManager.PERMISSION_GRANTED) {
            ActivityCompat.requestPermissions(
                    this, new String[]{Manifest.permission.CAMERA}, CAMERA_PERMISSION_REQUEST);
            return;
        }
        startServiceAndFinish();
    }

    @Override
    public void onRequestPermissionsResult(
            int requestCode, @NonNull String[] permissions, @NonNull int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == CAMERA_PERMISSION_REQUEST) {
            if (grantResults.length > 0 && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
                startServiceAndFinish();
            } else {
                Log.e(TAG, "Camera permission denied; cannot start screen-off PPG service");
                finish();
            }
        }
    }

    private void startServiceAndFinish() {
        Intent service = CameraPpgService.startIntent(this, port, roi);
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            startForegroundService(service);
        } else {
            startService(service);
        }
        Log.i(TAG, "Started CameraPpgService (port=" + port + ", roi=" + roi + ")");
        finish();
    }
}
