package com.screenbloodflow.onepluscap;

import android.Manifest;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.util.Size;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.KeyEvent;
import android.view.WindowManager;
import android.widget.LinearLayout;
import android.widget.TextView;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.app.ActivityCompat;
import androidx.core.content.ContextCompat;

import java.util.Locale;

/**
 * Screen-on front-camera PPG UI (status display only).
 *
 * <p>Keeps the display awake with a black, minimum-brightness window. AE
 * calibration is triggered from the host viewer ({@code CALIBRATE} over TCP),
 * not from a button here. For screen-off streaming prefer
 * {@link CameraPpgServiceLauncher} → {@link CameraPpgService}.
 *
 * <p>Launch:
 * <pre>
 *   adb shell am start -n com.screenbloodflow.onepluscap/.CameraPpgActivity \
 *       --ei port 5057 --ef roi 0.6
 * </pre>
 */
public class CameraPpgActivity extends AppCompatActivity implements CameraPpgEngine.Listener {
    private static final int CAMERA_PERMISSION_REQUEST = 42;

    private int port = CameraPpgEngine.DEFAULT_PORT;
    private float roiFraction = CameraPpgEngine.DEFAULT_ROI;

    private TextView statusView;
    private final Handler uiHandler = new Handler(Looper.getMainLooper());
    private CameraPpgEngine engine;

    private volatile boolean clientConnected;
    private volatile Size frameSize;
    private volatile float fps;
    private volatile float r;
    private volatile float g;
    private volatile float b;
    private volatile long frameCounter;

    @Override
    protected void onCreate(@Nullable Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        WindowManager.LayoutParams lp = getWindow().getAttributes();
        lp.screenBrightness = 0.0f;
        getWindow().setAttributes(lp);
        if (getSupportActionBar() != null) {
            getSupportActionBar().hide();
        }

        port = getIntent().getIntExtra("port", CameraPpgEngine.DEFAULT_PORT);
        roiFraction = getIntent().getFloatExtra("roi", CameraPpgEngine.DEFAULT_ROI);
        if (roiFraction <= 0f || roiFraction > 1f) {
            roiFraction = CameraPpgEngine.DEFAULT_ROI;
        }

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(Color.BLACK);
        root.setGravity(Gravity.CENTER);
        root.setPadding(dp(24), dp(24), dp(24), dp(24));

        statusView = new TextView(this);
        statusView.setTextColor(Color.GRAY);
        statusView.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f);
        statusView.setGravity(Gravity.CENTER);
        root.addView(statusView, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT));

        setContentView(root);
        updateStatus("Cover the front camera with a fingertip.\n"
                + "Calibrate AE from the host viewer.\n"
                + "port " + port);
        uiHandler.post(uiTick);
    }

    private final Runnable uiTick = new Runnable() {
        @Override
        public void run() {
            if (engine == null || !engine.isRunning()) {
                uiHandler.postDelayed(this, 200);
                return;
            }
            String conn = clientConnected ? "host connected" : "waiting for host…";
            String res = frameSize == null ? "—" : frameSize.getWidth() + "x" + frameSize.getHeight();
            String ae;
            if (engine.isCalibrating()) {
                ae = "calibrating…";
            } else if (engine.isAeLocked()) {
                ae = "AE locked";
            } else {
                ae = "AE unlocked — calibrate from host";
            }
            updateStatus(String.format(Locale.US,
                    "Front-camera PPG  ·  %s\n"
                            + "port %d  ·  %s  ·  %.1f fps  ·  %s\n"
                            + "G %.1f   R %.1f   B %.1f\n"
                            + "frame %d  ·  Vol- to exit",
                    conn, port, res, fps, ae, g, r, b, frameCounter));
            uiHandler.postDelayed(this, 200);
        }
    };

    @Override
    protected void onResume() {
        super.onResume();
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
                != PackageManager.PERMISSION_GRANTED) {
            ActivityCompat.requestPermissions(
                    this, new String[]{Manifest.permission.CAMERA}, CAMERA_PERMISSION_REQUEST);
            return;
        }
        startEngine();
    }

    @Override
    protected void onPause() {
        stopEngine();
        super.onPause();
    }

    @Override
    public void onRequestPermissionsResult(
            int requestCode, @NonNull String[] permissions, @NonNull int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == CAMERA_PERMISSION_REQUEST) {
            if (grantResults.length > 0 && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
                startEngine();
            } else {
                updateStatus("Camera permission denied.\nGrant it and relaunch.");
            }
        }
    }

    @Override
    public boolean dispatchKeyEvent(KeyEvent event) {
        if (event.getAction() == KeyEvent.ACTION_DOWN
                && event.getKeyCode() == KeyEvent.KEYCODE_VOLUME_DOWN) {
            finish();
            return true;
        }
        return super.dispatchKeyEvent(event);
    }

    @Override
    public void onBackPressed() {
        finish();
    }

    private void startEngine() {
        if (engine != null && engine.isRunning()) {
            return;
        }
        engine = new CameraPpgEngine(this, port, roiFraction, this);
        engine.start();
    }

    private void stopEngine() {
        if (engine != null) {
            engine.stop();
            engine = null;
        }
    }

    @Override
    public void onStatus(@NonNull String message) {
        updateStatus(message);
    }

    @Override
    public void onStats(
            boolean connected,
            @Nullable Size size,
            float fpsValue,
            float red,
            float green,
            float blue,
            long frames) {
        clientConnected = connected;
        frameSize = size;
        fps = fpsValue;
        r = red;
        g = green;
        b = blue;
        frameCounter = frames;
    }

    private void updateStatus(String text) {
        uiHandler.post(() -> {
            if (statusView != null) {
                statusView.setText(text);
            }
        });
    }

    private int dp(int value) {
        return Math.round(value * getResources().getDisplayMetrics().density);
    }
}
