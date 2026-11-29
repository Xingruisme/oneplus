package com.screenbloodflow.onepluscap;

import android.graphics.Color;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.util.Log;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.KeyEvent;
import android.view.View;
import android.view.WindowManager;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.TextView;

import androidx.annotation.Nullable;
import androidx.appcompat.app.AppCompatActivity;

import java.io.BufferedWriter;
import java.io.File;
import java.io.FileWriter;
import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * OnePlus Pad (OPD2203) raw capacitance monitor (landscape).
 *
 * Reads the Novatek NT36532 controller diff map (38x54) live and renders a
 * diverging heatmap. An initial average-of-N frames is captured as a baseline
 * and subtracted so fixed spatial offsets show as white.
 *
 * Controls: Vol+ start/stop recording, Vol- exit.
 */
public class MainActivity extends AppCompatActivity {
    private static final String TAG = "OnePlusCapMonitor";
    private static final int POLL_INTERVAL_MS = 0;
    private static final int BASELINE_FRAMES = 8;
    private static final String OUTPUT_SUBDIR = "screen-bloodflow";

    private HeatmapView heatmapView;
    private TextView statusView;
    private TextView recordingTimerView;
    private final Handler uiHandler = new Handler(Looper.getMainLooper());
    private final Runnable recordingTimerTick = new Runnable() {
        @Override
        public void run() {
            if (!recording) {
                recordingTimerView.setVisibility(View.GONE);
                return;
            }
            long elapsedMs = System.currentTimeMillis() - recordingStartMs;
            recordingTimerView.setText(formatRecordingElapsed(elapsedMs));
            recordingTimerView.setVisibility(View.VISIBLE);
            uiHandler.postDelayed(this, 100);
        }
    };
    private final AtomicBoolean polling = new AtomicBoolean(false);
    private Thread pollThread;

    private float[][] baseline;
    private float[][] baselineAccum;
    private int baselineCount = 0;
    private int frameCounter = 0;
    private long lastFrameMs = 0L;
    private float fps = 0f;

    private boolean recording = false;
    private File sessionDir;
    private BufferedWriter recordingWriter;
    private long recordingStartMs = 0L;
    private int recordingFrames = 0;
    private final ExecutorService recordingExecutor = Executors.newSingleThreadExecutor();

    @Override
    protected void onCreate(@Nullable Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        if (getSupportActionBar() != null) {
            getSupportActionBar().hide();
        }

        FrameLayout root = new FrameLayout(this);
        root.setBackgroundColor(Color.BLACK);

        heatmapView = new HeatmapView(this);
        heatmapView.setClickable(false);
        heatmapView.setFocusable(false);
        heatmapView.setEnabled(false);
        root.addView(heatmapView, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.MATCH_PARENT));

        LinearLayout toolbar = buildToolbar();
        FrameLayout.LayoutParams toolbarParams = new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.WRAP_CONTENT,
                Gravity.TOP);
        toolbar.setElevation(dp(12));
        root.addView(toolbar, toolbarParams);

        recordingTimerView = new TextView(this);
        recordingTimerView.setTextColor(0xFFFF4444);
        recordingTimerView.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f);
        recordingTimerView.setShadowLayer(dp(2), 0f, 0f, Color.BLACK);
        recordingTimerView.setVisibility(View.GONE);
        FrameLayout.LayoutParams timerParams = new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.WRAP_CONTENT,
                FrameLayout.LayoutParams.WRAP_CONTENT,
                Gravity.TOP | Gravity.END);
        timerParams.topMargin = dp(6);
        timerParams.rightMargin = dp(8);
        recordingTimerView.setElevation(dp(14));
        root.addView(recordingTimerView, timerParams);

        setContentView(root);
        updateStatus("Calibrating… Vol+ record, Vol- exit");
    }

    @Override
    public boolean dispatchKeyEvent(KeyEvent event) {
        if (event.getAction() == KeyEvent.ACTION_DOWN && event.getRepeatCount() == 0) {
            switch (event.getKeyCode()) {
                case KeyEvent.KEYCODE_VOLUME_UP:
                    toggleRecording();
                    return true;
                case KeyEvent.KEYCODE_VOLUME_DOWN:
                    exitApp();
                    return true;
                default:
                    break;
            }
        }
        return super.dispatchKeyEvent(event);
    }

    @Override
    protected void onResume() {
        super.onResume();
        startPolling();
    }

    @Override
    protected void onPause() {
        stopPolling();
        super.onPause();
    }

    @Override
    protected void onDestroy() {
        stopPolling();
        OpCapReader.closeSuShell();
        stopRecording(false);
        recordingExecutor.shutdownNow();
        super.onDestroy();
    }

    @Override
    public void onBackPressed() {
        exitApp();
    }

    private LinearLayout buildToolbar() {
        LinearLayout toolbar = new LinearLayout(this);
        toolbar.setOrientation(LinearLayout.HORIZONTAL);
        toolbar.setBackgroundColor(0xEE111111);
        toolbar.setPadding(dp(12), dp(10), dp(12), dp(10));
        toolbar.setGravity(Gravity.CENTER_VERTICAL);

        statusView = new TextView(this);
        statusView.setTextColor(Color.WHITE);
        statusView.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
        toolbar.addView(statusView, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT));

        return toolbar;
    }

    private void exitApp() {
        stopPolling();
        finish();
    }

    private int dp(int value) {
        return Math.round(value * getResources().getDisplayMetrics().density);
    }

    private void startPolling() {
        if (polling.getAndSet(true)) {
            return;
        }
        pollThread = new Thread(this::pollLoop, "cap-poll");
        pollThread.start();
    }

    private void stopPolling() {
        polling.set(false);
        if (pollThread != null) {
            pollThread.interrupt();
            pollThread = null;
        }
    }

    private void pollLoop() {
        while (polling.get() && !Thread.interrupted()) {
            try {
                int[][] raw = OpCapReader.readDeltaFrame();
                if (baseline == null) {
                    accumulateBaseline(raw);
                } else {
                    float[][] delta = OpCapReader.subtractBaseline(raw, baseline);
                    float[][] display = OpCapReader.mapForLandscapeDisplay(delta);
                    frameCounter++;
                    updateFps();
                    postHeatmap(display);
                    if (recording) {
                        queueRecordingFrame(raw, delta);
                    }
                }
            } catch (Exception e) {
                Log.e(TAG, "Poll failed: " + e.getMessage(), e);
                uiHandler.post(() -> updateStatus("Error: " + e.getMessage()));
            }

            if (POLL_INTERVAL_MS > 0) {
                try {
                    Thread.sleep(POLL_INTERVAL_MS);
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                    break;
                }
            }
        }
    }

    private void updateFps() {
        long now = System.currentTimeMillis();
        if (lastFrameMs != 0L) {
            float instant = 1000f / Math.max(1L, now - lastFrameMs);
            fps = fps == 0f ? instant : fps + 0.2f * (instant - fps);
        }
        lastFrameMs = now;
    }

    private void postHeatmap(final float[][] display) {
        uiHandler.post(() -> {
            if (!polling.get()) {
                return;
            }
            heatmapView.setData(display);
            refreshStatusLine();
        });
    }

    private void accumulateBaseline(int[][] raw) {
        if (baselineAccum == null) {
            baselineAccum = new float[OpCapReader.ROWS][OpCapReader.COLS];
        }
        for (int r = 0; r < OpCapReader.ROWS; r++) {
            for (int c = 0; c < OpCapReader.COLS; c++) {
                baselineAccum[r][c] += raw[r][c];
            }
        }
        baselineCount++;
        final int count = baselineCount;
        uiHandler.post(() -> updateStatus("Baseline " + count + "/" + BASELINE_FRAMES + " — keep screen clear"));
        if (baselineCount >= BASELINE_FRAMES) {
            baseline = new float[OpCapReader.ROWS][OpCapReader.COLS];
            for (int r = 0; r < OpCapReader.ROWS; r++) {
                for (int c = 0; c < OpCapReader.COLS; c++) {
                    baseline[r][c] = baselineAccum[r][c] / baselineCount;
                }
            }
            baselineAccum = null;
            saveBaseline();
            uiHandler.post(this::refreshStatusLine);
        }
    }

    private void refreshStatusLine() {
        if (baseline == null) {
            return;
        }
        String rate = String.format(Locale.US, "%.1f fps  ±%.0f", fps, heatmapView.getLimit());
        if (recording) {
            updateStatus("● REC  frame " + frameCounter + "  " + rate + "  (Vol+ stop, Vol- exit)");
        } else {
            updateStatus("Live  frame " + frameCounter + "  " + rate + "  (Vol+ record, Vol- exit)");
        }
    }

    private void saveBaseline() {
        try {
            File root = ensureOutputRoot();
            File baselineFile = new File(root, "baseline.csv");
            writeFrameCsv(baselineFile, baseline, true);
        } catch (Exception e) {
            Log.e(TAG, "Failed to save baseline: " + e.getMessage(), e);
        }
    }

    private void toggleRecording() {
        if (recording) {
            stopRecording(true);
        } else {
            startRecording();
        }
    }

    private void startRecording() {
        if (baseline == null) {
            updateStatus("Wait for baseline first");
            return;
        }
        try {
            String sessionId = new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(new Date());
            sessionDir = new File(ensureOutputRoot(), "session_" + sessionId);
            if (!sessionDir.mkdirs() && !sessionDir.exists()) {
                throw new IllegalStateException("Could not create " + sessionDir.getAbsolutePath());
            }

            File csvFile = new File(sessionDir, "capacitance.csv");
            recordingWriter = new BufferedWriter(new FileWriter(csvFile, false));
            recordingWriter.write("timestamp_ms,elapsed_s,frame,row,col,raw,delta");
            recordingWriter.newLine();

            recording = true;
            recordingStartMs = System.currentTimeMillis();
            recordingFrames = 0;
            startRecordingTimer();
            refreshStatusLine();
        } catch (Exception e) {
            Log.e(TAG, "Failed to start recording: " + e.getMessage(), e);
            updateStatus("Record error: " + e.getMessage());
            stopRecording(false);
        }
    }

    private void stopRecording(boolean showDone) {
        recording = false;
        stopRecordingTimer();
        if (recordingWriter != null) {
            try {
                recordingWriter.flush();
                recordingWriter.close();
            } catch (Exception e) {
                Log.e(TAG, "Error closing recording file: " + e.getMessage(), e);
            }
            recordingWriter = null;
        }
        refreshStatusLine();
        if (showDone && sessionDir != null) {
            updateStatus("Saved " + recordingFrames + " frames → " + sessionDir.getName());
        }
    }

    private void queueRecordingFrame(final int[][] raw, final float[][] delta) {
        final int frame = frameCounter;
        final long now = System.currentTimeMillis();
        final float elapsed = (now - recordingStartMs) / 1000f;
        recordingExecutor.execute(() -> {
            try {
                writeRecordingFrame(now, elapsed, frame, raw, delta);
            } catch (Exception e) {
                Log.e(TAG, "Recording write failed: " + e.getMessage(), e);
            }
        });
    }

    private void writeRecordingFrame(
            long now, float elapsed, int frame, int[][] raw, float[][] delta) throws Exception {
        if (recordingWriter == null) {
            return;
        }
        recordingFrames++;
        StringBuilder row = new StringBuilder();
        for (int r = 0; r < OpCapReader.ROWS; r++) {
            for (int c = 0; c < OpCapReader.COLS; c++) {
                row.setLength(0);
                row.append(now).append(',')
                        .append(String.format(Locale.US, "%.3f", elapsed)).append(',')
                        .append(frame).append(',')
                        .append(r).append(',')
                        .append(c).append(',')
                        .append(raw[r][c]).append(',')
                        .append(String.format(Locale.US, "%.2f", delta[r][c]));
                recordingWriter.write(row.toString());
                recordingWriter.newLine();
            }
        }
        if (recordingFrames % 4 == 0) {
            recordingWriter.flush();
        }
    }

    private File ensureOutputRoot() throws Exception {
        File base = getExternalFilesDir(null);
        if (base == null) {
            throw new IllegalStateException("External storage unavailable");
        }
        File root = new File(base, OUTPUT_SUBDIR);
        if (!root.exists() && !root.mkdirs()) {
            throw new IllegalStateException("Could not create " + root.getAbsolutePath());
        }
        return root;
    }

    private static void writeFrameCsv(File file, float[][] frame, boolean includeHeader) throws Exception {
        BufferedWriter writer = new BufferedWriter(new FileWriter(file, false));
        if (includeHeader) {
            writer.write("row,col,value");
            writer.newLine();
        }
        for (int r = 0; r < frame.length; r++) {
            for (int c = 0; c < frame[0].length; c++) {
                writer.write(r + "," + c + "," + String.format(Locale.US, "%.2f", frame[r][c]));
                writer.newLine();
            }
        }
        writer.flush();
        writer.close();
    }

    private void updateStatus(String text) {
        statusView.setText(text);
    }

    private void startRecordingTimer() {
        uiHandler.removeCallbacks(recordingTimerTick);
        uiHandler.post(recordingTimerTick);
    }

    private void stopRecordingTimer() {
        uiHandler.removeCallbacks(recordingTimerTick);
        if (recordingTimerView != null) {
            recordingTimerView.setVisibility(View.GONE);
        }
    }

    private static String formatRecordingElapsed(long elapsedMs) {
        long totalSec = elapsedMs / 1000;
        long min = totalSec / 60;
        long sec = totalSec % 60;
        long tenths = (elapsedMs % 1000) / 100;
        return String.format(Locale.US, "REC %d:%02d.%d", min, sec, tenths);
    }
}
