package com.screenbloodflow.onepluscap;

import android.Manifest;
import android.content.Context;
import android.content.pm.PackageManager;
import android.graphics.ImageFormat;
import android.graphics.Rect;
import android.hardware.camera2.CameraAccessException;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraDevice;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CaptureRequest;
import android.hardware.camera2.params.MeteringRectangle;
import android.hardware.camera2.params.StreamConfigurationMap;
import android.media.Image;
import android.media.ImageReader;
import android.os.Handler;
import android.os.HandlerThread;
import android.util.Log;
import android.util.Range;
import android.util.Size;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.core.content.ContextCompat;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.Collections;
import java.util.Locale;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Shared front-camera PPG capture + localhost TCP streamer.
 *
 * <p>Used by {@link CameraPpgActivity} (screen-on UI) and {@link CameraPpgService}
 * (screen-off foreground service).
 *
 * <p>AE/AWB calibration is <em>manual and one-shot</em>: the host sends
 * {@code CALIBRATE\n} over the TCP stream (or call {@link #requestCalibration()}
 * locally) with a finger on the camera. The engine nudges exposure compensation
 * until the green ROI is usable, then locks AE/AWB once. No automatic re-trigger.
 */
public final class CameraPpgEngine {
    private static final String TAG = "OnePlusCamPpg";

    public static final int DEFAULT_PORT = 5057;
    public static final float DEFAULT_ROI = 0.6f;
    public static final int TARGET_FPS = 15;
    private static final int PIXEL_STEP = 2;
    private static final int STABLE_FRAMES = 12;       // consecutive healthy frames to lock
    private static final int MAX_CALIB_FRAMES = 90;    // ~6 s timeout for one calibration
    private static final int ADJUST_EVERY_FRAMES = 8;  // rate-limit aeComp steps
    private static final float GREEN_LO = 2f;          // ~0 for long stretches = flat PPG bug
    private static final float GREEN_HI = 220f;        // above → too hot / near clip
    private static final float CLIP_HI = 250f;
    /** Finger-on-camera is strongly red-dominant; uncovered preview is ~gray. */
    private static final float FINGER_RG_MIN = 1.8f;
    private static final int QUEUE_CAPACITY = 256;

    public interface Listener {
        void onStatus(@NonNull String message);

        void onStats(
                boolean clientConnected,
                @Nullable Size frameSize,
                float fps,
                float r,
                float g,
                float b,
                long frameCounter);
    }

    private final Context appContext;
    private final int port;
    private final float roiFraction;
    @Nullable private final Listener listener;

    private HandlerThread cameraThread;
    private Handler cameraHandler;

    private CameraManager cameraManager;
    private String cameraId;
    private CameraDevice cameraDevice;
    private CameraCaptureSession captureSession;
    private ImageReader imageReader;
    private Size frameSize;
    private Range<Integer> fpsRange;
    private Rect activeArray;
    private int maxAeRegions = 0;
    private int maxAwbRegions = 0;
    private Range<Integer> aeCompRange;
    private int aeComp = 0;
    private volatile boolean aeLocked = false;
    private volatile boolean calibrating = false;
    private long calibStartFrame = 0;
    private long nextAdjustFrame = 0;
    private int healthyStreak = 0;

    private Thread serverThread;
    private ServerSocket serverSocket;
    private final AtomicBoolean running = new AtomicBoolean(false);
    private final AtomicBoolean clientConnected = new AtomicBoolean(false);
    private final ArrayBlockingQueue<String> outQueue = new ArrayBlockingQueue<>(QUEUE_CAPACITY);

    private long frameCounter = 0;
    private long lastFrameMs = 0L;
    private float fps = 0f;
    private final AtomicReference<float[]> latestRgb =
            new AtomicReference<>(new float[]{0, 0, 0});

    public CameraPpgEngine(
            @NonNull Context context,
            int port,
            float roiFraction,
            @Nullable Listener listener) {
        this.appContext = context.getApplicationContext();
        this.port = port > 0 ? port : DEFAULT_PORT;
        float roi = roiFraction;
        if (roi <= 0f || roi > 1f) {
            roi = DEFAULT_ROI;
        }
        this.roiFraction = roi;
        this.listener = listener;
        this.cameraManager = (CameraManager) appContext.getSystemService(Context.CAMERA_SERVICE);
    }

    public int getPort() {
        return port;
    }

    public float getRoiFraction() {
        return roiFraction;
    }

    public boolean isAeLocked() {
        return aeLocked;
    }

    public boolean isCalibrating() {
        return calibrating;
    }

    /**
     * Begin one AE/AWB calibration pass. Safe to call from the UI thread.
     * Ignores the request if a pass is already running.
     */
    public void requestCalibration() {
        Handler handler = cameraHandler;
        if (!running.get() || handler == null) {
            publishStatus("Camera not running — cannot calibrate.");
            return;
        }
        handler.post(() -> {
            if (!running.get() || captureSession == null || cameraDevice == null) {
                publishStatus("Camera not ready — try again in a moment.");
                return;
            }
            if (calibrating) {
                publishStatus("Calibration already in progress…");
                return;
            }
            calibrating = true;
            aeLocked = false;
            aeComp = 0;
            healthyStreak = 0;
            nextAdjustFrame = 0;
            calibStartFrame = frameCounter;
            reissueRepeating(false);
            Log.i(TAG, "Manual AE calibration started at frame " + frameCounter);
            publishStatus("Calibrating… keep finger on the front camera");
        });
    }

    public synchronized void start() {
        if (running.getAndSet(true)) {
            return;
        }
        aeLocked = false;
        calibrating = false;
        aeComp = 0;
        nextAdjustFrame = 0;
        healthyStreak = 0;
        calibStartFrame = 0;
        frameCounter = 0;
        lastFrameMs = 0L;
        fps = 0f;
        cameraThread = new HandlerThread("cam-ppg-bg");
        cameraThread.start();
        cameraHandler = new Handler(cameraThread.getLooper());
        startServer();
        cameraHandler.post(this::openCamera);
        publishStatus("Starting front-camera PPG on port " + port + "…");
    }

    public synchronized void stop() {
        if (!running.getAndSet(false)) {
            closeCamera();
            stopServer();
            quitCameraThread();
            return;
        }
        closeCamera();
        stopServer();
        quitCameraThread();
        publishStatus("Front-camera PPG stopped.");
    }

    public boolean isRunning() {
        return running.get();
    }

    private void quitCameraThread() {
        if (cameraThread != null) {
            cameraThread.quitSafely();
            cameraThread = null;
            cameraHandler = null;
        }
    }

    private void startServer() {
        serverThread = new Thread(this::serverLoop, "cam-ppg-net");
        serverThread.start();
    }

    private void serverLoop() {
        try {
            serverSocket = new ServerSocket();
            serverSocket.setReuseAddress(true);
            serverSocket.bind(new InetSocketAddress("127.0.0.1", port));
        } catch (Exception e) {
            Log.e(TAG, "Cannot bind port " + port + ": " + e.getMessage(), e);
            publishStatus("Cannot bind port " + port + "\n" + e.getMessage());
            return;
        }
        while (running.get()) {
            Socket client = null;
            Thread cmdThread = null;
            try {
                client = serverSocket.accept();
                client.setTcpNoDelay(true);
                clientConnected.set(true);
                outQueue.clear();
                final Socket connected = client;
                cmdThread = new Thread(() -> commandLoop(connected), "cam-ppg-cmd");
                cmdThread.setDaemon(true);
                cmdThread.start();
                OutputStream out = client.getOutputStream();
                while (running.get()) {
                    String line = outQueue.poll(500, java.util.concurrent.TimeUnit.MILLISECONDS);
                    if (line == null) {
                        continue;
                    }
                    out.write(line.getBytes(StandardCharsets.US_ASCII));
                    out.flush();
                }
            } catch (Exception e) {
                Log.w(TAG, "Client loop ended: " + e.getMessage());
            } finally {
                clientConnected.set(false);
                if (client != null) {
                    try {
                        client.close();
                    } catch (Exception ignored) {
                    }
                }
                if (cmdThread != null) {
                    cmdThread.interrupt();
                }
            }
        }
    }

    /** Host → device commands on the same TCP stream (one line per command). */
    private void commandLoop(Socket client) {
        try (BufferedReader in = new BufferedReader(
                new InputStreamReader(client.getInputStream(), StandardCharsets.US_ASCII))) {
            String line;
            while (running.get() && (line = in.readLine()) != null) {
                String cmd = line.trim();
                if (cmd.isEmpty()) {
                    continue;
                }
                if ("CALIBRATE".equalsIgnoreCase(cmd)) {
                    Log.i(TAG, "Host requested AE calibration");
                    requestCalibration();
                } else {
                    Log.w(TAG, "Unknown host command: " + cmd);
                }
            }
        } catch (Exception e) {
            Log.w(TAG, "Command loop ended: " + e.getMessage());
        }
    }

    private void stopServer() {
        if (serverSocket != null) {
            try {
                serverSocket.close();
            } catch (Exception ignored) {
            }
            serverSocket = null;
        }
        if (serverThread != null) {
            serverThread.interrupt();
            serverThread = null;
        }
    }

    private void enqueue(String line) {
        if (!outQueue.offer(line)) {
            outQueue.poll();
            outQueue.offer(line);
        }
    }

    private void openCamera() {
        try {
            cameraId = pickFrontCamera();
            if (cameraId == null) {
                publishStatus("No front camera found.");
                return;
            }
            CameraCharacteristics chars = cameraManager.getCameraCharacteristics(cameraId);
            StreamConfigurationMap map = chars.get(
                    CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
            if (map == null) {
                publishStatus("No stream configuration for front camera.");
                return;
            }
            frameSize = pickSmallSize(map.getOutputSizes(ImageFormat.YUV_420_888));
            fpsRange = pickFpsRange(chars.get(
                    CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES));
            activeArray = chars.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE);
            Integer maxAe = chars.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AE);
            maxAeRegions = maxAe == null ? 0 : maxAe;
            Integer maxAwb = chars.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AWB);
            maxAwbRegions = maxAwb == null ? 0 : maxAwb;
            aeCompRange = chars.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_RANGE);

            imageReader = ImageReader.newInstance(
                    frameSize.getWidth(), frameSize.getHeight(), ImageFormat.YUV_420_888, 2);
            imageReader.setOnImageAvailableListener(this::onImage, cameraHandler);

            if (ContextCompat.checkSelfPermission(appContext, Manifest.permission.CAMERA)
                    != PackageManager.PERMISSION_GRANTED) {
                publishStatus("Camera permission denied.");
                return;
            }
            cameraManager.openCamera(cameraId, stateCallback, cameraHandler);
            Log.i(TAG, "Opened front camera " + cameraId
                    + " @ " + frameSize + " fpsRange=" + fpsRange);
        } catch (CameraAccessException | SecurityException e) {
            Log.e(TAG, "openCamera failed: " + e.getMessage(), e);
            publishStatus("Camera open failed:\n" + e.getMessage());
        }
    }

    private String pickFrontCamera() throws CameraAccessException {
        for (String id : cameraManager.getCameraIdList()) {
            Integer facing = cameraManager.getCameraCharacteristics(id)
                    .get(CameraCharacteristics.LENS_FACING);
            if (facing != null && facing == CameraCharacteristics.LENS_FACING_FRONT) {
                return id;
            }
        }
        return null;
    }

    private static Size pickSmallSize(Size[] sizes) {
        Size best = null;
        for (Size s : sizes) {
            if (s.getWidth() < 176) {
                continue;
            }
            if (best == null || (long) s.getWidth() * s.getHeight()
                    < (long) best.getWidth() * best.getHeight()) {
                best = s;
            }
        }
        if (best == null) {
            best = Collections.max(Arrays.asList(sizes),
                    (a, b) -> Long.compare((long) b.getWidth() * b.getHeight(),
                            (long) a.getWidth() * a.getHeight()));
        }
        return best;
    }

    private static Range<Integer> pickFpsRange(Range<Integer>[] ranges) {
        if (ranges == null || ranges.length == 0) {
            return null;
        }
        Range<Integer> best = null;
        for (Range<Integer> r : ranges) {
            if (best == null || fpsRangeScore(r) > fpsRangeScore(best)) {
                best = r;
            }
        }
        return best;
    }

    private static int fpsRangeScore(Range<Integer> r) {
        int lo = r.getLower();
        int hi = r.getUpper();
        boolean fixed = lo == hi;
        int overshoot = Math.max(0, hi - TARGET_FPS);
        int undershoot = Math.max(0, TARGET_FPS - hi);
        return (fixed ? 1_000_000 : 0) - 10_000 * overshoot - 100 * undershoot - lo;
    }

    private final CameraDevice.StateCallback stateCallback = new CameraDevice.StateCallback() {
        @Override
        public void onOpened(@NonNull CameraDevice device) {
            cameraDevice = device;
            createSession();
        }

        @Override
        public void onDisconnected(@NonNull CameraDevice device) {
            device.close();
            cameraDevice = null;
        }

        @Override
        public void onError(@NonNull CameraDevice device, int error) {
            Log.e(TAG, "Camera error " + error);
            device.close();
            cameraDevice = null;
            publishStatus("Camera error " + error);
        }
    };

    private void createSession() {
        try {
            final CaptureRequest.Builder builder =
                    cameraDevice.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW);
            builder.addTarget(imageReader.getSurface());
            applyBaseAe(builder);

            cameraDevice.createCaptureSession(
                    Collections.singletonList(imageReader.getSurface()),
                    new CameraCaptureSession.StateCallback() {
                        @Override
                        public void onConfigured(@NonNull CameraCaptureSession session) {
                            captureSession = session;
                            try {
                                session.setRepeatingRequest(builder.build(), null, cameraHandler);
                                publishStatus("Front-camera PPG streaming on port " + port);
                            } catch (CameraAccessException e) {
                                Log.e(TAG, "setRepeatingRequest failed: " + e.getMessage(), e);
                            }
                        }

                        @Override
                        public void onConfigureFailed(@NonNull CameraCaptureSession session) {
                            Log.e(TAG, "Capture session config failed");
                            publishStatus("Capture session failed");
                        }
                    },
                    cameraHandler);
        } catch (CameraAccessException e) {
            Log.e(TAG, "createSession failed: " + e.getMessage(), e);
        }
    }

    private void applyBaseAe(CaptureRequest.Builder builder) {
        builder.set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_AUTO);
        builder.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON);
        if (fpsRange != null) {
            builder.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, fpsRange);
        }
        MeteringRectangle[] region = centreMeteringRegion();
        if (region != null) {
            builder.set(CaptureRequest.CONTROL_AE_REGIONS, region);
            if (maxAwbRegions >= 1) {
                builder.set(CaptureRequest.CONTROL_AWB_REGIONS, region);
            }
        }
        if (aeCompRange != null) {
            builder.set(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION, aeComp);
        }
    }

    private MeteringRectangle[] centreMeteringRegion() {
        if (activeArray == null || maxAeRegions < 1) {
            return null;
        }
        int w = activeArray.width();
        int h = activeArray.height();
        int rw = Math.max(1, (int) (w * roiFraction));
        int rh = Math.max(1, (int) (h * roiFraction));
        int x0 = activeArray.left + (w - rw) / 2;
        int y0 = activeArray.top + (h - rh) / 2;
        return new MeteringRectangle[]{
                new MeteringRectangle(x0, y0, rw, rh, MeteringRectangle.METERING_WEIGHT_MAX)};
    }

    private void reissueRepeating(boolean lock) {
        if (captureSession == null || cameraDevice == null) {
            return;
        }
        try {
            CaptureRequest.Builder builder =
                    cameraDevice.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW);
            builder.addTarget(imageReader.getSurface());
            applyBaseAe(builder);
            // Always set both locks explicitly — omitting the key can leave a
            // previous lock latched on some HALs.
            builder.set(CaptureRequest.CONTROL_AE_LOCK, lock);
            builder.set(CaptureRequest.CONTROL_AWB_LOCK, lock);
            captureSession.setRepeatingRequest(builder.build(), null, cameraHandler);
        } catch (CameraAccessException e) {
            Log.e(TAG, "reissueRepeating failed: " + e.getMessage(), e);
        }
    }

    private void lockExposure(String detail) {
        reissueRepeating(true);
        aeLocked = true;
        calibrating = false;
        healthyStreak = 0;
        Log.i(TAG, "AE/AWB locked (aeComp=" + aeComp + ") " + detail);
        publishStatus("AE locked (aeComp=" + aeComp + ")");
    }

    private void finishCalibrationFailed(String reason) {
        calibrating = false;
        healthyStreak = 0;
        // Stay unlocked so a retry can hunt again; do not lock a crushed ROI.
        reissueRepeating(false);
        Log.w(TAG, "Calibration failed — " + reason + " (aeComp=" + aeComp + ")");
        publishStatus("Calibration failed — " + reason + "\nTap Calibrate to retry");
    }

    private void closeCamera() {
        if (captureSession != null) {
            try {
                captureSession.close();
            } catch (Exception ignored) {
            }
            captureSession = null;
        }
        if (cameraDevice != null) {
            cameraDevice.close();
            cameraDevice = null;
        }
        if (imageReader != null) {
            imageReader.close();
            imageReader = null;
        }
    }

    private void onImage(ImageReader reader) {
        Image image = reader.acquireLatestImage();
        if (image == null) {
            return;
        }
        try {
            float[] rgb = roiMeanRgb(image);
            long ts = System.currentTimeMillis();
            latestRgb.set(rgb);
            frameCounter++;
            updateFps(ts);
            enqueue(String.format(Locale.US, "%d,%.4f,%.4f,%.4f\n",
                    ts, rgb[1], rgb[0], rgb[2]));
            maybeSettleExposure(rgb);
            if (listener != null) {
                listener.onStats(
                        clientConnected.get(), frameSize, fps,
                        rgb[0], rgb[1], rgb[2], frameCounter);
            }
        } catch (Exception e) {
            Log.e(TAG, "Frame processing failed: " + e.getMessage(), e);
        } finally {
            image.close();
        }
    }

    /**
     * One-shot settle while {@link #calibrating}. No-op unless the user started
     * a pass via {@link #requestCalibration()}.
     */
    private void maybeSettleExposure(float[] rgb) {
        if (!calibrating) {
            return;
        }
        float r = rgb[0];
        float g = rgb[1];
        float b = rgb[2];
        float mx = Math.max(r, Math.max(g, b));
        boolean clippingHigh = mx >= CLIP_HI || g >= GREEN_HI;
        boolean greenCrushed = g <= GREEN_LO;
        boolean fingerLike = g > 0.5f && r >= g * FINGER_RG_MIN && r >= b * 1.2f;
        boolean healthy = fingerLike && !clippingHigh && !greenCrushed && g < GREEN_HI;

        if (healthy) {
            healthyStreak++;
            if (healthyStreak >= STABLE_FRAMES) {
                lockExposure("healthy ROI");
            }
            return;
        }
        healthyStreak = 0;

        if (frameCounter - calibStartFrame >= MAX_CALIB_FRAMES) {
            if (!greenCrushed && !clippingHigh && mx > GREEN_LO) {
                lockExposure("timeout best-effort");
            } else {
                finishCalibrationFailed("green still unusable — cover lens fully");
            }
            return;
        }

        // Wait for a finger-like scene before burning aeComp steps on ambient.
        if (!fingerLike && !greenCrushed) {
            return;
        }
        if (frameCounter < nextAdjustFrame) {
            return;
        }

        int lo = aeCompRange == null ? 0 : aeCompRange.getLower();
        int hi = aeCompRange == null ? 0 : aeCompRange.getUpper();
        int before = aeComp;
        if (clippingHigh) {
            aeComp = Math.max(lo, aeComp - 1);
        } else if (greenCrushed || (fingerLike && g < 12f)) {
            aeComp = Math.min(hi, aeComp + 1);
        } else {
            return;
        }
        if (aeComp != before) {
            reissueRepeating(false);
            nextAdjustFrame = frameCounter + ADJUST_EVERY_FRAMES;
            Log.i(TAG, "aeComp → " + aeComp
                    + " (g=" + String.format(Locale.US, "%.1f", g)
                    + " r=" + String.format(Locale.US, "%.1f", r) + ")");
        }
    }

    private float[] roiMeanRgb(Image image) {
        int w = image.getWidth();
        int h = image.getHeight();
        int roiW = Math.max(2, (int) (w * roiFraction));
        int roiH = Math.max(2, (int) (h * roiFraction));
        int x0 = (w - roiW) / 2;
        int y0 = (h - roiH) / 2;
        int x1 = x0 + roiW;
        int y1 = y0 + roiH;

        Image.Plane[] planes = image.getPlanes();
        double sumY = planeMean(planes[0], x0, y0, x1, y1);
        double sumU = planeMean(planes[1], x0 / 2, y0 / 2, x1 / 2, y1 / 2);
        double sumV = planeMean(planes[2], x0 / 2, y0 / 2, x1 / 2, y1 / 2);

        double c = sumY - 16.0;
        double d = sumU - 128.0;
        double e = sumV - 128.0;
        float r = clamp8(1.164 * c + 1.596 * e);
        float g = clamp8(1.164 * c - 0.391 * d - 0.813 * e);
        float b = clamp8(1.164 * c + 2.018 * d);
        return new float[]{r, g, b};
    }

    private static double planeMean(Image.Plane plane, int x0, int y0, int x1, int y1) {
        ByteBuffer buf = plane.getBuffer();
        int rowStride = plane.getRowStride();
        int pixStride = plane.getPixelStride();
        int limit = buf.limit();
        long sum = 0;
        int count = 0;
        for (int y = y0; y < y1; y += PIXEL_STEP) {
            int rowBase = y * rowStride;
            for (int x = x0; x < x1; x += PIXEL_STEP) {
                int idx = rowBase + x * pixStride;
                if (idx < 0 || idx >= limit) {
                    continue;
                }
                sum += buf.get(idx) & 0xFF;
                count++;
            }
        }
        return count == 0 ? 0.0 : (double) sum / count;
    }

    private static float clamp8(double v) {
        if (v < 0) {
            return 0f;
        }
        if (v > 255) {
            return 255f;
        }
        return (float) v;
    }

    private void updateFps(long now) {
        if (lastFrameMs != 0L) {
            float instant = 1000f / Math.max(1L, now - lastFrameMs);
            fps = fps == 0f ? instant : fps + 0.2f * (instant - fps);
        }
        lastFrameMs = now;
    }

    private void publishStatus(String text) {
        Log.i(TAG, text.replace('\n', ' '));
        if (listener != null) {
            listener.onStatus(text);
        }
    }
}
