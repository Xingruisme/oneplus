package com.screenbloodflow.onepluscap;

import java.io.BufferedReader;
import java.io.DataOutputStream;
import java.io.IOException;
import java.io.InputStreamReader;

/**
 * Reads mutual-capacitance frames from the OnePlus Pad (OPD2203) Novatek
 * NT36532 touch controller via the kernel debug proc node.
 *
 * The controller exposes maps under {@code /proc/touchpanel/debug_info/}:
 *   - {@code delta}    → section {@code diff_data}   (current − factory baseline, ~8 Hz)
 *   - {@code baseline} → sections {@code basline_data} (kernel typo) and {@code raw_data} (~0.8 Hz)
 *
 * We poll {@code delta}/{@code diff_data}: it is already controller-baseline
 * subtracted (rests near zero) and refreshes fast enough for a live view.
 * Values are signed controller units, not calibrated farads. Grid is 38x54.
 */
public final class OpCapReader {
    public static final int ROWS = 38;
    public static final int COLS = 54;
    public static final int CELL_COUNT = ROWS * COLS;

    private static final String DELTA_PATH = "/proc/touchpanel/debug_info/delta";
    private static final String DELTA_SECTION = "diff_data";

    private static final Object SU_LOCK = new Object();

    private static Process suProcess;
    private static DataOutputStream suOut;
    private static BufferedReader suIn;

    private OpCapReader() {
    }

    /** Close the persistent root shell (call when the app exits). */
    public static void closeSuShell() {
        synchronized (SU_LOCK) {
            closeSuLocked();
        }
    }

    /** Read one 38x54 controller diff frame. */
    public static int[][] readDeltaFrame() throws Exception {
        String output = runSuScript("cat " + DELTA_PATH);
        return parseSection(output, DELTA_SECTION);
    }

    private static void ensureSuLocked() throws IOException {
        if (suProcess != null && suProcess.isAlive()) {
            return;
        }
        closeSuLocked();
        suProcess = Runtime.getRuntime().exec("su");
        suOut = new DataOutputStream(suProcess.getOutputStream());
        suIn = new BufferedReader(new InputStreamReader(suProcess.getInputStream()));
    }

    private static void closeSuLocked() {
        if (suIn != null) {
            try {
                suIn.close();
            } catch (IOException ignored) {
            }
            suIn = null;
        }
        if (suOut != null) {
            try {
                suOut.close();
            } catch (IOException ignored) {
            }
            suOut = null;
        }
        if (suProcess != null) {
            suProcess.destroy();
            try {
                suProcess.waitFor();
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
            suProcess = null;
        }
    }

    private static String runSuScript(String script) throws Exception {
        synchronized (SU_LOCK) {
            IOException lastIo = null;
            for (int attempt = 0; attempt < 2; attempt++) {
                try {
                    ensureSuLocked();
                    String marker = "CAP_DONE_" + System.nanoTime();
                    suOut.writeBytes(script);
                    suOut.writeBytes("\n");
                    suOut.writeBytes("echo " + marker + "\n");
                    suOut.flush();

                    StringBuilder output = new StringBuilder();
                    String line;
                    while ((line = suIn.readLine()) != null) {
                        if (marker.equals(line.trim())) {
                            return output.toString();
                        }
                        output.append(line).append('\n');
                    }
                    closeSuLocked();
                    throw new IllegalStateException("su shell closed before marker");
                } catch (IOException e) {
                    lastIo = e;
                    closeSuLocked();
                }
            }
            if (lastIo != null) {
                throw lastIo;
            }
            throw new IllegalStateException("su shell failed");
        }
    }

    /**
     * Extract one labeled section ({@code diff_data:}) from a touchpanel debug
     * dump. Each matrix row looks like {@code [ 0]   1,  -2,   3, ...}. Parsing
     * stops at the next {@code label:} line after the section's rows begin.
     */
    static int[][] parseSection(String raw, String section) {
        int[][] frame = new int[ROWS][COLS];
        boolean inSection = false;
        int rowIndex = 0;

        for (String rawLine : raw.split("\n")) {
            String line = rawLine.trim();
            if (line.isEmpty()) {
                continue;
            }
            if (line.endsWith(":")) {
                if (inSection && rowIndex > 0) {
                    break;
                }
                inSection = line.substring(0, line.length() - 1).equals(section);
                rowIndex = 0;
                continue;
            }
            if (!inSection) {
                continue;
            }
            // Strip a leading "[  n]" row label if present.
            int bracket = line.indexOf(']');
            String values = bracket >= 0 ? line.substring(bracket + 1) : line;
            int[] parsed = parseInts(values);
            if (parsed.length == 0) {
                continue;
            }
            if (rowIndex >= ROWS) {
                throw new IllegalStateException("More than " + ROWS + " rows in " + section);
            }
            if (parsed.length != COLS) {
                throw new IllegalStateException(
                        "Row " + rowIndex + " has " + parsed.length + " cols (expected " + COLS + ")");
            }
            frame[rowIndex++] = parsed;
        }

        if (rowIndex != ROWS) {
            throw new IllegalStateException(
                    "Section " + section + " had " + rowIndex + " rows (expected " + ROWS + ")");
        }
        return frame;
    }

    private static int[] parseInts(String text) {
        int len = text.length();
        int[] buffer = new int[COLS + 4];
        int count = 0;
        int i = 0;
        while (i < len) {
            char ch = text.charAt(i);
            boolean negative = false;
            if (ch == '-' && i + 1 < len && Character.isDigit(text.charAt(i + 1))) {
                negative = true;
                i++;
                ch = text.charAt(i);
            }
            if (Character.isDigit(ch)) {
                int value = 0;
                while (i < len && Character.isDigit(text.charAt(i))) {
                    value = value * 10 + (text.charAt(i) - '0');
                    i++;
                }
                if (count < buffer.length) {
                    buffer[count++] = negative ? -value : value;
                }
            } else {
                i++;
            }
        }
        int[] out = new int[count];
        System.arraycopy(buffer, 0, out, 0, count);
        return out;
    }

    public static float[][] subtractBaseline(int[][] frame, float[][] baseline) {
        float[][] delta = new float[ROWS][COLS];
        for (int r = 0; r < ROWS; r++) {
            for (int c = 0; c < COLS; c++) {
                delta[r][c] = frame[r][c] - baseline[r][c];
            }
        }
        return delta;
    }

    /**
     * Map the raw {@code [row][col]} controller grid to landscape display
     * orientation. The pad is used in landscape (54 sense cols across the long
     * edge, 38 drive rows down the short edge), so the grid maps directly.
     * Flip constants make it easy to correct if the physical mapping is mirrored.
     */
    private static final boolean FLIP_X = false;
    private static final boolean FLIP_Y = false;

    public static float[][] mapForLandscapeDisplay(float[][] data) {
        int rows = data.length;
        int cols = data[0].length;
        float[][] out = new float[rows][cols];
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                int dr = FLIP_Y ? rows - 1 - r : r;
                int dc = FLIP_X ? cols - 1 - c : c;
                out[dr][dc] = data[r][c];
            }
        }
        return out;
    }
}
