package com.screenbloodflow.onepluscap;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.view.View;

/**
 * Diverging capacitance heatmap: green (negative) -> white (0) -> red (positive).
 *
 * Uses a fixed symmetric colour range so the resting view stays flat/white and
 * only real contacts (large diff units) light up. Adjust {@link #LIMIT} to
 * trade sensitivity against a calm idle field.
 */
public class HeatmapView extends View {
    private static final float LIMIT = 600f;        // fixed +/- range in controller diff units

    private float[][] data;
    private final Paint cellPaint = new Paint();
    private final int[] colorMap = new int[256];

    public HeatmapView(Context context) {
        super(context);
        cellPaint.setStyle(Paint.Style.FILL);
        generateColorMap();
    }

    private void generateColorMap() {
        int centerIndex = 128;
        for (int i = 0; i < 256; i++) {
            if (i < centerIndex) {
                float ratio = (float) i / centerIndex;
                float curved = (float) Math.pow(ratio, 0.45f);
                int intensity = (int) (curved * 255);
                colorMap[i] = Color.rgb(intensity, 255, intensity);
            } else {
                float ratio = (float) (i - centerIndex) / (255 - centerIndex);
                int intensity = (int) ((1f - ratio) * 255);
                colorMap[i] = Color.rgb(255, intensity, intensity);
            }
        }
    }

    public void setData(float[][] newData) {
        this.data = newData;
        invalidate();
    }

    public float getLimit() {
        return LIMIT;
    }

    private int colorForValue(float value) {
        float normalized = (value + LIMIT) / (2f * LIMIT);
        normalized = Math.max(0f, Math.min(1f, normalized));
        int colorIndex = (int) (normalized * 255f);
        return colorMap[colorIndex];
    }

    @Override
    protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        if (data == null || data.length == 0) {
            canvas.drawColor(Color.BLACK);
            cellPaint.setColor(Color.WHITE);
            cellPaint.setTextSize(40f);
            cellPaint.setTextAlign(Paint.Align.CENTER);
            canvas.drawText("Waiting for capacitance data…", getWidth() / 2f, getHeight() / 2f, cellPaint);
            cellPaint.setStyle(Paint.Style.FILL);
            return;
        }

        int rows = data.length;
        int cols = data[0].length;
        float cellWidth = (float) getWidth() / cols;
        float cellHeight = (float) getHeight() / rows;

        for (int r = 0; r < rows; r++) {
            float top = r * cellHeight;
            float bottom = top + cellHeight + 1f;
            for (int c = 0; c < cols; c++) {
                float value = data[r][c];
                if (Float.isNaN(value) || Float.isInfinite(value)) {
                    cellPaint.setColor(Color.GRAY);
                } else {
                    cellPaint.setColor(colorForValue(value));
                }
                float left = c * cellWidth;
                canvas.drawRect(left, top, left + cellWidth + 1f, bottom, cellPaint);
            }
        }
    }
}
