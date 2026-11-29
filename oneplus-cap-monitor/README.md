# OnePlus Cap monitor

Build & install:

```
cd oneplus-cap-monitor
./gradlew assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
# or: ./gradlew installDebug
```

## Activities

- **MainActivity** (launcher) — live capacitance heatmap. Vol+ record, Vol- exit.
- **CameraPpgActivity** — front-camera PPG streamer. Averages a centre ROI of
  each frame on-device and streams `deviceTsMs,green,red,blue` per frame over a
  localhost TCP socket (default port 5057). AE/AWB lock after ~1.5 s warm-up so
  the exposure loop doesn't flatten the pulse; a fixed fps range keeps the
  sample rate steady. Vol- exits.

  You don't launch it by hand — `oneplus_camera_ppg_monitor.py` grants the
  camera permission, sets up `adb forward`, and starts it via `am start`.
  Manual launch, if needed:

  ```
  adb shell pm grant com.screenbloodflow.onepluscap android.permission.CAMERA
  adb forward tcp:5057 tcp:5057
  adb shell am start -n com.screenbloodflow.onepluscap/.CameraPpgActivity \
      --ei port 5057 --ef roi 0.6
  ```
