# Lab 3: Microcontroller sound meter and clap counter

A XIAO ESP32-S3 Sense board listens through its microphone and works out how loud it is.

- **Task 1:** blink the onboard LED.
- **Task 2:** print the loudness (RMS) every 20 ms so you can watch it in the Serial Plotter.
- **Task 3:** sort the sound into 4 loudness levels. The LED is off when it's quiet and blinks faster as it gets louder.
- **Task 4:** send the readings to the laptop as small binary packets. Python scripts decode and log them.
- **Clap counter:** counts claps and shows them in a small window on the laptop.

## Files

| File / folder | What it is |
|---|---|
| `Task1_Blink/` ... `Task4_BinaryTelemetry/` | Arduino code for each task |
| `collect_measurements.py` | Records loudness readings from the board to a CSV file |
| `sound_led_monitor.py`, `telemetry_formatter.py` | Read and decode the Task 4 packets |
| `clap-counter/` | Clap counter Arduino code and laptop window (`clap_counter_gui.py`) |
| `Lab03_Report.pdf` | My report |

## Run it

1. In Arduino IDE, install **esp32 by Espressif Systems** (version 3.x).
2. Pick board **XIAO_ESP32S3**, your USB port, and set **USB CDC On Boot = Enabled**.
3. Open a task's `.ino` file and click Upload.
4. For the Python scripts, close the Arduino Serial Monitor first, then:

```
python -m pip install pyserial
python collect_measurements.py --port COM3
```

Replace `COM3` with your board's port (shown in Arduino IDE).

Tip: the loudness levels in Tasks 3 and 4 (`THRESHOLD_1`, `THRESHOLD_2`, `THRESHOLD_3`) are example values. Measure your own room with Task 2 and change them.
