import argparse
import csv
import time

CONDITIONS = [
    ("quiet", "Stay quiet for 10 seconds."),
    ("near_speech", "Talk normally at 15-20 cm for 10 seconds."),
    ("distant_speech", "Talk normally from about 1 m for 10 seconds."),
    ("loud_speech", "Talk loudly at 15-20 cm for 10 seconds."),
    ("clap", "Clap a few times during 10 seconds."),
]

def main():
    import serial
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default="COM3")
    args = parser.parse_args()
    try:
        with serial.Serial(args.port, 115200, timeout=1) as ser, open(
                "measurements.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["condition", "elapsed_s", "rms"])
            for condition, instruction in CONDITIONS:
                input(instruction + " Press Enter when ready.")
                ser.reset_input_buffer()
                # Discard any incomplete line at the capture boundary.
                ser.readline()
                started = time.monotonic()
                values = []
                while time.monotonic() - started < 10:
                    line = ser.readline().decode("ascii", errors="ignore").strip()
                    if not line.startswith("RMS:"):
                        continue
                    try:
                        rms = float(line[4:])
                    except ValueError:
                        continue
                    if not 0 <= rms <= 1:
                        continue
                    values.append(rms)
                    writer.writerow([condition, round(time.monotonic()-started, 3), rms])
                f.flush()
                if not values:
                    raise SystemExit("No readings. Upload Task2 and check your port.")
                values.sort()
                median = values[len(values)//2]
                print(f"{condition}: min={values[0]:.6f}, median={median:.6f}, "
                      f"max={values[-1]:.6f}, windows={len(values)}")
        print("Send measurements.csv back to finish calibration and the report.")
    except KeyboardInterrupt:
        print("Stopped. Any completed data is saved.")
    except serial.SerialException as exc:
        raise SystemExit(f"{exc} Close Arduino serial tools and check --port.")

if __name__ == "__main__":
    main()
