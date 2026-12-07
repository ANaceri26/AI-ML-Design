import argparse
import csv
import math
import struct
import time

def classify_interval(interval):
    if interval == 0:
        return "OFF (0 ms)", "Level 1: Background Noise"
    if interval >= 400:
        return f"Slow ({interval} ms)", "Level 2: Normal Talking"
    if interval >= 100:
        return f"Fast ({interval} ms)", "Level 3: Loud Talking"
    return f"Strobe ({interval} ms)", "Level 4: Extremely Loud"

def decode_packets(buffer):
    packets = []
    while buffer:
        try:
            start = buffer.index(0xAA)
        except ValueError:
            buffer.clear()
            break
        del buffer[:start]
        if len(buffer) < 8:
            break
        header, rms, interval, led = struct.unpack("<BfHB", buffer[:8])
        if (not math.isfinite(rms) or not 0 <= rms <= 1
                or interval not in (0, 40, 150, 500) or led not in (0, 1)):
            del buffer[0]
            continue
        packets.append((rms, interval, led))
        del buffer[:8]
    return packets

def main():
    import serial
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default="COM3")
    parser.add_argument("--output", default="telemetry.csv")
    args = parser.parse_args()
    buffer = bytearray()
    try:
        with serial.Serial(args.port, 115200, timeout=1) as ser, open(
                args.output, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["elapsed_s", "peak_rms", "interval_ms", "led", "level"])
            started = time.monotonic()
            print("RMS        | Blink Rate         | LED | Sound Classification")
            while True:
                buffer.extend(ser.read(max(1, ser.in_waiting)))
                for rms, interval, led in decode_packets(buffer):
                    rate, level = classify_interval(interval)
                    state = "ON" if led else "OFF"
                    print(f"{rms:<10.6f} | {rate:<18} | {state:<3} | {level}", flush=True)
                    writer.writerow([round(time.monotonic()-started, 3),
                                     rms, interval, state, level])
                    f.flush()
    except KeyboardInterrupt:
        print("Stopped. CSV saved.")
    except serial.SerialException as exc:
        raise SystemExit(f"{exc} Close Serial Monitor/Plotter and check --port.")

if __name__ == "__main__":
    main()
