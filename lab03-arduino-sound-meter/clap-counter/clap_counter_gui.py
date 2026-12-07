import math
import struct
import time
import tkinter as tk
from tkinter import messagebox
import serial

PORT = "COM9"
BAUD = 115200
PACKET = struct.Struct("<BfB")
HEADER = b"\xaa"

def extract_packets(buffer):
    packets = []
    while buffer:
        start = buffer.find(HEADER)
        if start < 0:
            buffer.clear()
            break
        del buffer[:start]
        if len(buffer) < PACKET.size:
            break
        fields = PACKET.unpack(buffer[:PACKET.size])
        _, rms, count = fields
        if not (math.isfinite(rms) and 0 <= rms <= 1):
            del buffer[0]
            continue
        del buffer[:PACKET.size]
        packets.append(fields)
    return packets

def main():
    root = tk.Tk()
    root.title("ELEC 3000 Clap Counter")
    root.geometry("560x260")
    root.minsize(480, 240)

    count_text = tk.StringVar(value="Clap Count 0")
    rms_text = tk.StringVar(value="RMS -")
    status = tk.StringVar(value="Waiting for board telemetry...")

    tk.Label(root, textvariable=count_text, font=("Arial", 32, "bold")).pack(pady=(22, 8))
    tk.Label(root, textvariable=rms_text, font=("Arial", 13)).pack()
    tk.Label(root, textvariable=status, wraplength=500).pack(pady=8)

    try:
        ser = serial.Serial(PORT, BAUD, timeout=0, write_timeout=0.2)
    except (serial.SerialException, OSError) as exc:
        messagebox.showerror("Serial port", str(exc), parent=root)
        root.destroy()
        return

    buffer = bytearray()
    last_packet = None
    opened_at = time.monotonic()

    def reset_count():
        try:
            ser.write(b"R")
            status.set("Reset requested waiting for board reply...")
        except (serial.SerialException, OSError) as exc:
            status.set("Reset failed " + str(exc))

    def close():
        if ser.is_open:
            ser.close()
        root.destroy()

    def poll():
        nonlocal last_packet
        try:
            available = min(ser.in_waiting, 4096)
            if available:
                buffer.extend(ser.read(available))
            now = time.monotonic()
            for _, rms, count in extract_packets(buffer):
                count_text.set(f"Clap Count {count}")
                rms_text.set(f"RMS {rms:.5f}")
                last_packet = time.monotonic()
                status.set("Connected count received from board")

            if last_packet is None and now - opened_at > 3:
                status.set("No packets check firmware port and format.")
            elif last_packet is not None and now - last_packet > 2:
                status.set("Telemetry paused check board connection.")
        except (serial.SerialException, OSError) as exc:
            status.set("Connection lost " + str(exc))
            return
        root.after(20, poll)

    tk.Button(root, text="Reset Count", command=reset_count, font=("Arial", 12)).pack(pady=5)
    root.protocol("WM_DELETE_WINDOW", close)
    root.after(20, poll)
    root.mainloop()

if __name__ == "__main__":
    main()