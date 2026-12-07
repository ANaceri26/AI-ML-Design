import struct

def pack_telemetry(rms: float, interval: int, led: str) -> bytes:
    state = led.upper().strip()
    if state not in ("ON", "OFF"):
        raise ValueError("LED must be ON or OFF")
    if not 0 <= rms <= 1 or not 0 <= interval <= 65535:
        raise ValueError("RMS or interval out of range")
    return struct.pack("<BfHB", 0xAA, rms, interval, int(state == "ON"))

if __name__ == "__main__":
    sample_bytes = pack_telemetry(0.0421, 150, "ON")
    assert len(sample_bytes) == 8
    print("Length:", len(sample_bytes))
    print("Hex:", sample_bytes.hex(" "))
    print("Decoded:", struct.unpack("<BfHB", sample_bytes))
