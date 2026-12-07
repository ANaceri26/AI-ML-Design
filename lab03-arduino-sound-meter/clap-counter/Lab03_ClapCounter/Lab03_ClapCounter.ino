#include <Arduino.h>
#include <ESP_I2S.h>
#include <math.h>

I2SClass microphone;

#define WINDOW_SAMPLES 320
int16_t samples[WINDOW_SAMPLES];

float ON_THRESHOLD = 0.07; // You must test and tune this
float OFF_THRESHOLD = 0.03; // You must test and tune this
uint32_t MIN_GAP_MS = 120;
uint32_t QUIET_MS = 10;

uint8_t clapCount = 0;
bool armed = true;
bool haveAcceptedClap = false;
bool quietTracking = false;
uint32_t timeOfLastClap = 0;
uint32_t quietStartMs = 0;
uint32_t lastSendMs = 0;

struct __attribute__((packed)) TelemetryPacket {
    uint8_t header;
    float rms;
    uint8_t clapCount;
};
static_assert(sizeof(TelemetryPacket) == 6, "Packet size");

void sendTelemetry(float rms, uint8_t count) {
    if (!Serial) return;
    TelemetryPacket packet = { 0xAA, rms, count };
    Serial.write((uint8_t*)&packet, sizeof(packet));
}

void readAudioWindow(int16_t *buffer, size_t sampleCount) {
    size_t targetBytes = sampleCount * sizeof(int16_t);
    size_t filled = 0;
    while (filled < targetBytes) {
        size_t got = microphone.readBytes((char*)buffer + filled, targetBytes - filled);
        if (got == 0) {
            Serial.println("ERROR audio read failed reset board");
            while (true) { delay(1000); }
        }
        filled += got;
    }
}

float calculateRMS(int16_t *buffer, size_t sampleCount) {
    float sumSquares = 0;
    for (size_t i = 0; i < sampleCount; i++) {
        float normalized = (float)buffer[i] / 32768.0;
        sumSquares += (normalized * normalized);
    }
    return sqrt(sumSquares / sampleCount);
}

void setup() {
    Serial.begin(115200);
    
    microphone.setPinsPdmRx(42, 41);
    if (!microphone.begin(I2S_MODE_PDM_RX, 16000, I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_MONO)) {
        Serial.println("ERROR audio initialization failed");
        while (true) { delay(1000); }
    }
}

void loop() {
    readAudioWindow(samples, WINDOW_SAMPLES);
    float rms = calculateRMS(samples, WINDOW_SAMPLES);
    uint32_t now = millis();
    bool newClap = false;
    bool resetOccurred = false;

    if (Serial.available() > 0) {
        if (Serial.read() == 'R') {
            clapCount = 0;
            armed = true;
            haveAcceptedClap = false;
            quietTracking = false;
            resetOccurred = true;
        }
    }

    if (armed && rms > ON_THRESHOLD && (!haveAcceptedClap || (now - timeOfLastClap) >= MIN_GAP_MS)) {
        clapCount++;
        timeOfLastClap = now;
        haveAcceptedClap = true;
        armed = false;
        quietTracking = false;
        newClap = true;
    }

    if (!armed) {
        if (rms < OFF_THRESHOLD) {
            if (!quietTracking) {
                quietStartMs = now;
                quietTracking = true;
            }
            if (quietTracking && (now - quietStartMs) >= QUIET_MS && (now - timeOfLastClap) >= MIN_GAP_MS) {
                armed = true;
            }
        } else {
            quietTracking = false;
        }
    }

    if (newClap || resetOccurred || (now - lastSendMs) > 100) {
        sendTelemetry(rms, clapCount);
        lastSendMs = now;
    }
}