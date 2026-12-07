#include <Arduino.h>
#include <ESP_I2S.h>
#include <math.h>
I2SClass microphone;
const int USER_LED = 21;
const uint32_t SAMPLE_RATE = 16000;
const size_t WINDOW_SAMPLES = 320;
int16_t samples[WINDOW_SAMPLES];
bool ledState = false;
void setUserLED(bool on) {
  ledState = on;
  digitalWrite(USER_LED, on ? LOW : HIGH);
}
float calculateRMS(const int16_t *data, size_t count) {
  if (count == 0) return 0.0f;
  float sum = 0;
  for (size_t i = 0; i < count; ++i) {
    float x = data[i] / 32768.0f;
    sum += x * x;
  }
  return sqrtf(sum / count);
}
void setup() {
  pinMode(USER_LED, OUTPUT);
  setUserLED(false);
  Serial.begin(115200);
  uint32_t started = millis();
  while (!Serial && (uint32_t)(millis() - started) < 3000) delay(10);
  microphone.setPinsPdmRx(42, 41);
  if (!microphone.begin(I2S_MODE_PDM_RX, SAMPLE_RATE,
                        I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_MONO)) {
    Serial.println("ERROR: microphone initialization failed");
    while (true) delay(1000);
  }
}
// Only process complete windows; never include old buffer contents.
bool readWindow() {
  size_t n = microphone.readBytes((char*)samples, sizeof(samples));
  if (n != sizeof(samples)) {
    setUserLED(false);
    return false;
  }
  return true;
}

// EXAMPLE starting points only. Replace using your board measurements.
const float THRESHOLD_1 = 0.005f;
const float THRESHOLD_2 = 0.020f;
const float THRESHOLD_3 = 0.080f;
static_assert(THRESHOLD_1 < THRESHOLD_2 && THRESHOLD_2 < THRESHOLD_3,
              "Thresholds must increase");
uint32_t lastToggleMs = 0, lastUpdateMs = 0;
uint32_t blinkInterval = 0;
float peakRMS = 0;
uint32_t chooseInterval(float rms) {
  if (rms <= THRESHOLD_1) return 0;
  if (rms <= THRESHOLD_2) return 500;
  if (rms <= THRESHOLD_3) return 150;
  return 40;
}
void updateBlinkLED(uint32_t intervalMs) {
  uint32_t now = millis();
  if (intervalMs == 0) {
    setUserLED(false);
    lastToggleMs = now;
    return;
  }
  uint32_t elapsed = (uint32_t)(now - lastToggleMs);
  if (elapsed >= intervalMs) {
    uint32_t toggles = elapsed / intervalMs;
    lastToggleMs += toggles * intervalMs;
    if (toggles % 2) setUserLED(!ledState);
  }
}

struct __attribute__((packed)) TelemetryPacket {
  uint8_t header;
  float rms;
  uint16_t interval;
  uint8_t led;
};
static_assert(sizeof(TelemetryPacket) == 8, "Packet must be 8 bytes");

void loop() {
  updateBlinkLED(blinkInterval);
  if (!readWindow()) return;
  float rms = calculateRMS(samples, WINDOW_SAMPLES);
  if (rms > peakRMS) peakRMS = rms;
  uint32_t now = millis();
  if ((uint32_t)(now - lastUpdateMs) >= 5000) {
    uint32_t nextInterval = chooseInterval(peakRMS);
    if (nextInterval != blinkInterval) {
      blinkInterval = nextInterval;
      lastToggleMs = now;
      setUserLED(blinkInterval != 0);
    }
    updateBlinkLED(blinkInterval);
    
TelemetryPacket packet{0xAA, peakRMS, (uint16_t)blinkInterval,
                           (uint8_t)(ledState ? 1 : 0)};
    Serial.write((uint8_t*)&packet, sizeof(packet));

    peakRMS = 0;
    lastUpdateMs = now;
  }
  updateBlinkLED(blinkInterval);
}
