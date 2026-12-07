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

void loop() {
  if (!readWindow()) return;
  float rms = calculateRMS(samples, WINDOW_SAMPLES);
  Serial.print("RMS:");
  Serial.println(rms, 6);
}
