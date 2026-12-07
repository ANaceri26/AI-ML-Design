const int USER_LED = 21;
void setup() {
  pinMode(USER_LED, OUTPUT);
  digitalWrite(USER_LED, HIGH);
}
void loop() {
  digitalWrite(USER_LED, LOW);
  delay(100);
  digitalWrite(USER_LED, HIGH);
  delay(900);
}
