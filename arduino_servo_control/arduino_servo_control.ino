// Pin connections
const int dirPin = 2;  // direction pin
const int stepPin = 3; // step pin

unsigned long previousMillis = 0;
const unsigned long interval = 15000; // 15 seconds
bool direction = HIGH; // current direction state

void setup() {
  pinMode(dirPin, OUTPUT);
  pinMode(stepPin, OUTPUT);
  digitalWrite(dirPin, direction); // start direction
}

void loop() {
  // Step pulse
  digitalWrite(stepPin, HIGH);
  delayMicroseconds(5000);
  digitalWrite(stepPin, LOW);
  delayMicroseconds(5000);

  // Check if 15 seconds passed
  unsigned long currentMillis = millis();
  if (currentMillis - previousMillis >= interval) {
    previousMillis = currentMillis;
    
    // Toggle direction
    direction = !direction;
    digitalWrite(dirPin, direction);
  }
}
