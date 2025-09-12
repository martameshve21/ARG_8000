// Define the pin for the LED.
// On most ESP32 DevKit boards, the built-in LED is on GPIO 2.
const int ledPin = 2;  

void setup() {
  // Set the LED pin as an output
  pinMode(ledPin, OUTPUT);
}

void loop() {
  // Turn the LED on
  digitalWrite(ledPin, HIGH);
  delay(1000); // wait 1 second

  // Turn the LED off
  digitalWrite(ledPin, LOW);
  delay(1000); // wait 1 second
}
