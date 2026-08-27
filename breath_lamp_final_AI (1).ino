// Breath Lamp — Final Integrated Sketch
// Edge Impulse trained classifier replaces the fixed threshold stress detection rule.
// The model collects 5 seconds of breath rate readings, runs inference, and decides
// "calm" or "stressed" — genuinely AI-driven, not a fixed rule.

#include <Adafruit_NeoPixel.h>
#include "Seeed_Arduino_mmWave.h"
#include <HardwareSerial.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <breath-stress-classifier_inferencing.h>  // Edge Impulse trained model

#define LED_PIN    D8
#define LED_COUNT  12

#define BUTTON_TOGGLE  D1
#define BUTTON_PROGRAM D2

#define SCREEN_WIDTH 128
#define SCREEN_HEIGHT 32

Adafruit_NeoPixel ring(LED_COUNT, LED_PIN, NEO_GRB + NEO_KHZ800);
Adafruit_SSD1306 display(SCREEN_WIDTH, SCREEN_HEIGHT, &Wire, -1);

HardwareSerial mmWaveSerial(0);
SEEED_MR60BHA2 mmWave;

float currentBreathRate = 0;

// --- Calibration state ---
bool calibrating = true;
unsigned long calibrationStart = 0;
const unsigned long calibrationDuration = 30000;
float calibrationSum = 0;
int calibrationSamples = 0;
float baselineRate = 0;

// --- Edge Impulse inference buffer ---
// Collects 5 seconds of readings at 10Hz = 50 samples, matching training window
#define INFERENCE_SAMPLES   EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE
float inferenceBuffer[INFERENCE_SAMPLES];
int inferenceIndex = 0;
unsigned long lastInferenceSample = 0;
const unsigned long inferenceSampleInterval = 100;  // 10Hz = 100ms between samples

// --- Stress state ---
bool stressed = false;
unsigned long stressSessionStart = 0;
int consecutiveStressedWindows = 0;        // how many consecutive 5s windows scored "stressed"
const int stressWindowsRequired = 3;       // must score stressed 3 times in a row (15s) before triggering
const unsigned long minBreathworkDuration = 20000;  // minimum 20 seconds of breathwork before it can exit

// --- Settled-message hold state ---
bool showingSettled = false;
unsigned long settledStart = 0;
const unsigned long settledHoldTime = 4000;

// --- Work/Relax mode ---
bool workMode = true;

// --- Button debounce ---
unsigned long lastToggleLPress = 0;
unsigned long lastProgramPress = 0;
const unsigned long debounceDelay = 300;

// --- Breath-pacer timing ---
const unsigned long inhaleTime = 4500;
const unsigned long holdTime1  = 500;
const unsigned long exhaleTime = 5500;
const unsigned long holdTime2  = 500;
const unsigned long fullCycle  = inhaleTime + holdTime1 + exhaleTime + holdTime2;

// --- RELAX mode colour journey ---
const uint8_t relaxPalette[3][3] = {
  {200, 60, 60},    // red
  {150, 60, 180},   // purple
  {220, 100, 160}   // pink
};
const unsigned long relaxJourneyDuration = 12000;

// --- BREATHE mode colours ---
const uint8_t breatheInhaleColour[3] = {70, 110, 220};   // blue
const uint8_t breatheExhaleColour[3] = {80, 200, 130};   // green

void setup() {
  Serial.begin(115200);
  ring.begin();
  ring.setBrightness(40);
  ring.show();
  mmWave.begin(&mmWaveSerial);

  pinMode(BUTTON_TOGGLE, INPUT_PULLUP);
  pinMode(BUTTON_PROGRAM, INPUT_PULLUP);

  if (!display.begin(SSD1306_SWITCHCAPVCC, 0x3C)) {
    Serial.println("Screen not found — check wiring");
  }
  display.setTextSize(2);
  display.setTextColor(SSD1306_WHITE);
  showScreenWord("RECORD");

  Serial.println("=== Breath Lamp — AI Classifier Active ===");
  calibrationStart = millis();
  Serial.println("Calibrating — breathe normally for 30 seconds...");
}

void loop() {
  checkButtons();

  // Read radar non-blocking
  if (mmWave.update(0)) {
    float rate;
    if (mmWave.getBreathRate(rate)) {
      currentBreathRate = rate;
      Serial.print("breath_rate: ");
      Serial.println(currentBreathRate);

      if (calibrating) {
        calibrationSum += currentBreathRate;
        calibrationSamples++;
      }
    }
  }

  // Calibration complete check
  if (calibrating && (millis() - calibrationStart >= calibrationDuration)) {
    calibrating = false;
    baselineRate = (calibrationSamples > 0) ? (calibrationSum / calibrationSamples) : currentBreathRate;
    Serial.print("Calibration complete. Baseline rate: ");
    Serial.println(baselineRate);
    // Clear the inference buffer ready for real use
    memset(inferenceBuffer, 0, sizeof(inferenceBuffer));
    inferenceIndex = 0;
  }

  // --- Edge Impulse inference (runs every 100ms after calibration) ---
  if (!calibrating && (millis() - lastInferenceSample >= inferenceSampleInterval)) {
    lastInferenceSample = millis();

    // Add current breath rate to the rolling buffer
    inferenceBuffer[inferenceIndex] = currentBreathRate;
    inferenceIndex = (inferenceIndex + 1) % INFERENCE_SAMPLES;

    // Once we have a full window of samples, run the classifier
    if (inferenceIndex == 0) {
      runClassifier();
    }
  }

  // --- LED behaviour ---
  if (showingSettled) {
    if (millis() - settledStart >= settledHoldTime) {
      showingSettled = false;
    } else {
      setAllPixels(ring.Color(80, 200, 130), 40);
    }
  } else if (calibrating) {
    showCalibrationPulse();
  } else if (stressed) {
    showBreathPacer();
  } else {
    showIdleGlow();
  }
}

// --- Edge Impulse classifier ---
void runClassifier() {
  // Build a signal from the inference buffer
  signal_t signal;
  int err = numpy::signal_from_buffer(inferenceBuffer, INFERENCE_SAMPLES, &signal);
  if (err != 0) {
    Serial.print("Signal error: ");
    Serial.println(err);
    return;
  }

  // Run the trained model
  ei_impulse_result_t result = { 0 };
  err = run_classifier(&signal, &result, false);
  if (err != EI_IMPULSE_OK) {
    Serial.print("Classifier error: ");
    Serial.println(err);
    return;
  }

  // Read the result — find which class scored highest
  float calmScore = 0;
  float stressedScore = 0;

  for (size_t ix = 0; ix < EI_CLASSIFIER_LABEL_COUNT; ix++) {
    Serial.print(result.classification[ix].label);
    Serial.print(": ");
    Serial.println(result.classification[ix].value);

    if (String(result.classification[ix].label) == "calm") {
      calmScore = result.classification[ix].value;
    }
    if (String(result.classification[ix].label) == "stressed") {
      stressedScore = result.classification[ix].value;
    }
  }

  // Decision logic — requires sustained stress across multiple windows, not just one spike
  bool modelSaysStressed = (stressedScore > 0.6);

  if (modelSaysStressed) {
    consecutiveStressedWindows++;
    Serial.print("Consecutive stressed windows: ");
    Serial.println(consecutiveStressedWindows);
  } else {
    consecutiveStressedWindows = 0;  // reset counter if any window comes back calm
  }

  // Trigger only after sustained stress across multiple consecutive windows
  if (!stressed && consecutiveStressedWindows >= stressWindowsRequired) {
    stressed = true;
    stressSessionStart = millis();
    consecutiveStressedWindows = 0;
    Serial.println("AI DECISION: STRESSED — activating breath-pacer.");
  }

  // Only allow exit from breathwork after the minimum session duration has passed
  if (stressed && !modelSaysStressed) {
    unsigned long sessionLength = millis() - stressSessionStart;
    if (sessionLength >= minBreathworkDuration) {
      stressed = false;
      showingSettled = true;
      settledStart = millis();
      showScreenWord("SETTLED");
      Serial.println("AI DECISION: CALM — breathing settled.");
    } else {
      Serial.println("Model says calm but minimum breathwork duration not reached yet — continuing.");
    }
  }
}

void checkButtons() {
  if (digitalRead(BUTTON_TOGGLE) == LOW && (millis() - lastToggleLPress > debounceDelay)) {
    lastToggleLPress = millis();
    workMode = !workMode;
    Serial.println(workMode ? "Switched to WORK mode" : "Switched to RELAX mode");
  }

  if (digitalRead(BUTTON_PROGRAM) == LOW && (millis() - lastProgramPress > debounceDelay)) {
    lastProgramPress = millis();
    calibrating = true;
    calibrationStart = millis();
    calibrationSum = 0;
    calibrationSamples = 0;
    memset(inferenceBuffer, 0, sizeof(inferenceBuffer));
    inferenceIndex = 0;
    consecutiveStressedWindows = 0;
    Serial.println("Recalibrating baseline for 30 seconds...");
  }
}

void showCalibrationPulse() {
  showScreenWord("RECORD");
  float pulsePhase = (millis() % 3000) / 3000.0;
  float pulseBrightness = (sin(pulsePhase * 2 * PI) + 1) / 2;
  int brightness = 15 + (pulseBrightness * 40);
  setAllPixels(ring.Color(70, 110, 220), brightness);
}

void showIdleGlow() {
  if (workMode) {
    showScreenWord("WORK");
    setAllPixels(ring.Color(255, 214, 170), 45);
  } else {
    showScreenWord("RELAX");
    float pulsePhase = (millis() % relaxJourneyDuration) / (float)relaxJourneyDuration;
    uint32_t colour = getRelaxColour(pulsePhase);
    float brightnessPhase = (millis() % 4000) / 4000.0;
    float brightnessWave = (sin(brightnessPhase * 2 * PI) + 1) / 2;
    int brightness = 20 + (brightnessWave * 35);
    setAllPixels(colour, brightness);
  }
}

void showBreathPacer() {
  showScreenWord("BREATHE");
  unsigned long elapsed = (millis() - stressSessionStart) % fullCycle;
  float brightnessCurve;
  float colourPhase;

  if (elapsed < inhaleTime) {
    float t = (float)elapsed / inhaleTime;
    brightnessCurve = smoothstep(t);
    colourPhase = smoothstep(t) * 0.3;
  } else if (elapsed < inhaleTime + holdTime1) {
    brightnessCurve = 1.0;
    colourPhase = 0.3;
  } else if (elapsed < inhaleTime + holdTime1 + exhaleTime) {
    float t = (float)(elapsed - inhaleTime - holdTime1) / exhaleTime;
    brightnessCurve = 1.0 - smoothstep(t);
    colourPhase = 0.3 + (smoothstep(t) * 0.7);
  } else {
    brightnessCurve = 0.0;
    colourPhase = 1.0;
  }

  float gammaCorrected = pow(brightnessCurve, 2.2);
  int brightness = 10 + (gammaCorrected * 80);
  uint32_t colour = blendColour(breatheInhaleColour, breatheExhaleColour, colourPhase);
  setAllPixels(colour, brightness);
}

float smoothstep(float t) {
  return t * t * (3.0 - 2.0 * t);
}

uint32_t getRelaxColour(float progress) {
  float scaled = progress * 3;
  int index = (int)scaled % 3;
  int nextIndex = (index + 1) % 3;
  float blend = scaled - (int)scaled;
  uint8_t r = relaxPalette[index][0] + (relaxPalette[nextIndex][0] - relaxPalette[index][0]) * blend;
  uint8_t g = relaxPalette[index][1] + (relaxPalette[nextIndex][1] - relaxPalette[index][1]) * blend;
  uint8_t b = relaxPalette[index][2] + (relaxPalette[nextIndex][2] - relaxPalette[index][2]) * blend;
  return ring.Color(r, g, b);
}

uint32_t blendColour(const uint8_t colourA[3], const uint8_t colourB[3], float phase) {
  uint8_t r = colourA[0] + (colourB[0] - colourA[0]) * phase;
  uint8_t g = colourA[1] + (colourB[1] - colourA[1]) * phase;
  uint8_t b = colourA[2] + (colourB[2] - colourA[2]) * phase;
  return ring.Color(r, g, b);
}

void setAllPixels(uint32_t colour, int brightness) {
  ring.setBrightness(brightness);
  for (int i = 0; i < LED_COUNT; i++) {
    ring.setPixelColor(i, colour);
  }
  ring.show();
}

String currentScreenWord = "";
void showScreenWord(String word) {
  if (word == currentScreenWord) return;
  currentScreenWord = word;
  display.clearDisplay();
  display.setTextSize(2);
  display.setCursor(4, 8);
  display.println(word);
  display.display();
}
