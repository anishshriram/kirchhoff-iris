// Demo mode (Q13, roadmap 9.1). The one place the Uno does math on measurements
// (AGENTS.md hard rule 4): averaging y1-y3 over DEMO_ROUNDS, applying the stored C0
// line fit and taking the highest. Everything it uses is generated into flowers.h
// by kiris/demo_table.py.
#include "demo.h"

#include <avr/pgmspace.h>

#include "config.h"
#include "flowers.h"
#include "io.h"

namespace {

const int16_t BAR_FULL_MV = 1500;  // Q3: signal nodes stay within +-1.5 V of ref
const uint8_t BAR_X = 18;
const uint8_t BAR_W = 70;

bool buttonDown() { return digitalRead(BUTTON_PIN) == LOW; }

void waitForRelease() {
  while (buttonDown()) {
  }
  delay(30);  // debounce
}

void draw(U8G2 &oled, uint8_t flower, uint8_t truth, uint8_t pick, const int32_t yUv[3],
          uint8_t done, uint8_t correct, bool paused) {
  char text[24];
  oled.firstPage();
  do {
    oled.setFont(u8g2_font_6x10_tr);
    snprintf(text, sizeof text, "#%u true %s", flower + 1, SPECIES_NAMES[truth]);
    oled.drawStr(0, 9, text);
    snprintf(text, sizeof text, "pick %s %s", SPECIES_NAMES[pick], pick == truth ? "ok" : "X");
    oled.drawStr(0, 20, text);
    for (uint8_t k = 0; k < 3; k++) {
      const uint8_t top = 24 + 9 * k;
      snprintf(text, sizeof text, "y%u", k + 1);
      oled.drawStr(0, top + 8, text);
      const long mv = static_cast<long>(yUv[k] / 1000);
      const long clipped = mv < 0 ? 0 : (mv > BAR_FULL_MV ? BAR_FULL_MV : mv);
      oled.drawFrame(BAR_X, top, BAR_W, 7);
      oled.drawBox(BAR_X, top, static_cast<uint8_t>(clipped * BAR_W / BAR_FULL_MV), 7);
      snprintf(text, sizeof text, "%ld", mv);
      oled.drawStr(BAR_X + BAR_W + 3, top + 8, text);
    }
    snprintf(text, sizeof text, "%u/%u right%s", correct, done, paused ? " PAUSE" : "");
    oled.drawStr(0, 63, text);
  } while (oled.nextPage());
}

// One flower: set x1-x4, settle (Q10), average y1-y3 and pick the highest.
bool measureFlower(uint8_t flower, int32_t yUv[3]) {
  for (uint8_t d = 0; d < N_INPUT_DACS; d++) {
    if (!setDac(d, pgm_read_word(&FLOWER_CODES[flower][d]))) {
      return false;
    }
  }
  delay(SETTLE_MS);
  int32_t sum[3] = {0, 0, 0};
  int16_t codes[N_MEAS_CODES];
  uint16_t slow = 0;
  for (uint8_t r = 0; r < DEMO_ROUNDS; r++) {
    if (!measureRound(codes, slow, 0, DEFAULT_DISCARD)) {
      return false;
    }
    for (uint8_t k = 0; k < 3; k++) {
      sum[k] += codes[Y_SLOT[k]];
    }
  }
  for (uint8_t k = 0; k < 3; k++) {
    // Mean code times the C0 scale, in 64-bit: 4 x 32767 codes x 1.25e8 pV fits.
    const int64_t pv = static_cast<int64_t>(sum[k]) * Y_PV_PER_CODE[k] / DEMO_ROUNDS;
    yUv[k] = static_cast<int32_t>(pv / 1000000) + Y_OFFSET_UV[k];
  }
  return true;
}

}  // namespace

bool demoRequestedAtBoot() {
  pinMode(BUTTON_PIN, INPUT_PULLUP);  // Q13: D5 button to GND
  delay(5);
  return buttonDown();
}

void demoRun(U8G2 &oled) {
  waitForRelease();
  Serial.println(F("DEMO start: any byte stops it"));
  uint8_t done = 0;
  uint8_t correct = 0;
  bool paused = false;
  int32_t y[3] = {0, 0, 0};
  uint8_t flower = 0;
  while (Serial.available() == 0) {
    if (buttonDown()) {
      paused = !paused;
      waitForRelease();
    }
    if (paused) {
      continue;
    }
    if (!measureFlower(flower, y)) {
      Serial.println(F("ERR demo ADC or DAC failed"));
      break;
    }
    const uint8_t truth = pgm_read_byte(&FLOWER_SPECIES[flower]);
    uint8_t pick = 0;
    for (uint8_t k = 1; k < 3; k++) {
      if (y[k] > y[pick]) {
        pick = k;
      }
    }
    if (flower == 0) {
      done = 0;  // running accuracy restarts with every pass of the 150
      correct = 0;
    }
    done++;
    correct += pick == truth ? 1 : 0;
    Serial.print(F("DEMO "));
    Serial.print(flower + 1);
    Serial.print(' ');
    Serial.print(truth);
    Serial.print(' ');
    Serial.println(pick);
    draw(oled, flower, truth, pick, y, done, correct, paused);  // between measurements
    flower = static_cast<uint8_t>((flower + 1) % N_FLOWERS);
  }
  while (Serial.available() > 0) {
    Serial.read();
  }
  setAllDacsMid();
  oled.firstPage();  // back to instrument mode; no conversion is running
  do {
    oled.setFont(u8g2_font_6x10_tr);
    oled.drawStr(0, 12, "Kirchhoff-iris");
    oled.drawStr(0, 28, "instrument mode");
    oled.drawStr(0, 44, "demo stopped");
  } while (oled.nextPage());
  Serial.println(F("DEMO stopped"));
}
