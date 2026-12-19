// Kirchhoff-iris instrument firmware (decisions Q13, DR-11, DR-16, DR-29).
//
// Plain-text lines at 115200 baud. Commands, and the lines they reply with:
//   SET c1 c2 c3 c4  -> OK SET                 write x1-x4 DAC codes (0-4095)
//   MEAS n           -> n x "D <16 codes>", then "END MEAS n slow"
//                       DR-29 wire order: ADS #1-#4 slots 0-2 (A0-A3, A1-A3, A2-A3),
//                       then A3 single-ended on ADS #1-#4: x1 x2 x3 h1 h2 h3 y1 y2 y3
//                       x4 h4 spare ref_1 ref_2 ref_3 ref_4
//   JIG n            -> n x "J <3 codes>", then "END JIG n slow"   (ADS #3 A0-A2)
//   CH k v           -> OK CH                  DAC on mux channel k (spare = CH 6)
//   PING             -> OK PING                keep-alive (DR-16)
//   ORDER f d        -> OK ORDER               rounds start at slot f (0-3), after d
//                       thrown-away conversions (0-3); 0 1 at start-up (DR-27).
//                       Output order unchanged; VER shows order=f,d
//   VER              -> VER kirchhoff_iris <git> <settings>; adc=diff4 names the layout
//   DEMO             -> demo mode (Q13): "DEMO <flower> <true> <pick>" per flower until
//                       any byte arrives, then "DEMO stopped" and every DAC at 2048.
//                       D5 held to GND at power-up starts it with no PC.
// Errors reply "ERR <reason>". "slow" counts conversions whose RDY pin didn't
// fall within the timeout or that had to be polled. On start-up: "READY kirchhoff_iris
// <git>". With no command for FAILSAFE_MS: every DAC to 2048 and "FAILSAFE".
//
// The Uno does no math on measurements: it returns raw ADC codes (Q13).
// D0/D1 are the USB serial port and are never used as pins. The OLED is drawn
// once at start-up, never during conversions (Q13, AGENTS.md hard rule 6).
#include <U8g2lib.h>
#include <stdlib.h>
#include <string.h>

#include "config.h"
#include "demo.h"
#include "io.h"

namespace {

const uint8_t LINE_MAX = 48;
char line[LINE_MAX + 1];
uint8_t lineLength = 0;
bool lineTooLong = false;

uint32_t lastCommandMs = 0;
uint32_t lastDacWriteMs = 0;
bool failsafeActive = false;
uint8_t firstSlot = 0;  // ORDER: back to 0 DEFAULT_DISCARD on every reset (port open resets)
uint8_t discardCount = DEFAULT_DISCARD;

U8G2_SSD1306_128X64_NONAME_1_HW_I2C oled(U8G2_R0);  // Q13: page-buffer mode

// Parses a whole token as an unsigned integer in [0, maximum].
bool parseUnsigned(const char *token, uint16_t maximum, uint16_t &value) {
  if (token == nullptr || *token == '\0') {
    return false;
  }
  char *end = nullptr;
  const long parsed = strtol(token, &end, 10);
  if (*end != '\0' || parsed < 0 || parsed > static_cast<long>(maximum)) {
    return false;
  }
  value = static_cast<uint16_t>(parsed);
  return true;
}

bool noMoreTokens() { return strtok(nullptr, " ") == nullptr; }

void reply(const __FlashStringHelper *text) { Serial.println(text); }

void drawStartupScreen() {
  oled.setI2CAddress(OLED_ADDR * 2);  // U8g2 takes the 8-bit address
  oled.setBusClock(I2C_HZ);           // Q9: U8g2 would otherwise use 400 kHz
  oled.begin();
  oled.firstPage();
  do {
    oled.setFont(u8g2_font_6x10_tr);
    oled.drawStr(0, 12, "Kirchhoff-iris");
    oled.drawStr(0, 28, "instrument mode");
    oled.drawStr(0, 44, "fw " FW_GIT);
  } while (oled.nextPage());
}

void commandSet() {
  uint16_t codes[N_INPUT_DACS];
  for (uint8_t i = 0; i < N_INPUT_DACS; i++) {
    if (!parseUnsigned(strtok(nullptr, " "), DAC_MAX, codes[i])) {
      reply(F("ERR SET needs 4 codes 0-4095"));
      return;
    }
  }
  if (!noMoreTokens()) {
    reply(F("ERR SET needs 4 codes 0-4095"));
    return;
  }
  bool ok = true;
  for (uint8_t i = 0; i < N_INPUT_DACS; i++) {
    ok = setDac(i, codes[i]) && ok;
  }
  lastDacWriteMs = millis();
  reply(ok ? F("OK SET") : F("ERR DAC write failed"));
}

void commandCh() {
  uint16_t channel = 0;
  uint16_t code = 0;
  if (!parseUnsigned(strtok(nullptr, " "), 7, channel) ||
      !parseUnsigned(strtok(nullptr, " "), DAC_MAX, code) || !noMoreTokens()) {
    reply(F("ERR CH needs a mux channel and a code 0-4095"));
    return;
  }
  const int8_t dacIndex = dacForMuxChannel(static_cast<uint8_t>(channel));
  if (dacIndex < 0) {
    reply(F("ERR no DAC on that mux channel (DR-11: 0 1 4 5 6)"));
    return;
  }
  const bool ok = setDac(static_cast<uint8_t>(dacIndex), code);
  lastDacWriteMs = millis();
  reply(ok ? F("OK CH") : F("ERR DAC write failed"));
}

void commandOrder() {
  uint16_t first = 0;
  uint16_t discard = 0;
  if (!parseUnsigned(strtok(nullptr, " "), N_ADS_CHANNELS - 1, first) ||
      !parseUnsigned(strtok(nullptr, " "), MAX_DISCARD, discard) || !noMoreTokens()) {
    reply(F("ERR ORDER needs a first slot 0-3 and a discard count 0-3"));
    return;
  }
  firstSlot = static_cast<uint8_t>(first);
  discardCount = static_cast<uint8_t>(discard);
  reply(F("OK ORDER"));
}

void waitForSettle() {
  while (millis() - lastDacWriteMs < SETTLE_MS) {
  }
}

void printCodes(char tag, const int16_t *codes, uint8_t count) {
  Serial.print(tag);
  for (uint8_t i = 0; i < count; i++) {
    Serial.print(' ');
    Serial.print(codes[i]);
  }
  Serial.println();
  // Q10: a MEAS line (~100 bytes) overflows the 64-byte TX buffer; finish sending it so
  // no serial traffic from this chip overlaps the next round's conversions. The USB
  // chip still forwards the line afterwards; whether that disturbs the first slot is
  // what ORDER tests (2026-12-17).
  Serial.flush();
}

void commandMeasure(bool jig) {
  uint16_t rounds = 0;
  if (!parseUnsigned(strtok(nullptr, " "), MAX_ROUNDS, rounds) || rounds == 0 ||
      !noMoreTokens()) {
    reply(F("ERR needs a round count 1-10000"));
    return;
  }
  waitForSettle();
  uint16_t slow = 0;
  int16_t codes[N_MEAS_CODES];
  for (uint16_t r = 0; r < rounds; r++) {
    const bool ok = jig ? measureJig(codes, slow, firstSlot, discardCount)
                        : measureRound(codes, slow, firstSlot, discardCount);
    if (!ok) {
      reply(F("ERR ADC read failed"));
      return;
    }
    if (jig) {
      printCodes('J', codes, N_JIG_CHANNELS);
    } else {
      printCodes('D', codes, N_MEAS_CODES);
    }
  }
  Serial.print(jig ? F("END JIG ") : F("END MEAS "));
  Serial.print(rounds);
  Serial.print(' ');
  Serial.println(slow);
}

void commandVersion() {
  Serial.print(F("VER kirchhoff_iris " FW_GIT " i2c_hz="));
  Serial.print(I2C_HZ);
  Serial.print(F(" gain="));
  Serial.print(ADC_GAIN);
  Serial.print(F(" sps="));
  Serial.print(ADC_SPS);
  Serial.print(F(" settle_ms="));
  Serial.print(SETTLE_MS);
  Serial.print(F(" failsafe_ms="));
  Serial.print(FAILSAFE_MS);
  Serial.print(F(" order="));
  Serial.print(firstSlot);
  Serial.print(',');
  Serial.print(discardCount);
  Serial.print(F(" dac_mux="));
  for (uint8_t d = 0; d < N_DACS; d++) {
    Serial.print(DAC_MUX_CHANNEL[d]);
    if (d + 1 < N_DACS) {
      Serial.print(',');
    }
  }
  Serial.println(F(" adc=diff4"));  // DR-29: the PC picks the channel layout from this
}

// Runs one complete line. Returns true if it was a valid command, which
// restarts the fail-safe timer (DR-16).
bool runCommand(char *text) {
  const char *name = strtok(text, " ");
  if (name == nullptr) {
    return false;
  }
  if (strcmp(name, "SET") == 0) {
    commandSet();
  } else if (strcmp(name, "MEAS") == 0) {
    commandMeasure(false);
  } else if (strcmp(name, "JIG") == 0) {
    commandMeasure(true);
  } else if (strcmp(name, "CH") == 0) {
    commandCh();
  } else if (strcmp(name, "ORDER") == 0) {
    commandOrder();
  } else if (strcmp(name, "PING") == 0) {
    reply(noMoreTokens() ? F("OK PING") : F("ERR PING takes no arguments"));
  } else if (strcmp(name, "VER") == 0) {
    commandVersion();
  } else if (strcmp(name, "DEMO") == 0) {
    if (!noMoreTokens()) {
      reply(F("ERR DEMO takes no arguments"));
      return false;
    }
    demoRun(oled);
    lastDacWriteMs = millis();
  } else {
    reply(F("ERR unknown command"));
    return false;
  }
  return true;
}

void readSerial() {
  while (Serial.available() > 0) {
    const char c = static_cast<char>(Serial.read());
    if (c == '\r') {
      continue;
    }
    if (c != '\n') {
      if (lineLength < LINE_MAX) {
        line[lineLength++] = c;
      } else {
        lineTooLong = true;
      }
      continue;
    }
    line[lineLength] = '\0';
    if (lineTooLong) {
      reply(F("ERR line too long"));
    } else if (lineLength > 0 && runCommand(line)) {
      lastCommandMs = millis();  // DR-16: timer restarts after the command completes
      failsafeActive = false;
    }
    lineLength = 0;
    lineTooLong = false;
  }
}

}  // namespace

void setup() {
  Serial.begin(SERIAL_BAUD);
  drawStartupScreen();
  const bool ok = ioBegin();
  lastCommandMs = millis();
  lastDacWriteMs = millis();
  Serial.println(F("READY kirchhoff_iris " FW_GIT));
  if (!ok) {
    reply(F("ERR I2C device missing at start-up"));
  }
  if (demoRequestedAtBoot()) {  // Q13: no PC, D5 to GND at power-up
    demoRun(oled);
    lastDacWriteMs = millis();
  }
  lastCommandMs = millis();
}

void loop() {
  readSerial();
  if (!failsafeActive && millis() - lastCommandMs > FAILSAFE_MS) {
    // AGENTS.md hard rule 6: the fail-safe returns every DAC to 2048.
    const bool ok = setAllDacsMid();
    lastDacWriteMs = millis();
    failsafeActive = true;
    reply(ok ? F("FAILSAFE") : F("FAILSAFE ERR DAC write failed"));
  }
}
