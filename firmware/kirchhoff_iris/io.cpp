// I2C access to the mux, the DACs and the ADCs (decisions Q8-Q10, DR-11, DR-16, DR-29).
#include "io.h"

#include <Adafruit_MCP4725.h>
#include <Wire.h>

namespace {

// ADS1115 registers and config fields (datasheet section 8.6).
const uint8_t ADS_REG_CONVERSION = 0x00;
const uint8_t ADS_REG_CONFIG = 0x01;
const uint8_t ADS_REG_LO_THRESH = 0x02;
const uint8_t ADS_REG_HI_THRESH = 0x03;
const uint16_t ADS_OS = 0x8000;  // write: start a conversion; read: 1 = idle
// DR-29: MEAS slots 0-2 are AIN0-AIN3, AIN1-AIN3, AIN2-AIN3; slot 3 is AIN3 alone.
const uint16_t ADS_MUX_SLOT[N_ADS_CHANNELS] = {0x1000, 0x2000, 0x3000, 0x7000};
const uint16_t ADS_MUX_JIG[N_JIG_CHANNELS] = {0x4000, 0x5000, 0x6000};  // Q7: AIN0-AIN2 alone
const uint16_t ADS_PGA_4V096 = 0x0200;   // Q10: GAIN_ONE
const uint16_t ADS_MODE_SINGLE = 0x0100; // Q10: single shot
const uint16_t ADS_DR_128SPS = 0x0080;   // Q10: 128 SPS
const uint16_t ADS_COMP_QUE_1 = 0x0000;  // ALERT/RDY asserts after each conversion
const uint32_t I2C_TIMEOUT_US = 25000;   // a stuck bus returns an error instead of hanging

Adafruit_MCP4725 dac;

// DR-11: the only function that writes to the mux. mask 0 deselects every channel.
bool selectMux(uint8_t mask) {
  Wire.beginTransmission(MUX_ADDR);
  Wire.write(mask);
  return Wire.endTransmission() == 0;
}

bool selectDac(uint8_t dac) {
  return selectMux(static_cast<uint8_t>(1U << DAC_MUX_CHANNEL[dac]));
}

bool adsWrite(uint8_t chip, uint8_t reg, uint16_t value) {
  Wire.beginTransmission(ADS_ADDR[chip]);
  Wire.write(reg);
  Wire.write(static_cast<uint8_t>(value >> 8));
  Wire.write(static_cast<uint8_t>(value & 0xFF));
  return Wire.endTransmission() == 0;
}

bool adsRead(uint8_t chip, uint8_t reg, uint16_t &value) {
  Wire.beginTransmission(ADS_ADDR[chip]);
  Wire.write(reg);
  if (Wire.endTransmission() != 0) {
    return false;
  }
  if (Wire.requestFrom(ADS_ADDR[chip], static_cast<uint8_t>(2)) != 2) {
    return false;
  }
  const uint16_t high = static_cast<uint16_t>(Wire.read());
  const uint16_t low = static_cast<uint16_t>(Wire.read());
  value = static_cast<uint16_t>((high << 8) | low);
  return true;
}

// Q10: one config write starts a conversion. The RDY thresholds were set once in
// ioBegin, so nothing else crosses the bus while the chips convert.
bool adsStart(uint8_t chip, uint16_t mux) {
  const uint16_t config =
      ADS_OS | mux | ADS_PGA_4V096 | ADS_MODE_SINGLE | ADS_DR_128SPS | ADS_COMP_QUE_1;
  return adsWrite(chip, ADS_REG_CONFIG, config);
}

// Waits until every chip in [first, first + count) has pulled its RDY pin low,
// then confirms with each chip's OS bit (read only after the wait, so the bus
// stays quiet during conversions). slowRdy counts each conversion whose RDY pin
// never fell before RDY_TIMEOUT_MS (a dead pin, or a chip that lost its
// conversion-ready thresholds) and each whose OS bit still had to be polled.
// E1a (2026-12-11): a pin timeout alone used to go uncounted, because by then
// the OS bit is already set.
bool waitAndRead(uint8_t first, uint8_t count, int16_t *codes, uint16_t &slowRdy) {
  const uint32_t start = millis();
  bool lowSeen[N_ADS] = {};
  bool allLow = false;
  while (!allLow && millis() - start <= RDY_TIMEOUT_MS) {
    allLow = true;
    for (uint8_t c = first; c < first + count; c++) {
      if (digitalRead(ADS_RDY_PIN[c]) == LOW) {
        lowSeen[c] = true;
      } else {
        allLow = false;
      }
    }
  }
  for (uint8_t c = first; c < first + count; c++) {
    uint16_t config = 0;
    bool counted = !lowSeen[c];
    if (counted) {
      slowRdy++;  // RDY pin timeout
    }
    for (;;) {
      if (!adsRead(c, ADS_REG_CONFIG, config)) {
        return false;
      }
      if ((config & ADS_OS) != 0) {
        break;
      }
      if (!counted) {
        slowRdy++;
        counted = true;
      }
      if (millis() - start > 2UL * RDY_TIMEOUT_MS) {
        return false;
      }
    }
    uint16_t raw = 0;
    if (!adsRead(c, ADS_REG_CONVERSION, raw)) {
      return false;
    }
    codes[c - first] = static_cast<int16_t>(raw);  // raw two's-complement code (Q13)
  }
  return true;
}

}  // namespace

bool ioBegin() {
  Wire.begin();
  Wire.setClock(I2C_HZ);
  Wire.setWireTimeout(I2C_TIMEOUT_US, true);
  bool ok = true;
  for (uint8_t c = 0; c < N_ADS; c++) {
    pinMode(ADS_RDY_PIN[c], INPUT_PULLUP);  // ALERT/RDY is open drain
    // Conversion-ready mode: Hi_thresh MSB = 1, Lo_thresh MSB = 0 (datasheet 8.3.8).
    ok = adsWrite(c, ADS_REG_HI_THRESH, 0x8000) && ok;
    ok = adsWrite(c, ADS_REG_LO_THRESH, 0x0000) && ok;
  }
  ok = selectDac(0) && ok;
  ok = dac.begin(DAC_ADDR, &Wire) && ok;
  return setAllDacsMid() && ok;
}

int8_t dacForMuxChannel(uint8_t channel) {
  for (uint8_t d = 0; d < N_DACS; d++) {
    if (DAC_MUX_CHANNEL[d] == channel) {
      return static_cast<int8_t>(d);
    }
  }
  return -1;
}

bool setDac(uint8_t dacIndex, uint16_t code) {
  if (dacIndex >= N_DACS || code > DAC_MAX) {
    return false;
  }
  bool ok = selectDac(dacIndex);
  // Q8: false = no EEPROM write. Q9: pass I2C_HZ, or the library switches to 400 kHz.
  ok = ok && dac.setVoltage(code, false, I2C_HZ);
  return selectMux(0) && ok;
}

bool setAllDacsMid() {
  bool ok = true;
  for (uint8_t d = 0; d < N_DACS; d++) {
    ok = setDac(d, DAC_MID) && ok;  // try every DAC even if one fails
  }
  return ok;
}

// One input selection `mux` on chips [first, first + count) at once; round[c - first]
// gets chip c's code.
bool convertSlot(uint8_t first, uint8_t count, uint16_t mux, int16_t *round, uint16_t &slowRdy) {
  for (uint8_t c = first; c < first + count; c++) {
    if (!adsStart(c, mux)) {
      return false;
    }
  }
  return waitAndRead(first, count, round, slowRdy);
}

// Slot-order diagnostic (2026-12-17): the first conversion of every round reads
// about 3 mV off on every chip (C0 A0 slot dip; C1 14-50/14-57). Starting rounds at
// another slot, or throwing conversions away first, shows whether the error
// belongs to the A0 input or to the start of the round.
bool measureRound(int16_t codes[N_MEAS_CODES], uint16_t &slowRdy, uint8_t firstSlot,
                  uint8_t discard) {
  int16_t round[N_ADS];
  for (uint8_t i = 0; i < discard; i++) {
    if (!convertSlot(0, N_ADS, ADS_MUX_SLOT[firstSlot], round, slowRdy)) {
      return false;
    }
  }
  for (uint8_t n = 0; n < N_ADS_CHANNELS; n++) {
    const uint8_t k = (firstSlot + n) % N_ADS_CHANNELS;
    if (!convertSlot(0, N_ADS, ADS_MUX_SLOT[k], round, slowRdy)) {
      return false;
    }
    for (uint8_t c = 0; c < N_ADS; c++) {
      // DR-29 wire order: every chip's signals first, then every chip's ref.
      const uint8_t at = k < N_SIGNAL_SLOTS ? c * N_SIGNAL_SLOTS + k : N_ADS * N_SIGNAL_SLOTS + c;
      codes[at] = round[c];
    }
  }
  return true;
}

bool measureJig(int16_t codes[N_JIG_CHANNELS], uint16_t &slowRdy, uint8_t firstSlot,
                uint8_t discard) {
  const uint8_t start = firstSlot % N_JIG_CHANNELS;
  int16_t thrown = 0;
  for (uint8_t i = 0; i < discard; i++) {
    if (!convertSlot(JIG_ADS, 1, ADS_MUX_JIG[start], &thrown, slowRdy)) {
      return false;
    }
  }
  for (uint8_t n = 0; n < N_JIG_CHANNELS; n++) {
    const uint8_t k = (start + n) % N_JIG_CHANNELS;
    if (!convertSlot(JIG_ADS, 1, ADS_MUX_JIG[k], &codes[k], slowRdy)) {
      return false;
    }
  }
  return true;
}
