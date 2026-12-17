// Kirchhoff-iris instrument firmware: pins, addresses and fixed settings.
//
// Every number the hardware depends on lives here (decisions Q8-Q10, Q13,
// DR-11, DR-16). The firmware does no math on measurements: it returns raw
// ADC codes and the PC converts them (Q13, AGENTS.md hard rule 4).
#pragma once

#include <Arduino.h>

#ifndef FW_GIT
#define FW_GIT "unknown"  // make firmware embeds the git hash (DR-16)
#endif

const uint32_t SERIAL_BAUD = 115200;  // Q13
const uint32_t I2C_HZ = 100000UL;     // Q9: 100 kHz until rise times are checked

const uint8_t MUX_ADDR = 0x70;  // Q9: TCA9548A, A0-A2 open
const uint8_t DAC_ADDR = 0x60;  // Q9, DR-11: every MCP4725 sits alone on a mux channel
const uint8_t OLED_ADDR = 0x3C;

// Q10: ADS #1 x1-x4, ADS #2 h1-h4, ADS #3 y1-y3 + ref.
const uint8_t N_ADS = 3;
const uint8_t N_ADS_CHANNELS = 4;
const uint8_t ADS_ADDR[N_ADS] = {0x48, 0x49, 0x4A};
const uint8_t ADS_RDY_PIN[N_ADS] = {2, 3, 4};  // Q10: ALERT/RDY, open drain
const uint8_t JIG_ADS = 2;                     // Q7: the jig reads ADS #3 A0-A2
const uint8_t N_JIG_CHANNELS = 3;

// DR-11: the only mux-channel table. Entries 0-3 drive x1-x4; entry 4 is the
// spare DAC (JIG excitation, C0 source). Channels 2, 3 and 7 are not used.
const uint8_t N_DACS = 5;
const uint8_t N_INPUT_DACS = 4;
const uint8_t DAC_MUX_CHANNEL[N_DACS] = {0, 1, 4, 5, 6};

const uint16_t DAC_MID = 2048;  // Q8 power-up level; also the fail-safe level
const uint16_t DAC_MAX = 4095;

const uint16_t SETTLE_MS = 5;       // Q10: wait after each DAC update before converting
const uint32_t FAILSAFE_MS = 3000;  // DR-16: no command for 3 s -> all DACs to 2048
const uint16_t RDY_TIMEOUT_MS = 20; // a 128 SPS conversion takes about 7.8 ms
const uint16_t MAX_ROUNDS = 10000;  // upper limit for MEAS n and JIG n
const uint8_t MAX_DISCARD = 3;      // ORDER: conversions thrown away at each round start
// DR-27: the first conversion of every round reads a node-dependent transient (DAC
// nodes about 0.1% low, h several mV high; slot runs 2026-12-17). One thrown-away
// conversion removes it, so every round starts with one (about 12 ms per MEAS round).
const uint8_t DEFAULT_DISCARD = 1;

// Q10: GAIN_ONE (+/-4.096 V), 128 SPS, single shot. Settings shown by VER.
const uint8_t ADC_GAIN = 1;
const uint8_t ADC_SPS = 128;
