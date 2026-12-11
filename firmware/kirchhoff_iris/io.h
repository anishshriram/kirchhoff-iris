// I2C access to the mux, the DACs and the ADCs (decisions Q8-Q10, DR-11).
#pragma once

#include <Arduino.h>

#include "config.h"

// Starts the I2C bus at I2C_HZ with a bus timeout, writes the ADS1115 RDY
// thresholds and sets every DAC to DAC_MID. Returns false if a device didn't answer.
bool ioBegin();

// Index into DAC_MUX_CHANNEL for mux channel `channel`, or -1 if no DAC sits there.
int8_t dacForMuxChannel(uint8_t channel);

// Writes `code` to DAC `dac` (an index into DAC_MUX_CHANNEL), never to EEPROM (Q8).
bool setDac(uint8_t dac, uint16_t code);

// Sets all five DACs to DAC_MID (the fail-safe, AGENTS.md hard rule 6).
bool setAllDacsMid();

// One round of Q10's simultaneous conversions: channel k on all three ADS at
// once, for k = 0..3. codes[chip * 4 + k] gets the raw code. `slowRdy` counts
// conversions whose RDY pin never fell within RDY_TIMEOUT_MS or whose OS bit
// had to be polled.
bool measureRound(int16_t codes[N_ADS * N_ADS_CHANNELS], uint16_t &slowRdy);

// The jig (Q7): ADS #3 A0-A2 one after another. codes gets 3 raw codes.
bool measureJig(int16_t codes[N_JIG_CHANNELS], uint16_t &slowRdy);
