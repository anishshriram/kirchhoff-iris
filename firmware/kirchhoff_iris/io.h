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

// One MEAS round (Q10, DR-29): slot k on all four ADS at once, for every k,
// starting at `firstSlot` and wrapping (0, 1, 2, 3 by default). Slots 0-2 read
// A0-A3, A1-A3, A2-A3; slot 3 reads A3 single-ended. `discard` conversions of the
// first slot run first and are thrown away. Either way the output order never
// changes: codes[chip * 3 + k] for slots 0-2, then codes[12 + chip] for slot 3.
// `slowRdy` counts conversions whose RDY pin never fell within RDY_TIMEOUT_MS or
// whose OS bit had to be polled, discarded ones included.
bool measureRound(int16_t codes[N_MEAS_CODES], uint16_t &slowRdy, uint8_t firstSlot,
                  uint8_t discard);

// The jig (Q7): ADS #3 A0-A2 one after another, starting at `firstSlot` modulo 3,
// after `discard` thrown-away conversions. codes gets 3 raw codes in A0-A2 order.
bool measureJig(int16_t codes[N_JIG_CHANNELS], uint16_t &slowRdy, uint8_t firstSlot,
                uint8_t discard);
