// Demo mode (decisions Q13, roadmap 9.1, DR-33): runs the 150 flowers through the
// network with no PC and shows the analog circuit's pick on the OLED.
#pragma once

#include <U8g2lib.h>

// True if the D5 button (or a jumper from D5 to GND) is held at start-up.
bool demoRequestedAtBoot();

// Runs flowers in a loop until a serial byte arrives. The button pauses and resumes.
// The OLED is drawn only between measurements (Q13, AGENTS.md hard rule 6). Every
// DAC is back at 2048 on return (hard rule 6's fail-safe level).
void demoRun(U8G2 &oled);
