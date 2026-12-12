"""The BENCH test neuron on board D, as the fake bench wires it (roadmap 5.1, 5.2).

One precision-rectifier hidden neuron (Q6, DR-12) on half B of a spare MCP6002:
the swept inputs x1-x3 on the normal rows (w < 0), Rf to h, D1 from the (-) node to
the op-amp output, D2 from the output to h, (+) on a temporary ref (half A as a
follower of a 5V divider). Only Rf loads h, so h_off = Vos (DR-12).

Node voltages, relative to ref, for the ADS channels the bench wires them to
(`kiris.experiments.bench.CHANNELS`): x1-x3 read back at D's rows, h, the divider
behind the ref follower, and the op-amp output. With D2 on, the output sits a diode
drop above h; with it off, D1 holds the (-) node and the output a diode drop below.
`knee_v` rounds the kink like the real one (BENCH 2026-12-12: h up to 8 mV above
max(V_lin, Vos) near it), as a softplus of that width; 0 gives Q6's sharp kink.
"""

from dataclasses import dataclass

import numpy as np

from kiris import circuit
from kiris.convert import FloatArray

DIODE_DROP = 0.55  # 1N4148 at tens of uA (notebook 2026-12-11: output 0.4-0.6 V below ref)


@dataclass(frozen=True)
class BenchNeuron:
    """Parts of the fake BENCH neuron: Rf, the three weights (ohms) and Vos of both halves."""

    rf: float = 10_022.0
    weights: tuple[float, float, float] = (9_960.0, 10_000.0, 10_009.0)
    vos: float = 3.3e-3  # half B, C1 with C0 applied
    vos_ref_follower: float = 0.0  # half A: ref = divider + this
    knee_v: float = 0.0

    def nodes(self, x: FloatArray) -> dict[str, float]:
        """h, the op-amp output and the divider, relative to ref, for inputs x (3,) from ref."""
        inputs = [(r, np.asarray(v)) for r, v in zip(self.weights, x, strict=True)]
        v_lin = float(circuit.linear_stage(self.rf, inputs, self.vos)[0])
        h = float(circuit.rectify(np.array([v_lin]), self.vos)[0])
        if self.knee_v > 0:
            h = self.vos + self.knee_v * float(np.logaddexp(0.0, (v_lin - self.vos) / self.knee_v))
        on = v_lin > self.vos
        out = h + DIODE_DROP if on else self.vos - DIODE_DROP
        return {"h": h, "out": out, "div": -self.vos_ref_follower}
