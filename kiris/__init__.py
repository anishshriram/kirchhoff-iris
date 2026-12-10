"""Kirchhoff-iris: measurement and modelling code for an analog Iris classifier.

A 4 -> 4 -> 3 ReLU network is computed by resistors, op-amps and precision
rectifiers on breadboards (decisions Q2, Q6). This package trains the network,
models the circuit op-amp by op-amp, talks to the instrument and analyses the
measurements, so that every node voltage is predicted and all error between
the ideal network and the hardware is explained (Q1).
"""

__version__ = "0.1.0"
