import math

BOUNDS = (-10, 10)
VARIABLE_COUNT = 2


def fitness(*variables):
    """Computes z = 20 + x - 10*cos(2*pi*x) + y - 10*cos(2*pi*y) on [-10, 10]^2."""
    x = float(variables[0])
    y = float(variables[1])
    return (
        20.0
        + x
        - 10.0 * math.cos(2.0 * math.pi * x)
        + y
        - 10.0 * math.cos(2.0 * math.pi * y)
    )