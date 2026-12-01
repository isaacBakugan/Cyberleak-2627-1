import math

BOUNDS = (-10, 10)
VARIABLE_COUNT = 1


def fitness(*variables):
    """Computes y = sin^2(x) / x on [-10, 10], returning 0.0 at the x = 0 limit."""
    x = float(variables[0])
    if abs(x) < 1e-12:
        return 0.0
    return (math.sin(x) ** 2) / x