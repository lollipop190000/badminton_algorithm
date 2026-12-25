from screen import *


def grids():
    for kind in ["tired", "tired_avg", "resist"]:
        for a, ref in [(1, 0.91), (1.5, 1.0), (2.0, 1.05), (2.5, 1.08), (3, 1.1)]:
            for b in (1.25, 1.35, 1.45, 1.55):
                yield kind, a, b, ref
    for kind in ["front", "shift"]:
        for b in [1.12, 1.20, 1.25, 1.30, 1.35, 1.4, 1.45, 1.55, 1.6, 1.7, 1.8]:
            yield kind, 0.36, b
    for b in [1.575, 1.60, 1.625]:
        yield "arc", 0.36, b
    for a, ref in [(2.0, 1.07), (2.5, 1.10), (3, 1.12)]:
        for b in [1.20, 1.22, 1.24, 1.26, 1.28]:
            yield "receive", a, b, ref


if __name__ == "__main__":
    screen(grids(), "refine.csv")
