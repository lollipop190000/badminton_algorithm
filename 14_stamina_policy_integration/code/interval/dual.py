from screen import *


def grids():
    for kind, ref in [
        ("multi", 0),
        ("multi_t", 0.95),
        ("multi_t", 1.05),
        ("multi_q", 0.91),
        ("multi_q", 1.05),
    ]:
        for a in [1.25, 1.35, 1.4, 1.45, 1.5, 1.55, 1.6, 1.65]:
            for b in [1.2, 1.3]:
                yield kind, a, b, ref


if __name__ == "__main__":
    screen(grids(), "two.csv")
