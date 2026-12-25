from screen import *


def grids():
    for kind in ["route", "route_free", "route_soft", "route_turn", "route_lat"]:
        for a in [0.18, 0.23, 0.27, 0.32, 0.40, 0.5]:
            for b in [0.25, 0.35, 0.45]:
                yield kind, a, b, 1.05


if __name__ == "__main__":
    screen(grids(), "routes.csv")
