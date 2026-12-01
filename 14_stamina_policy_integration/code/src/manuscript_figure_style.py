"""Shared rendering conventions for the manuscript's diagrams and plots."""
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D

INK, BLUE, ORANGE, GRAY, TEAL = '#202735', '#2C5B88', '#B45A34', '#A4AAB4', '#238378'
GRID, REFERENCE = '#DDE2E8', '#8C96A5'


def set_style():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9.5,
                         'axes.labelsize': 9.5, 'axes.titlesize': 10.5,
                         'axes.titleweight': 'medium', 'axes.titlepad': 8,
                         'axes.edgecolor': INK, 'axes.labelcolor': INK, 'text.color': INK,
                         'xtick.color': INK, 'ytick.color': INK, 'axes.linewidth': .65,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'legend.frameon': False, 'legend.fontsize': 8.5, 'pdf.fonttype': 42})


def subplots(width=7.05, height=3.1):
    return plt.subplots(1, 2, figsize=(width, height), layout='constrained')


def panel(ax, label, title):
    ax.set_title(f'{label.upper()}   {title}', loc='left')


def grid(ax, axis='y'):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GRID, linewidth=.6)


def reference_line(ax, *, x=None, y=None):
    if (x is None) == (y is None):
        raise ValueError('Supply exactly one reference coordinate')
    line = ax.axvline if x is not None else ax.axhline
    return line(x if x is not None else y, color=REFERENCE, lw=.8,
                linestyle=(0, (3, 3)), zorder=.8)


def cell_text_color(fill):
    def luminance(color):
        rgb = to_rgb(color)
        linear = [value / 12.92 if value <= .04045 else ((value + .055) / 1.055) ** 2.4
                  for value in rgb]
        return sum(channel * weight for channel, weight in zip(linear, (.2126, .7152, .0722)))

    background = luminance(fill)
    ink = luminance(INK)
    return 'white' if 1.05 / (background + .05) > (background + .05) / (ink + .05) else INK


def diagram_arrow(ax, start, end, color=BLUE):
    return ax.annotate('', xy=end, xytext=start,
                       arrowprops={'arrowstyle': '-|>', 'color': color,
                                   'lw': .95, 'mutation_scale': 9})


def legend_below(fig, ax, ncols, extra=()):
    handles, labels = ax.get_legend_handles_labels()
    items = list(extra)
    handles.extend(Line2D([], [], **style) for _, style in items)
    labels.extend(label for label, _ in items)
    fig.legend(handles, labels, ncols=ncols, loc='outside lower center')


def save(fig, out, stem):
    for extension in ('png', 'pdf'):
        fig.savefig(out / f'{stem}.{extension}', dpi=320, bbox_inches='tight',
                    pad_inches=.10, facecolor='white')
    plt.close(fig)
