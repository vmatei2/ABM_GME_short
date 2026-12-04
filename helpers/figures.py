"""Where figures are written. Defaults to <repo>/images; scripts/run_simulation.py points it at the run folder."""

from pathlib import Path

import matplotlib.pyplot as plt

FIGURE_DIR = Path(__file__).resolve().parent.parent / "images"


def set_figure_dir(path) -> None:
    global FIGURE_DIR
    FIGURE_DIR = Path(path)


def savefig(name: str, **kwargs) -> Path:
    """Save the current matplotlib figure as FIGURE_DIR/name (png unless name has an extension)."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / (name if Path(name).suffix else f"{name}.png")
    plt.savefig(path, **kwargs)
    return path


def _figure_name(figure, number: int) -> str:
    titles = [figure._suptitle.get_text()] if figure._suptitle else []
    titles += [ax.get_title() for ax in figure.axes]
    title = next((t for t in titles if t), f"figure_{number}")
    return "".join(c if c.isalnum() or c in " -_" else "_" for c in title).strip()


def save_open_figures() -> list[Path]:
    """Save every open figure into FIGURE_DIR, named after its title, then close it.

    The plotting helpers mostly call plt.show() without saving; batch runs swap plt.show for this function so
    every figure ends up on disk instead of being discarded by a non-interactive backend.
    """
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for number in plt.get_fignums():
        figure = plt.figure(number)
        name = _figure_name(figure, number)
        # same name as a file the helper already wrote with savefig(title): it is the same figure, so overwrite
        path = FIGURE_DIR / (name if name.endswith(".png") else f"{name}.png")
        figure.savefig(path)
        paths.append(path)
    plt.close("all")
    return paths
