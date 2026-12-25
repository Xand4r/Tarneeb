from pathlib import Path

import matplotlib.pyplot as plt

# The progress of a PPO run in one window: the evaluation score on top, three health values below.
# ProgressPlot shows it live during train_ppo.py and saves it as progress.png in the run folder.

BLUE = "#257de0"
TEXT, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SMALL_CHARTS = {            # key in the statistics of an iteration -> title
    "value_loss": "Value loss (critic's error)",
    "play_approx_kl": "KL (policy change per iteration)",
    "play_entropy": "Entropy (randomness of the card play)",
}


class ProgressPlot:
    def __init__(self, run_name: str, path: Path) -> None:
        plt.rcParams["figure.raise_window"] = False     # a redraw must not pull the window in front of other programs
        self.run_name = run_name
        self.path = path
        self.fig = plt.figure(num=f"Training: {run_name}", figsize=(11, 7.5), facecolor="white", layout="constrained")
        self.fig.get_layout_engine().set(w_pad=0.12, h_pad=0.12, hspace=0.04, wspace=0.04)
        self.interactive = plt.get_backend().lower() != "agg"

    def window_open(self) -> bool:
        return self.interactive and plt.fignum_exists(self.fig.number)

    def update(self, history: list[dict]) -> None:
        # redraws everything from the statistics of all iterations; once the window is closed, only the image is saved
        if not history:
            return
        self.fig.clf()
        grid = self.fig.add_gridspec(2, len(SMALL_CHARTS), height_ratios=(2, 1))
        switch = next((s["iteration"] for s in history if s["own_bidding"]), None)
        last = max(history[-1]["iteration"], 1)

        score_axes = self._axes(grid[0, :], last, switch)
        self._draw_score(score_axes, history, switch)
        for column, (key, title) in enumerate(SMALL_CHARTS.items()):
            axes = self._axes(grid[1, column], last, switch)
            axes.plot([s["iteration"] for s in history], [s[key] for s in history], color=BLUE, linewidth=1.5)
            axes.set_title(title, loc="left", fontsize=10, color=TEXT)
            axes.set_xlabel("iteration", color=MUTED, fontsize=9)
        try:
            self.fig.savefig(self.path, dpi=120)
        except OSError as error:        # e.g. the image is open in another program: never stop the training for it
            print(f"could not save {self.path.name}: {error}")
        if self.window_open():
            plt.pause(0.05)             # draws the window without stopping the training

    def keep_responsive(self) -> None:
        # handles clicks and moves of the window between two updates
        if self.window_open():
            self.fig.canvas.flush_events()

    def wait_until_closed(self) -> None:
        if self.window_open():
            plt.show()

    def _axes(self, cell, last: int, switch: int | None):
        axes = self.fig.add_subplot(cell)
        axes.spines[["top", "right"]].set_visible(False)
        axes.spines[["left", "bottom"]].set_color(AXIS)
        axes.tick_params(colors=MUTED, labelsize=9, length=0)
        axes.grid(axis="y", color=GRID, linewidth=0.8)
        axes.set_axisbelow(True)
        axes.set_xlim(0, last * 1.02)
        if switch is not None:
            axes.axvline(switch, color=AXIS, linewidth=1.2)
        return axes

    def _draw_score(self, axes, history: list[dict], switch: int | None) -> None:
        evaluated = [s for s in history if "eval_mean" in s]
        # one line per bidding mode: their scores aren't comparable
        for own_bidding in (False, True):
            part = [s for s in evaluated if s["own_bidding"] == own_bidding]
            if not part:
                continue
            x = [s["iteration"] for s in part]
            y = [s["eval_mean"] for s in part]
            axes.fill_between(x, [s["eval_mean"] - s["eval_se"] for s in part],
                              [s["eval_mean"] + s["eval_se"] for s in part], color=BLUE, alpha=0.12, linewidth=0)
            axes.plot(x, y, color=BLUE, linewidth=2, marker="o", markersize=5)
        axes.axhline(0, color=MUTED, linewidth=1.5, dashes=(6, 4), zorder=1)
        axes.annotate("0 = as good as the heuristic", (0, 0), xycoords=("axes fraction", "data"), xytext=(6, 4),
                      textcoords="offset points", color=MUTED, fontsize=9)
        axes.margins(y=0.15)
        if switch is not None:
            axes.annotate("agent bids itself", (switch, 1), xycoords=("data", "axes fraction"), xytext=(5, -10),
                          textcoords="offset points", color=MUTED, fontsize=9)
        title = f"{self.run_name}: points per round against the heuristic"
        if evaluated:
            now = evaluated[-1]
            title += f" | now {now['eval_mean']:+.2f} ± {now['eval_se']:.2f} (iteration {now['iteration']})"
        axes.set_title(title, loc="left", fontsize=13, color=TEXT)
