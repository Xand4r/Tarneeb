from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# The progress of a PPO run in one window: the evaluation scores on top, four values of the training below.
# ProgressPlot shows it live during train_ppo.py and saves it as progress.png in the run folder.

BLUE, ORANGE = "#257de0", "#d9730d"
TEXT, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# the word calls in two charts, each word with its own color
WORD_CHARTS = {
    "Signals": {"JUSTDAKEK": "#257de0", "HELPER": "#f47230", "PASS": "#00b894", "JUSTINHELPER": "#f2a600",
                "JUSTINPASS": "#ee7fac"},
    "Doubling": {"ASKDOUBLE": "#257de0", "YES": "#f47230", "NO": "#00b894", "DOUBLE": "#f2a600"},
}
SMALL_CHARTS = {            # key in the statistics of an iteration -> title
    "value_loss": "Critic's error",
    "play_approx_kl": "Card play: change per iteration (KL)",
    "play_entropy": "Card play: randomness (entropy)",
    "anchor_kl": "Bidding: distance to heuristic (KL)",
}


def use_live_window() -> None:
    # PyCharm shows plots in its own panel, which throws every figure away after showing it once, so it can't be
    # updated: use a normal window instead
    if "interagg" not in plt.get_backend().lower():
        return
    for backend in ("macosx", "tkagg", "qtagg"):
        try:
            plt.switch_backend(backend)
            return
        except ImportError:         # not available on this system
            continue
    plt.switch_backend("agg")
    print("no live plot window available: watch progress.png in the run folder instead")


class ProgressPlot:
    def __init__(self, run_name: str, path: Path, reference_name: str = "", benchmark_name: str = "") -> None:
        # reference_name, benchmark_name: the two older versions of train_ppo.main, for the labels
        plt.rcParams["figure.raise_window"] = False     # a redraw must not pull the window in front of other programs
        use_live_window()
        self.run_name = run_name
        self.path = path
        self.reference_name = reference_name or "its older self"
        self.benchmark_name = benchmark_name or "the benchmark"
        self.fig = plt.figure(num=f"Training: {run_name}", figsize=(11, 8.8), facecolor="white", layout="constrained")
        self.fig.get_layout_engine().set(w_pad=0.12, h_pad=0.12, hspace=0.04, wspace=0.04)
        self.interactive = plt.get_backend().lower() != "agg"

    def window_open(self) -> bool:
        return self.interactive and plt.fignum_exists(self.fig.number)

    def update(self, history: list[dict]) -> None:
        # redraws everything from the statistics of all iterations; once the window is closed, only the image is saved
        if not history:
            return
        self.fig.clf()
        compared = [s for s in history if "reference_eval_mean" in s]
        words = [s for s in history if "word_usage_change" in s]
        # comparisons to older versions go between the heuristic's chart and the small ones
        heights = [1.7 if compared else 2] + [1.3] * bool(compared) + [1.3] * bool(words) + [1]
        if words:                   # an extra row: a taller window
            self.fig.set_figheight(11.2)
        grid = self.fig.add_gridspec(len(heights), len(SMALL_CHARTS), height_ratios=heights)
        switch = next((s["iteration"] for s in history if s["own_bidding"]), None)
        last = max(history[-1]["iteration"], 1)

        score_axes = self._axes(grid[0, :], last, switch)
        self._draw_score(score_axes, history, switch)
        if compared:
            # each older version in its own chart: the newer comparison starts late and would be squeezed into a corner
            newer = [s for s in compared if "benchmark_eval_mean" in s]
            half = len(SMALL_CHARTS) // 2
            left = grid[1, :half] if newer else grid[1, :]
            self._draw_comparison(self._axes(left, last, None), compared, "reference_eval", self.reference_name, BLUE)
            if newer:
                self._draw_comparison(self._axes(grid[1, half:], last, None), newer, "benchmark_eval",
                                      self.benchmark_name, ORANGE)
        if words:
            half = len(SMALL_CHARTS) // 2
            for cell, (title, colors) in zip((grid[-2, :half], grid[-2, half:]), WORD_CHARTS.items()):
                self._draw_words(self._axes(cell, last, None), words, title, colors)
        for column, (key, title) in enumerate(SMALL_CHARTS.items()):
            axes = self._axes(grid[-1, column], last, switch)
            self._draw_small(axes, [s for s in history if key in s], key)
            axes.set_title(title, loc="left", fontsize=9, color=TEXT)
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

    def _draw_small(self, axes, part: list[dict], key: str) -> None:
        # every iteration in light blue, the average over about 2% of the run on top
        if not part:                    # the bidding distance before the agent bids itself
            return
        x = np.array([s["iteration"] for s in part])
        y = np.array([s[key] for s in part])
        axes.plot(x, y, color=BLUE, linewidth=0.8, alpha=0.3)
        window = min(max(len(y) // 50, 10), len(y))
        axes.plot(x[window - 1:], np.convolve(y, np.ones(window) / window, mode="valid"), color=BLUE, linewidth=1.8)
        if len(y) > 200:                # single spikes would squeeze the rest of the chart
            low, high = np.percentile(y, [0.5, 99.5])
            axes.set_ylim(low - 0.1 * (high - low), high + 0.1 * (high - low))

    def _draw_comparison(self, axes, part: list[dict], key: str, name: str, color: str) -> None:
        self._draw_line(axes, part, key, color, f"vs. {name}")
        first, now = part[0]["iteration"], part[-1]
        axes.set_xlim(first, max(now["iteration"], first + 1))
        axes.axhline(0, color=MUTED, linewidth=1.5, dashes=(6, 4), zorder=1)
        axes.annotate("0 = as good as the old version", (1, 0), xycoords=("axes fraction", "data"), xytext=(-6, -5),
                      textcoords="offset points", color=MUTED, fontsize=9, ha="right", va="top")
        axes.margins(y=0.15)
        low, high = axes.get_ylim()         # room for the note below the zero line
        axes.set_ylim(min(low, -0.2 * high), high)
        axes.set_title(f"Points per round vs. {name}: now {now[f'{key}_mean']:+.2f} ± {now[f'{key}_se']:.2f}",
                       loc="left", fontsize=11, color=TEXT)

    def _draw_words(self, axes, words: list[dict], title: str, colors: dict[str, str]) -> None:
        # how much more or less often than the benchmark every word is called. Single measurements jump around: with enough of them
        # the lines are averages over about a tenth of them. The legend names the newest values
        window = max(len(words) // 10, 1)
        x = [s["iteration"] for s in words][window - 1:]
        for word, color in colors.items():
            y = np.convolve([s["word_usage_change"][word] for s in words], np.ones(window) / window, mode="valid")
            axes.plot(x, y, color=color, linewidth=1.8, label=f"{word} {y[-1]:+.1f}",
                      marker="o" if len(words) == 1 else None, markersize=4)
        axes.axhline(0, color=MUTED, linewidth=1.2, dashes=(6, 4), zorder=1)
        axes.set_xlim(x[0], max(x[-1], x[0] + 1))
        low, high = axes.get_ylim()         # at least ±1, so that tiny changes don't look big
        axes.set_ylim(min(low, -1), max(high, 1))
        axes.set_title(f"{title}: use vs. {self.benchmark_name} (percentage points of all calls)", loc="left",
                       fontsize=9, color=TEXT)
        axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=3, frameon=False, fontsize=8,
                    labelcolor=MUTED, handlelength=1.4, columnspacing=1.2)

    def _draw_score(self, axes, history: list[dict], switch: int | None) -> None:
        # evaluations from before both sides made their best moves aren't comparable and stay out
        evaluated = [s for s in history if s.get("eval_best_moves")]
        # one line per bidding mode: their scores aren't comparable
        for own_bidding in (False, True):
            part = [s for s in evaluated if s["own_bidding"] == own_bidding]
            if not part:
                continue
            if own_bidding:
                self._draw_line(axes, part, "card_eval", ORANGE, "card play only (heuristic bids for both sides)")
            self._draw_line(axes, part, "eval", BLUE, "bidding and card play" if own_bidding else "card play")
        if evaluated:
            axes.set_xlim(evaluated[0]["iteration"], max(evaluated[-1]["iteration"], evaluated[0]["iteration"] + 1))
            axes.legend(loc="lower right", frameon=False, fontsize=9, labelcolor=MUTED)
        axes.axhline(0, color=MUTED, linewidth=1.5, dashes=(6, 4), zorder=1)
        axes.annotate("0 = as good as the heuristic", (0, 0), xycoords=("axes fraction", "data"), xytext=(6, 4),
                      textcoords="offset points", color=MUTED, fontsize=9)
        axes.margins(y=0.15)
        if switch is not None and axes.get_xlim()[0] < switch:
            axes.annotate("agent bids itself", (switch, 1), xycoords=("data", "axes fraction"), xytext=(5, -10),
                          textcoords="offset points", color=MUTED, fontsize=9)
        title = f"{self.run_name}: points per round vs. heuristic"
        if evaluated:
            now = evaluated[-1]
            title += f" | now {now['eval_mean']:+.2f} ± {now['eval_se']:.2f} (iteration {now['iteration']})"
            if "changed_calls" in now:
                title += f" | {now['changed_calls']:.0%} of calls differ"
        axes.set_title(title, loc="left", fontsize=12, color=TEXT)

    def _draw_line(self, axes, part: list[dict], key: str, color: str, label: str) -> None:
        # a score with its standard error as a band
        x = [s["iteration"] for s in part]
        y = np.array([s[f"{key}_mean"] for s in part])
        se = np.array([s[f"{key}_se"] for s in part])
        axes.fill_between(x, y - se, y + se, color=color, alpha=0.12, linewidth=0)
        axes.plot(x, y, color=color, linewidth=2 if len(part) < 100 else 1.2, label=label,
                  marker="o" if len(part) == 1 else None, markersize=4)     # a single point has no line yet
