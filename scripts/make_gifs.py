"""Rebuild the README animations from synthetic patients."""
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter

from pd_outcomes import data, evaluate, models

DOCS = Path(__file__).resolve().parents[1] / "docs"
BLUE, ORANGE, GREY = "#2a6fbb", "#e07b39", "#8a8f98"
COMMANDS = (
    "pd-outcomes synth",
    "pd-outcomes train --data data/synthetic.xlsx --out outputs/demo",
    "pd-outcomes predict --model outputs/demo/model.joblib --data data/synthetic.xlsx",
)


def terminal_frames(folder):
    """Run the quick-start commands and yield the screen as it fills up."""
    screen = []
    for command in COMMANDS:
        for end in range(0, len(command) + 1, 4):
            yield [*screen, f"$ {command[:end]}_"], 1
        screen.append(f"$ {command}")
        yield screen, 4
        done = subprocess.run(command.split(), cwd=folder, capture_output=True, text=True,
                              check=True)
        for line in (done.stderr + done.stdout).strip().splitlines():
            screen.append(line)
            yield screen, 2
        screen.append("")
        yield screen, 10
    yield screen, 25


def terminal_gif(path):
    with tempfile.TemporaryDirectory() as folder:
        frames = [list(lines) for lines, hold in terminal_frames(folder) for _ in range(hold)]
    figure = plt.figure(figsize=(9, 4.6), facecolor="#11151c")
    text = figure.text(0.02, 0.96, "", color="#d7dde5", family="monospace", fontsize=9, va="top",
                       linespacing=1.45)
    animation = FuncAnimation(figure, lambda i: text.set_text("\n".join(frames[i])),
                              frames=len(frames))
    animation.save(path, PillowWriter(fps=12), dpi=100, savefig_kwargs={"facecolor": "#11151c"})
    plt.close(figure)


def threshold_gif(cohort, path):
    """Sweep the decision threshold over out-of-fold risks."""
    numeric, binary, y = data.load_cohort([cohort], "major_complications")
    X = pd.concat([numeric, binary], axis=1)
    pipeline = models.build_pipeline("logistic", list(numeric), list(binary))
    risk, _ = evaluate.nested_cv(pipeline, models.GRIDS["logistic"], X, y, repeats=3, jobs=4)
    risk, y = risk.mean(axis=0), y.to_numpy()

    figure, (left, right) = plt.subplots(1, 2, figsize=(9, 3.9), layout="constrained")
    figure.suptitle("Choosing a risk threshold (synthetic patients)")
    bins = np.linspace(0, risk.max(), 26)
    left.hist(risk[y == 0], bins, color=BLUE, alpha=0.75, label="No complication")
    left.hist(risk[y == 1], bins, color=ORANGE, alpha=0.85, label="Major complication")
    left.set(xlabel="Predicted risk", ylabel="Patients")
    left.legend(frameon=False)
    line = left.axvline(0, color="black", linewidth=1.5)

    sweep = np.linspace(0, risk.max(), 45)
    sensitivity = np.array([(risk[y == 1] >= cut).mean() for cut in sweep])
    false_alarms = np.array([(risk[y == 0] >= cut).mean() for cut in sweep])
    right.plot([0, 1], [0, 1], color=GREY, linestyle="--", linewidth=1)
    right.plot(false_alarms, sensitivity, color=BLUE)
    point, = right.plot([], [], "o", color="black")
    right.set(xlabel="1 - specificity", ylabel="Sensitivity")
    title = right.set_title(" ")

    def draw(i):
        line.set_xdata([sweep[i]] * 2)
        point.set_data([false_alarms[i]], [sensitivity[i]])
        title.set_text(f"Sensitivity {sensitivity[i]:.0%}   Specificity {1 - false_alarms[i]:.0%}")

    order = [*range(len(sweep)), *reversed(range(len(sweep)))]
    FuncAnimation(figure, lambda i: draw(order[i]), frames=len(order)).save(
        path, PillowWriter(fps=12), dpi=100)
    plt.close(figure)


if __name__ == "__main__":
    from pd_outcomes.synthetic import make_cohort

    DOCS.mkdir(exist_ok=True)
    terminal_gif(DOCS / "demo.gif")
    with tempfile.TemporaryDirectory() as folder:
        cohort = Path(folder) / "synthetic.xlsx"
        make_cohort().to_excel(cohort, index=False)
        threshold_gif(cohort, DOCS / "threshold.gif")
