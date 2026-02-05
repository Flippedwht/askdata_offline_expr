from dotenv import load_dotenv
import os
import json
from pprint import pprint

# load variables from .env into environment
load_dotenv()

from matplotlib import pyplot as plt

import numpy as np
from matplotlib.ticker import FormatStrFormatter

task1_data = {
    "LLM Judge": [88.485, 29.31125, 83.8175],
    "Human Judge": [3.825 * 20, (5 - 3.4) * 20, 3.45 * 20],
}


task2_data = {
    "LLM Judge": [42.6525, 33.94, 43.49875],
    "Human Judge": [1.6 * 20, (5 - 1.85) * 20, 1.5 * 20],
}


task3_data = {
    "LLM Judge": [41.02125, 38.62375, 44.6525],
    "Human Judge": [1.575 * 20, (5 - 1.95) * 20, 2.1 * 20],
}

def do_task_metric_plot(task_index: int, data):
    categories = ["LLM Judge", "Human Judge (Rescaled)"]
    metrics = ["Acc", "HR", "RAR"]

    # data = {
    #     "LLM Judge": [88.485, 29.31125, 83.8175],
    #     "Human Judge": [3.825 * 20, (5 - 3.4) * 20, 3.45 * 20],
    # }

    fontsize_default = 15

    x = np.arange(len(metrics))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 4))

    color_top1 = "#8ecae6"
    color_top4 = "#fed670"

    rects1 = ax.bar(
        x - width / 2,
        data["LLM Judge"],
        width,
        label="LLM Judge",
        color=color_top1,
        edgecolor="#333333",
    )
    rects2 = ax.bar(
        x + width / 2,
        data["Human Judge"],
        width,
        label="Human Judge (Rescaled)",
        color=color_top4,
        edgecolor="#333333",
    )

    ax.set_ylabel("Relative Score", fontsize=fontsize_default)

    ax.set_xticklabels(metrics, ha="center", rotation=0, fontsize=fontsize_default)
    # ax.set_ylim(100, 300)
    plt.yticks(fontsize=fontsize_default)
    ax.legend()

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.grid(True, linestyle="--", alpha=0.5)

    ax.minorticks_on()
    ax.set_xticks(x)

    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(
                f"{height:.1f}%",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                rotation=0,
                ha="center",
                va="bottom",
                fontsize=11,
            )

    # autolabel(rects1)
    # autolabel(rects2)

    legend = plt.legend(
        fontsize=fontsize_default,
        frameon=True,
        edgecolor="#333333",
        facecolor="white",
        # loc="upper left",
    )

    plt.tight_layout()
    plt.savefig(
        f"data/plots/task{task_index}_accuracy_measure.pdf",
        bbox_inches="tight",
        dpi=300,
    )
    plt.show()


if __name__ == "__main__":

    do_task_metric_plot(task_index=1, data=task1_data)
    do_task_metric_plot(task_index=2, data=task2_data)

    do_task_metric_plot(task_index=3, data=task3_data)