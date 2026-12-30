import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rich
import seaborn as sns
from rich.table import Table

from data.sets import get_encoders

ENCODER_NAMES = {
    "clip": "CLIP",
    "clap": "CLAP",
    "siglip": "SigLIP",
    "m2dclap": "M2DCLAP",
    "imagebind": "ImageBind",
}


def get_ticks(dataset, num_tasks):
    ticks = []
    for task_num in range(num_tasks):
        names = [ENCODER_NAMES[model] for model in get_encoders(dataset, task_num)]
        ticks.append("/".join(dict.fromkeys(names)))
    return ticks


def save_matrix_csv(matrix, save_path):
    matrix = np.array(matrix, dtype=float)
    matrix[np.triu_indices_from(matrix, k=1)] = np.nan
    labels = range(1, matrix.shape[0] + 1)
    df = pd.DataFrame(matrix, index=labels, columns=labels)
    df.to_csv(save_path, index_label="query\\gallery", float_format="%.4f")


def print_matrix(matrix, title, logfile):
    num_tasks = matrix.shape[0]
    table = Table(title=title)
    table.add_column("Query \\ Gallery", justify="center", style="cyan", no_wrap=True)
    for j in range(num_tasks):
        table.add_column(f"{j + 1}", justify="center", style="magenta")
    for i in range(num_tasks):
        row = [f"{matrix[i, j]:.2f}" if j <= i else "" for j in range(num_tasks)]
        table.add_row(f"{i + 1}", *row)
    rich.print(table)
    with open(logfile, "a") as f:
        rich.print(table, file=f)


def plot_matrix(matrix, save_path, ticks, title, higher_is_better=True):
    num_tasks = matrix.shape[0]
    plt.figure(figsize=(15, 10))
    sns.heatmap(
        matrix,
        mask=np.triu(np.ones(matrix.shape, dtype=bool), k=1),
        annot=True,
        fmt=".2f",
        cmap="Blues" if higher_is_better else "Blues_r",
        linewidths=0.5,
        linecolor="black",
        annot_kws={"size": 16},
    )
    for i in range(num_tasks):
        for j in range(i):
            diff = matrix[i, j] - matrix[j, j]
            if (diff < 0) if higher_is_better else (diff > 0):
                plt.gca().add_patch(
                    plt.Rectangle(
                        (j + 0.15, i + 0.35), 0.7, 0.3, color="red", alpha=0.7, lw=2
                    )
                )

    ticks_pos = np.arange(num_tasks) + 0.5
    plt.xticks(ticks_pos, ticks, rotation=45)
    plt.yticks(ticks_pos, ticks, rotation=0)
    plt.xlabel("Gallery Tasks")
    plt.ylabel("Query Tasks")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
