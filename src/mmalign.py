import os
import sys

if not sys.stdout.isatty():
    os.environ.setdefault("COLUMNS", "200")

import click
import rich
import torch

from data.avsets import EMB_DIM
from data.sets import get_sets
from training_utils.test import cil_evaluation
from training_utils.train import cil_training
from utils.args import (
    DEFAULT_MEMORY_SIZE,
    DEFAULT_NUM_TASKS,
    get_args,
    get_experiment_name,
)
from utils.display import get_ticks
from utils.logger import create_run_dir, log_arguments


@click.command()
@get_args
def main(**args):
    """Train and evaluate on a sequence of tasks with changing encoders."""
    dataset, task = args["dataset"], args["task"]
    if args["num_tasks"] is None:
        args["num_tasks"] = DEFAULT_NUM_TASKS[dataset]
    if args["memory_size"] is None:
        args["memory_size"] = DEFAULT_MEMORY_SIZE[dataset]
    if args["experiment_name"] is None:
        args["experiment_name"] = get_experiment_name(args)
    if args["seed"] is not None:
        torch.manual_seed(args["seed"])

    train_sets, q_sets, g_sets = get_sets(dataset, args["data_root"], args["num_tasks"])
    run_dir = create_run_dir(
        args["output_dir"], args["experiment_name"], args["run_name"]
    )
    log_arguments(args, f"{run_dir}/log.txt")

    model_pool = cil_training(
        train_sets,
        emb_dim=EMB_DIM,
        memory_size=args["memory_size"],
        epochs=args["epochs"],
        batch_size=args["batch_size"],
        workers=args["workers"],
        cil_loss_weight=args["cil_loss_weight"],
        rel_loss_weight=args["rel_loss_weight"],
        distil_loss_weight=args["distil_loss_weight"],
    )
    if args["save_checkpoints"]:
        for task_num, state_dicts in enumerate(model_pool):
            torch.save(state_dicts, f"{run_dir}/task_{task_num + 1}.pt")

    cil_evaluation(
        q_sets,
        g_sets,
        model_pool,
        task=task,
        emb_dim=EMB_DIM,
        ticks=get_ticks(dataset, len(model_pool)),
        run_dir=run_dir,
    )
    rich.print(f"[green][DONE] Results saved to {run_dir}[/]")


if __name__ == "__main__":
    main()
