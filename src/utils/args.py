import click

DEFAULT_NUM_TASKS = {"ave": 4, "vggsound": 10, "mscoco": 4}
DEFAULT_MEMORY_SIZE = {"ave": 700, "vggsound": 6000, "mscoco": 1600}

OPTIONS = [
    click.option(
        "--dataset",
        type=click.Choice(["ave", "vggsound", "mscoco"]),
        default="ave",
        show_default=True,
        help="Dataset to use for training and evaluation.",
    ),
    click.option(
        "--task",
        type=click.Choice(["a2v", "v2a", "a2a", "v2v"]),
        default="a2v",
        show_default=True,
        help="Retrieval direction, query2gallery: a=audio (captions for mscoco), v=vision.",
    ),
    click.option(
        "--data-root",
        type=click.Path(exists=True, file_okay=False),
        default="data",
        show_default=True,
        help="Folder with one sub-folder per dataset.",
    ),
    click.option(
        "--output-dir",
        type=click.Path(file_okay=False),
        default="outputs",
        show_default=True,
        help="Folder for logs, figures, metrics and checkpoints.",
    ),
    click.option(
        "--experiment-name",
        type=str,
        default=None,
        help="Name of the experiment.  [default: built from the settings]",
    ),
    click.option(
        "--run-name",
        type=str,
        default=None,
        help="Optional label, added to the name of the results folder.",
    ),
    click.option(
        "--num-tasks",
        type=click.IntRange(min=1),
        default=None,
        help="Number of incremental tasks.  [default: ave 4, vggsound 10, mscoco 4]",
    ),
    click.option(
        "--memory-size",
        type=click.IntRange(min=0),
        default=None,
        help="Samples in the episodic memory.  [default: ave 700, vggsound 6000, mscoco 1600]",
    ),
    click.option(
        "--epochs",
        type=click.IntRange(min=1),
        default=250,
        show_default=True,
        help="Maximum number of epochs per task.",
    ),
    click.option(
        "--batch-size",
        type=click.IntRange(min=1),
        default=64,
        show_default=True,
        help="Batch size for training.",
    ),
    click.option(
        "--workers",
        type=click.IntRange(min=0),
        default=4,
        show_default=True,
        help="Number of data loading processes.",
    ),
    click.option(
        "--cil-loss-weight",
        type=float,
        default=100.0,
        show_default=True,
        help="Weight of the simplex loss.",
    ),
    click.option(
        "--rel-loss-weight",
        type=float,
        default=1.0,
        show_default=True,
        help="Weight of the relational loss.",
    ),
    click.option(
        "--distil-loss-weight",
        type=float,
        default=0.1,
        show_default=True,
        help="Weight of the distillation loss, applied from the second task on.",
    ),
    click.option(
        "--seed",
        type=int,
        default=None,
        help="Random seed. Not set by default.",
    ),
    click.option(
        "--save-checkpoints",
        is_flag=True,
        help="Save the projectors after each task.",
    ),
]


def get_experiment_name(args):
    name = (
        f"{args['dataset']}_{args['task']}"
        f"_tasks{args['num_tasks']}"
        f"_mem{args['memory_size']}"
        f"_ep{args['epochs']}"
        f"_bs{args['batch_size']}"
        f"_cil{args['cil_loss_weight']:g}"
        f"_rel{args['rel_loss_weight']:g}"
        f"_distil{args['distil_loss_weight']:g}"
    )
    if args["seed"] is not None:
        name += f"_seed{args['seed']}"
    return name


def get_args(func):
    for option in reversed(OPTIONS):
        func = option(func)
    return func
