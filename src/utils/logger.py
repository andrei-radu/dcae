import os
import time

import rich


def create_run_dir(output_dir, experiment_name, run_name=None):
    folder = time.strftime("%Y-%m-%d_%H-%M-%S")
    if run_name is not None:
        folder = f"{run_name}_{folder}"
    run_dir = os.path.join(output_dir, experiment_name, folder)
    os.makedirs(run_dir)
    rich.print(f"[blue][INFO] Saving results to {run_dir}[/]")
    return run_dir


def log_arguments(args, logfile):
    with open(logfile, "w") as f:
        for key, value in args.items():
            print(f"{key}: {value}", file=f)
