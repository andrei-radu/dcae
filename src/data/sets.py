import rich
import torch

from data.avsets import TaskEmbeddingAVE, TaskEmbeddingMSCOCO, TaskEmbeddingVGGSound

DATASETS = {
    "ave": TaskEmbeddingAVE,
    "vggsound": TaskEmbeddingVGGSound,
    "mscoco": TaskEmbeddingMSCOCO,
}

ENCODER_SCHEDULE = {
    "ave": {
        0: ("clip", "clap"),
        1: ("siglip", "clap"),
        2: ("siglip", "m2dclap"),
        3: ("imagebind", "imagebind"),
    },
    "vggsound": {
        0: ("clip", "clap"),
        3: ("siglip", "clap"),
        6: ("siglip", "m2dclap"),
        8: ("imagebind", "imagebind"),
    },
    "mscoco": {
        0: ("clip", "clap"),
        2: ("imagebind", "imagebind"),
    },
}


def get_encoders(dataset, task_num):
    schedule = ENCODER_SCHEDULE[dataset]
    return schedule[max(start for start in schedule if start <= task_num)]


def get_sets(dataset, data_root, num_tasks):
    root = f"{data_root}/{dataset}"
    sets = {"train": [], "val": [], "test": []}
    for task_num in range(num_tasks):
        vision_model, audio_model = get_encoders(dataset, task_num)
        for split in sets:
            sets[split].append(
                DATASETS[dataset](
                    root, split, vision_model, audio_model, task_num, num_tasks
                )
            )

    train_labels = sets["train"][0].labels
    for split in ("val", "test"):
        if sets[split][0].labels != train_labels:
            raise ValueError(
                f"{dataset}: the classes of the {split} split are not in the same order "
                f"of appearance as in the train split, so their indices would not match."
            )

    rich.print(f"[green][DONE] Loaded datasets for {num_tasks} tasks.[/]")
    return sets["train"], sets["val"], sets["test"]


def create_episodic_memory(train_sets, memory_size):
    memory = []
    for task_set in train_sets:
        indices = torch.randperm(len(task_set))[: memory_size // len(train_sets)]
        memory.extend(task_set[idx] for idx in indices.tolist())
    return memory
