import os

import pandas as pd
import torch
from torch.utils.data import Dataset

EMB_DIM = 1024

VISION_FOLDERS = {"clip": "clip", "siglip": "siglip", "imagebind": "vision"}
AUDIO_FOLDERS = {"clap": "clap", "m2dclap": "m2dclap", "imagebind": "audio"}
MSCOCO_IMAGE_FOLDERS = {"clip": "images/clip", "imagebind": "images/imagebind"}
MSCOCO_TEXT_FOLDERS = {"clap": "text/clap", "imagebind": "text/imagebind"}


def read_ave_segments(txt_path):
    videos = pd.read_csv(
        txt_path,
        sep="&",
        header=None,
        names=["label", "id", "quality", "start_time", "end_time"],
    )
    rows = [
        {"id": video.id, "second": second, "label": video.label}
        for video in videos.itertuples()
        for second in range(10)
        if video.start_time <= second < video.end_time
    ]
    return pd.DataFrame(rows)


def load_embedding(path):
    emb = torch.load(path).float().squeeze()
    emb = torch.nn.functional.normalize(emb, dim=-1)
    valid_len = emb.shape[-1]
    if valid_len < EMB_DIM:
        emb = torch.cat([emb, torch.zeros(EMB_DIM - valid_len, dtype=emb.dtype)])
    return emb, valid_len


class TaskEmbeddingDataset(Dataset):
    def __init__(self, csv, labels, vision_dir, audio_dir, task_num, num_tasks):
        self.labels = labels
        self.labels2idx = {label: idx for idx, label in enumerate(labels)}
        self.vision_dir = vision_dir
        self.audio_dir = audio_dir

        labels_per_task = len(labels) // num_tasks
        start = task_num * labels_per_task
        task_labels = labels[start : start + labels_per_task]
        self.csv = csv[csv["label"].isin(task_labels)].reset_index(drop=True)

    def __len__(self):
        return len(self.csv)

    def __getitem__(self, idx):
        row = self.csv.iloc[idx]
        vision_emb, len_vision = load_embedding(
            os.path.join(self.vision_dir, row["file"])
        )
        audio_emb, len_audio = load_embedding(os.path.join(self.audio_dir, row["file"]))
        label = self.labels2idx[row["label"]]
        return vision_emb, audio_emb, label, len_vision, len_audio


class TaskEmbeddingAVE(TaskEmbeddingDataset):
    def __init__(self, root, split, vision_model, audio_model, task_num, num_tasks):
        csv = read_ave_segments(f"{root}/{split}Set.txt")
        csv["file"] = csv["id"] + "." + csv["second"].astype(str) + ".pt"
        super().__init__(
            csv,
            labels=csv["label"].unique().tolist(),
            vision_dir=f"{root}/embeddings/{split}/{VISION_FOLDERS[vision_model]}",
            audio_dir=f"{root}/embeddings/{split}/{AUDIO_FOLDERS[audio_model]}",
            task_num=task_num,
            num_tasks=num_tasks,
        )


class TaskEmbeddingVGGSound(TaskEmbeddingDataset):
    def __init__(self, root, split, vision_model, audio_model, task_num, num_tasks):
        csv = pd.read_csv(f"{root}/{split}_dataset.csv")
        csv["file"] = csv["id"].astype(str) + ".pt"
        super().__init__(
            csv,
            labels=csv["label"].unique().tolist(),
            vision_dir=f"{root}/embeddings/{VISION_FOLDERS[vision_model]}",
            audio_dir=f"{root}/embeddings/{AUDIO_FOLDERS[audio_model]}",
            task_num=task_num,
            num_tasks=num_tasks,
        )


class TaskEmbeddingMSCOCO(TaskEmbeddingDataset):
    def __init__(self, root, split, vision_model, audio_model, task_num, num_tasks):
        csv = pd.read_csv(f"{root}/mscoco.csv")
        csv = csv.rename(columns={"image_id": "id", "class": "label"})
        csv["file"] = csv["id"].astype(str) + ".pth"
        labels = sorted(csv["label"].unique().tolist())

        csv = csv[csv["split"] == ("train2014" if split == "train" else "val2014")]
        super().__init__(
            csv,
            labels=labels,
            vision_dir=f"{root}/embeddings/{MSCOCO_IMAGE_FOLDERS[vision_model]}",
            audio_dir=f"{root}/embeddings/{MSCOCO_TEXT_FOLDERS[audio_model]}",
            task_num=task_num,
            num_tasks=num_tasks,
        )
        if split != "train":
            first = 0 if split == "val" else 1
            self.csv = self.csv.iloc[first::2].reset_index(drop=True)
