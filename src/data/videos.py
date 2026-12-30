import os

import decord
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import pil_to_tensor

from data.avsets import read_ave_segments

SAMPLE_RATE = 16_000


def load_middle_frame(video_path, second=None):
    video = decord.VideoReader(video_path, ctx=decord.cpu(0))
    start, end = 0, len(video)
    if second is not None:
        fps = int(round(video.get_avg_fps()))
        start = second * fps
        end = min((second + 1) * fps, len(video))

    frames = video.get_batch(list(range(start, end))).asnumpy()
    frame = torch.tensor(frames[len(frames) // 2], dtype=torch.float32) / 255.0
    return 0.999 * torch.clamp(frame.permute(2, 0, 1), 0.0, 1.0)


def load_audio(video_path, second=None):
    reader = decord.AudioReader(
        video_path, ctx=decord.cpu(0), sample_rate=SAMPLE_RATE, mono=True
    )
    if second is None:
        audio = reader[:]
    else:
        audio = reader[second * SAMPLE_RATE : (second + 1) * SAMPLE_RATE]
    return torch.tensor(audio.asnumpy(), dtype=torch.float32)


class AVEVideos(Dataset):
    def __init__(self, root, split):
        self.root = root
        self.csv = read_ave_segments(f"{root}/{split}Set.txt")
        self.names = [f"{row.id}.{row.second}" for row in self.csv.itertuples()]

    def __len__(self):
        return len(self.csv)

    def __getitem__(self, idx):
        row = self.csv.iloc[idx]
        path = f"{self.root}/AVE/{row['id']}.mp4"
        return {
            "vision": load_middle_frame(path, row["second"]),
            "audio": load_audio(path, row["second"]),
        }


class VGGSoundVideos(Dataset):
    def __init__(self, root, split):
        self.root = root
        self.names = pd.read_csv(f"{root}/{split}_dataset.csv")["id"].tolist()

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        path = f"{self.root}/videos/{self.names[idx]}.mp4"
        return {"vision": load_middle_frame(path), "audio": load_audio(path)}


class MSCOCOImages(Dataset):
    def __init__(self, root, split):
        self.root = root
        csv = pd.read_csv(f"{root}/mscoco.csv")
        csv = csv[csv["split"] == ("train2014" if split == "train" else "val2014")]
        self.csv = csv.reset_index(drop=True)
        self.names = self.csv["image_id"].tolist()

    def __len__(self):
        return len(self.csv)

    def __getitem__(self, idx):
        row = self.csv.iloc[idx]
        image = Image.open(os.path.join(self.root, row["img_path"])).convert("RGB")
        return {"vision": pil_to_tensor(image).float() / 255.0, "text": row["caption"]}
