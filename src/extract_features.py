import os

import click
import rich
import rich.progress
import torch

from data.avsets import (
    AUDIO_FOLDERS,
    MSCOCO_IMAGE_FOLDERS,
    MSCOCO_TEXT_FOLDERS,
    VISION_FOLDERS,
)
from data.videos import AVEVideos, MSCOCOImages, VGGSoundVideos

DATASETS = {"ave": AVEVideos, "vggsound": VGGSoundVideos, "mscoco": MSCOCOImages}

ENCODERS = {
    "clipclap": {"vision": "clip", "audio": "clap", "text": "clap"},
    "siglip": {"vision": "siglip"},
    "m2dclap": {"audio": "m2dclap"},
    "imagebind": {"vision": "imagebind", "audio": "imagebind", "text": "imagebind"},
}


def load_encoder(encoder, imagebind_ckpt, m2dclap_ckpt):
    if encoder == "clipclap":
        from models.clipclap import CLIPCLAP

        return CLIPCLAP()
    if encoder == "siglip":
        from models.siglip import SigLIP

        return SigLIP()
    if encoder == "m2dclap":
        from models.m2dclap import M2DCLAP

        return M2DCLAP(m2dclap_ckpt)

    from models.imgbind import ImageBind

    return ImageBind(imagebind_ckpt)


def get_output_folders(dataset, split, encoder, root):
    outputs = ENCODERS[encoder]
    if dataset == "mscoco":
        folders = {"vision": MSCOCO_IMAGE_FOLDERS, "text": MSCOCO_TEXT_FOLDERS}
    else:
        folders = {"vision": VISION_FOLDERS, "audio": AUDIO_FOLDERS}

    base = f"{root}/embeddings/{split}" if dataset == "ave" else f"{root}/embeddings"
    return {
        modality: f"{base}/{names[outputs[modality]]}"
        for modality, names in folders.items()
        if modality in outputs
    }


@torch.no_grad()
def extract(model, dset, folders, extension, half, device):
    encode = {
        "vision": lambda x: model.encode_vision(x.unsqueeze(0).to(device)),
        "audio": lambda x: model.encode_audio(x.to(device)),
        "text": lambda x: model.encode_text([x]),
    }
    for folder in folders.values():
        os.makedirs(folder, exist_ok=True)

    for idx in rich.progress.track(range(len(dset)), description="Extracting..."):
        paths = {
            modality: f"{folder}/{dset.names[idx]}{extension}"
            for modality, folder in folders.items()
        }
        if all(os.path.exists(path) for path in paths.values()):
            continue
        sample = dset[idx]
        for modality, path in paths.items():
            emb = encode[modality](sample[modality]).cpu()
            torch.save(emb.half() if half else emb, path)


@click.command()
@click.option("--dataset", type=click.Choice(list(DATASETS)), required=True)
@click.option("--encoder", type=click.Choice(list(ENCODERS)), required=True)
@click.option(
    "--split",
    type=click.Choice(["train", "val", "test", "all"]),
    default="all",
    show_default=True,
)
@click.option(
    "--data-root",
    type=click.Path(exists=True, file_okay=False),
    default="data",
    show_default=True,
    help="Folder with one sub-folder per dataset.",
)
@click.option(
    "--imagebind-ckpt",
    type=click.Path(),
    default="checkpoints/imagebind_huge.pth",
    show_default=True,
)
@click.option(
    "--m2dclap-ckpt",
    type=click.Path(),
    default="checkpoints/m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025/checkpoint-30.pth",
    show_default=True,
    help="M2D reads the model settings from the name of the parent folder.",
)
def main(dataset, encoder, split, data_root, imagebind_ckpt, m2dclap_ckpt):
    """Extract the embeddings of one dataset with one encoder."""
    if dataset == "mscoco" and encoder not in ("clipclap", "imagebind"):
        raise click.UsageError("mscoco only uses the clipclap and imagebind encoders.")

    root = f"{data_root}/{dataset}"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_encoder(encoder, imagebind_ckpt, m2dclap_ckpt).to(device).eval()

    for name in ("train", "val", "test") if split == "all" else (split,):
        dset = DATASETS[dataset](root, name)
        folders = get_output_folders(dataset, name, encoder, root)
        rich.print(f"[blue][INFO] {dataset} {name}: {len(dset)} samples[/]")
        extract(
            model,
            dset,
            folders,
            extension=".pth" if dataset == "mscoco" else ".pt",
            half=dataset == "mscoco",
            device=device,
        )
    rich.print("[green][DONE] Extraction finished[/]")


if __name__ == "__main__":
    main()
