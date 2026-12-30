import torch

try:
    from models.portable_m2d import PortableM2D
except ImportError as e:
    raise ImportError(
        "Could not import src/models/portable_m2d.py. It is part of the official M2D "
        "repository and must be downloaded separately, see the README."
    ) from e


class M2DCLAP(torch.nn.Module):
    def __init__(self, ckpt_path):
        super().__init__()
        self.model = PortableM2D(weight_file=ckpt_path, flat_features=True)

    def encode_audio(self, audio):
        return self.model.encode_clap_audio(audio)
