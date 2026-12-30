import logging

import torch
import torchvision.transforms as TVT
from imagebind import data
from imagebind.models import imagebind_model
from imagebind.models.imagebind_model import ModalityType

logging.getLogger().addFilter(lambda record: "Large gap" not in str(record.msg))


class ImageBind(torch.nn.Module):
    def __init__(self, ckpt_path):
        super().__init__()
        self.model = imagebind_model.imagebind_huge(pretrained=False)
        self.model.load_state_dict(torch.load(ckpt_path, weights_only=True))
        self.image_transform = TVT.Compose(
            [
                TVT.Resize(224, interpolation=TVT.InterpolationMode.BICUBIC),
                TVT.CenterCrop(224),
                TVT.Normalize(
                    mean=(0.48145466, 0.4578275, 0.40821073),
                    std=(0.26862954, 0.26130258, 0.27577711),
                ),
            ]
        )
        self.audio_normalize = TVT.Normalize(mean=-4.268, std=9.138)

    def encode_vision(self, images):
        inputs = {ModalityType.VISION: self.image_transform(images)}
        return self.model(inputs)[ModalityType.VISION]

    def encode_audio(self, audio):
        specs = [
            data.waveform2melspec(waveform.unsqueeze(0).cpu(), 16_000, 128, 204)
            for waveform in audio
        ]
        specs = self.audio_normalize(torch.stack(specs)).to(audio.device)
        return self.model({ModalityType.AUDIO: specs})[ModalityType.AUDIO]

    def encode_text(self, texts):
        device = next(self.model.parameters()).device
        inputs = {ModalityType.TEXT: data.load_and_transform_text(texts, device)}
        return self.model(inputs)[ModalityType.TEXT]
