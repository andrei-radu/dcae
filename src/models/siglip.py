import torch
from transformers import AutoModel, AutoProcessor

from models.clipclap import get_features


class SigLIP(torch.nn.Module):
    def __init__(self, name="google/siglip2-base-patch32-256"):
        super().__init__()
        self.model = AutoModel.from_pretrained(name)
        self.processor = AutoProcessor.from_pretrained(name, do_rescale=False)

    def encode_vision(self, images):
        inputs = self.processor(images=images.cpu(), return_tensors="pt")
        return get_features(self.model.get_image_features(**inputs.to(images.device)))
