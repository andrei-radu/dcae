import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.transforms as TAT
import torchvision.transforms as TVT
from transformers import AutoTokenizer, ClapModel, CLIPModel


def get_features(output):
    return output.pooler_output if hasattr(output, "pooler_output") else output


class CLAPProcessor(nn.Module):
    def __init__(self, target_frames=1001):
        super().__init__()
        self.target_frames = target_frames
        self.resampler = TAT.Resample(orig_freq=16_000, new_freq=48_000)
        self.mel_transform = TAT.MelSpectrogram(
            sample_rate=48_000,
            n_fft=1024,
            hop_length=480,
            n_mels=64,
            f_min=0.0,
            f_max=14_000.0,
            power=2.0,
            mel_scale="slaney",
            norm="slaney",
        )
        self.amplitude_to_db = TAT.AmplitudeToDB(top_db=80)

    def forward(self, waveform):
        mel = self.amplitude_to_db(self.mel_transform(self.resampler(waveform)))
        mel = F.pad(mel, (0, self.target_frames - mel.shape[-1]), value=0.0)
        mel = mel.unsqueeze(1).expand(-1, 4, -1, -1)
        return mel.transpose(2, 3)


class CLIPCLAP(nn.Module):
    def __init__(
        self,
        clip_name="openai/clip-vit-base-patch32",
        clap_name="laion/clap-htsat-fused",
    ):
        super().__init__()
        self.clip_processor = TVT.Compose(
            [
                TVT.Resize(
                    224, interpolation=TVT.InterpolationMode.BICUBIC, antialias=True
                ),
                TVT.CenterCrop(224),
                TVT.Normalize(
                    mean=[0.48145466, 0.4578275, 0.40821073],
                    std=[0.26862954, 0.26130258, 0.27577711],
                ),
            ]
        )
        self.clip_model = CLIPModel.from_pretrained(clip_name)
        self.clap_processor = CLAPProcessor()
        self.clap_model = ClapModel.from_pretrained(clap_name)
        self.clap_tokenizer = AutoTokenizer.from_pretrained(clap_name)

    def encode_vision(self, images):
        return get_features(
            self.clip_model.get_image_features(pixel_values=self.clip_processor(images))
        )

    def encode_audio(self, audio):
        features = self.clap_processor(audio)
        is_longer = torch.zeros(
            (features.shape[0], 1), dtype=torch.bool, device=features.device
        )
        return get_features(
            self.clap_model.get_audio_features(
                input_features=features, is_longer=is_longer
            )
        )

    def encode_text(self, texts):
        inputs = self.clap_tokenizer(
            texts, padding=True, truncation=True, return_tensors="pt"
        ).to(self.clap_model.device)
        return get_features(self.clap_model.get_text_features(**inputs))
