import torch
import torch.nn.functional as F


class CELoss(torch.nn.Module):
    def forward(self, pred_audio, pred_vision, labels):
        return F.cross_entropy(pred_audio, labels) + F.cross_entropy(
            pred_vision, labels
        )


class RelLoss(torch.nn.Module):
    def modality_loss(self, projected, original):
        return F.mse_loss(
            torch.cdist(projected, projected, p=2),
            torch.cdist(original, original, p=2),
        )

    def forward(self, vision_proj, audio_proj, vision_emb, audio_emb):
        return self.modality_loss(vision_proj, vision_emb) + self.modality_loss(
            audio_proj, audio_emb
        )


class CILLoss(torch.nn.Module):
    def __init__(self, num_classes, emb_size):
        super().__init__()
        etf = torch.eye(num_classes)
        etf -= torch.mean(etf, dim=0, keepdim=True)
        etf = F.normalize(etf, p=2, dim=1)
        if emb_size > num_classes:
            padding = torch.zeros(num_classes, emb_size - num_classes)
            etf = torch.cat([etf, padding], dim=1)
        self.register_buffer("fixed_centroids", etf)

    def forward(self, vision_proj, audio_proj, labels):
        centroids = self.fixed_centroids[labels]
        loss_vision = F.mse_loss(vision_proj, centroids)
        loss_audio = F.mse_loss(audio_proj, centroids)
        loss_modality_gap = F.mse_loss(vision_proj, audio_proj)
        return loss_vision + loss_audio + (0.1 * loss_modality_gap)


class ContrastiveSupervisedDistilationLoss(torch.nn.Module):
    def __init__(self, temperature=0.07, base_temperature=0.07):
        super().__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature

    def forward(self, features_now, features_prev, labels):
        batch_size = features_now.shape[0]
        labels = labels.unsqueeze(1)
        mask = torch.eq(labels, labels.T).float()
        mask = mask.repeat(2, 2)

        features = torch.cat([features_now, features_prev], dim=0)
        logits = torch.div(torch.matmul(features, features.T), self.temperature)
        logits_max, _ = torch.max(logits, dim=1, keepdim=True)
        logits = logits - logits_max.detach()

        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size * 2, device=features.device).view(-1, 1),
            0,
        )
        mask = mask * logits_mask

        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))

        mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1)
        loss = -(self.temperature / self.base_temperature) * mean_log_prob_pos
        return loss.view(2, batch_size).mean()


class ComposedLoss(torch.nn.Module):
    def __init__(
        self,
        emb_size,
        num_classes,
        cil_loss_weight,
        rel_loss_weight,
        distil_loss_weight,
    ):
        super().__init__()
        self.CE = CELoss()
        self.Rel = RelLoss()
        self.Simplex = CILLoss(num_classes=num_classes, emb_size=emb_size)
        self.DistilLoss = ContrastiveSupervisedDistilationLoss()

        self.simplex_w = cil_loss_weight
        self.rel_w = rel_loss_weight
        self.distil_w = distil_loss_weight

    def forward(
        self,
        vision_proj,
        audio_proj,
        vision_proj_prev,
        audio_proj_prev,
        vision_emb,
        audio_emb,
        pred_audio,
        pred_vision,
        labels,
        len_vision,
        len_audio,
    ):
        dims = torch.arange(vision_proj.shape[1], device=vision_proj.device)
        mask_vision = dims < len_vision.unsqueeze(1)
        mask_audio = dims < len_audio.unsqueeze(1)

        vision_proj = vision_proj * mask_vision
        audio_proj = audio_proj * mask_audio
        vision_proj_prev = vision_proj_prev * mask_vision
        audio_proj_prev = audio_proj_prev * mask_audio
        vision_emb = vision_emb * mask_vision
        audio_emb = audio_emb * mask_audio

        loss_ce = self.CE(pred_audio, pred_vision, labels)
        loss_rel = self.Rel(vision_proj, audio_proj, vision_emb, audio_emb)
        loss_simplex = self.Simplex(vision_proj, audio_proj, labels)
        loss_distil = self.DistilLoss(
            audio_proj, audio_proj_prev, labels
        ) + self.DistilLoss(vision_proj, vision_proj_prev, labels)

        return (
            loss_ce
            + self.rel_w * loss_rel
            + self.simplex_w * loss_simplex
            + self.distil_w * loss_distil
        )
