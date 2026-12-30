import torch.nn as nn
import torch.nn.functional as F


class ResidualMLPProjector(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.layer1 = nn.Linear(emb_dim, emb_dim)
        self.layer2 = nn.Linear(emb_dim, emb_dim)
        self.layer_norm = nn.LayerNorm(emb_dim)

    def forward(self, x):
        out = self.layer2(F.gelu(self.layer1(x)))
        out = self.layer_norm(out + x)
        return F.normalize(out, p=2, dim=-1)


class Classifier(nn.Module):
    def __init__(self, emb_dim, num_classes):
        super().__init__()
        self.net = nn.Linear(emb_dim, num_classes)

    def forward(self, x):
        return self.net(x)
