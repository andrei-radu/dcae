import torch


def compute_distances(query_embs, gallery_embs, batch_size=32):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    query_embs = torch.nn.functional.normalize(query_embs.to(device), dim=1)
    gallery_embs = torch.nn.functional.normalize(gallery_embs.to(device), dim=1)
    distances = [1.0 - q @ gallery_embs.T for q in query_embs.split(batch_size)]
    return torch.cat(distances).cpu()


def compute_cmc1(distances, q_labels, g_labels):
    hits = sum(
        int(g_labels[torch.argsort(dist)[0]] == q_label)
        for dist, q_label in zip(distances, q_labels)
    )
    return hits / len(q_labels)


def compute_mAP(distances, q_labels, g_labels, chunk_size=1024):
    positions = torch.arange(1, distances.size(1) + 1, dtype=torch.float32)

    aps, first_ranks = [], []
    for start in range(0, distances.size(0), chunk_size):
        dist = distances[start : start + chunk_size]
        q_lab = q_labels[start : start + chunk_size]

        order = torch.argsort(dist, dim=1)
        rel = (g_labels[order] == q_lab[:, None]).float()
        num_rel = rel.sum(dim=1)
        valid = num_rel > 0
        if not valid.any():
            continue
        rel, num_rel = rel[valid], num_rel[valid]

        precision_at_k = rel.cumsum(dim=1) / positions
        aps.append((precision_at_k * rel).sum(dim=1) / num_rel)
        first_ranks.append(rel.argmax(dim=1) + 1)

    if not aps:
        return {"mAP": 0.0, "MRR": 0.0, "MedR": float("nan")}

    aps = torch.cat(aps)
    first_ranks = torch.cat(first_ranks).float()
    return {
        "mAP": aps.mean().item(),
        "MRR": (1.0 / first_ranks).mean().item(),
        "MedR": torch.quantile(first_ranks, 0.5).item(),
    }


def compute_recall_at_k(distances, q_ids, g_ids, ks=(1, 5, 10)):
    max_k = min(max(ks), distances.size(1))
    topk_idx = distances.topk(max_k, dim=1, largest=False).indices
    matches = g_ids[topk_idx] == q_ids[:, None]
    return {k: matches[:, :k].any(dim=1).float().mean().item() for k in ks}
