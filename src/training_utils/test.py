import rich
import torch

from models.heads import ResidualMLPProjector
from utils.display import plot_matrix, print_matrix, save_matrix_csv
from utils.metrics import (
    compute_cmc1,
    compute_distances,
    compute_mAP,
    compute_recall_at_k,
)

INSTANCE_KS = (1, 5, 10)
METRIC_SLUGS = {
    "CMC@1": "cmc",
    "mAP": "map",
    "MRR": "mrr",
    "MedR": "medr",
    "R@1": "r1",
    "R@5": "r5",
    "R@10": "r10",
}
LOWER_IS_BETTER = {"MedR"}


def load_projector(state_dicts, modality, emb_dim):
    model = ResidualMLPProjector(emb_dim)
    model.load_state_dict(
        state_dicts["embedder_audio" if modality == "a" else "embedder_vision"]
    )
    return model.eval()


@torch.no_grad()
def encode_set(model, dset, modality):
    embs, labels = [], []
    for idx in range(len(dset)):
        vision_emb, audio_emb, label, _, _ = dset[idx]
        embs.append(model(audio_emb if modality == "a" else vision_emb))
        labels.append(label)
    return torch.stack(embs), torch.tensor(labels, dtype=torch.long)


def get_class_metrics(q_embs, q_labels, g_embs, g_labels):
    distances = compute_distances(q_embs, g_embs)
    ranking = compute_mAP(distances, q_labels, g_labels)
    return {
        "CMC@1": compute_cmc1(distances, q_labels, g_labels) * 100.0,
        "mAP": ranking["mAP"] * 100.0,
        "MRR": ranking["MRR"] * 100.0,
        "MedR": ranking["MedR"],
    }


def get_instance_ids(dsets):
    codes = {}
    ids = [codes.setdefault(i, len(codes)) for d in dsets for i in d.csv["id"].tolist()]
    return torch.tensor(ids, dtype=torch.long)


def get_instance_recall(q_embs, g_embs, instance_ids):
    distances = compute_distances(q_embs, g_embs)
    recalls = compute_recall_at_k(distances, instance_ids, instance_ids, ks=INSTANCE_KS)
    return {f"R@{k}": recall * 100.0 for k, recall in recalls.items()}


def full_evaluation(q_sets, g_sets, model_pool, task, emb_dim):
    num_tasks = len(model_pool)
    q_modality, g_modality = task[0], task[-1]
    cross_modal = q_modality != g_modality
    q_set = torch.utils.data.ConcatDataset(q_sets)
    g_set = torch.utils.data.ConcatDataset(g_sets)
    instance_ids = get_instance_ids(g_sets)

    galleries = [
        encode_set(load_projector(state, g_modality, emb_dim), g_set, g_modality)
        for state in model_pool
    ]

    matrices = {}
    for i in range(num_tasks):
        q_model = load_projector(model_pool[i], q_modality, emb_dim)
        q_embs, q_labels = encode_set(q_model, q_set, q_modality)
        if cross_modal:
            inst_q_embs, _ = encode_set(q_model, g_set, q_modality)

        for j in range(i + 1):
            g_embs, g_labels = galleries[j]
            results = get_class_metrics(q_embs, q_labels, g_embs, g_labels)
            if cross_modal:
                results.update(get_instance_recall(inst_q_embs, g_embs, instance_ids))
            for name, value in results.items():
                matrix = matrices.setdefault(name, torch.zeros(num_tasks, num_tasks))
                matrix[i, j] = value
    return matrices


def cil_evaluation(q_sets, g_sets, model_pool, task, emb_dim, ticks, run_dir):
    rich.print("[blue][INFO] Start evaluation[/]")
    matrices = full_evaluation(q_sets, g_sets, model_pool, task, emb_dim)
    for name, matrix in matrices.items():
        matrix = matrix.numpy()
        path = f"{run_dir}/{METRIC_SLUGS[name]}"
        print_matrix(matrix, title=name, logfile=f"{run_dir}/log.txt")
        plot_matrix(
            matrix,
            save_path=f"{path}.png",
            ticks=ticks,
            title=name,
            higher_is_better=name not in LOWER_IS_BETTER,
        )
        save_matrix_csv(matrix, f"{path}.csv")
    return matrices
