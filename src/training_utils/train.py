from copy import deepcopy

import rich
import torch

from data.sets import create_episodic_memory
from models.heads import Classifier, ResidualMLPProjector
from models.losses import ComposedLoss

LEARNING_RATE = 1e-4
MAX_PATIENCE = 25


def compute_loss(
    batch,
    embedder_audio,
    embedder_vision,
    head,
    criterion,
    prev_embedder_audio=None,
    prev_embedder_vision=None,
):
    vision_emb, audio_emb, labels, len_vision, len_audio = batch

    vision_proj = embedder_vision(vision_emb)
    audio_proj = embedder_audio(audio_emb)
    pred_audio = head(audio_proj)
    pred_vision = head(vision_proj)

    if prev_embedder_audio is not None and prev_embedder_vision is not None:
        with torch.no_grad():
            vision_proj_prev = prev_embedder_vision(vision_emb)
            audio_proj_prev = prev_embedder_audio(audio_emb)
    else:
        vision_proj_prev = vision_emb
        audio_proj_prev = audio_emb

    return criterion(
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
    )


def train_task(
    train_set,
    episodic_memory,
    embedder_audio,
    embedder_vision,
    head,
    criterion,
    epochs,
    batch_size,
    workers,
    prev_embedder_audio=None,
    prev_embedder_vision=None,
):
    models = (embedder_audio, embedder_vision, head)
    optimizer = torch.optim.Adam(
        [param for model in models for param in model.parameters()], lr=LEARNING_RATE
    )

    if len(episodic_memory) > 0:
        train_set = torch.utils.data.ConcatDataset([train_set, episodic_memory])
    train_len = int(0.9 * len(train_set))
    train_split, val_split = torch.utils.data.random_split(
        train_set,
        [train_len, len(train_set) - train_len],
        generator=torch.Generator().manual_seed(42),
    )
    train_loader = torch.utils.data.DataLoader(
        train_split, batch_size=batch_size, shuffle=True, num_workers=workers
    )
    val_loader = torch.utils.data.DataLoader(
        val_split, batch_size=batch_size, shuffle=False, num_workers=workers
    )

    loss_args = (
        embedder_audio,
        embedder_vision,
        head,
        criterion,
        prev_embedder_audio,
        prev_embedder_vision,
    )
    best_val_loss = float("inf")
    best_epoch = 0
    best_audio, best_vision = None, None
    patience = 0

    for epoch in range(epochs):
        for model in models:
            model.train()
        for batch in train_loader:
            loss = compute_loss(batch, *loss_args)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        for model in models:
            model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                val_loss += compute_loss(batch, *loss_args).item()
        val_loss /= len(val_loader)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            best_audio = deepcopy(embedder_audio.state_dict())
            best_vision = deepcopy(embedder_vision.state_dict())
            patience = 0
        else:
            patience += 1
            if patience >= MAX_PATIENCE:
                break

    embedder_audio.load_state_dict(best_audio)
    embedder_vision.load_state_dict(best_vision)
    return best_val_loss, best_epoch


def cil_training(
    train_sets,
    emb_dim,
    memory_size,
    epochs,
    batch_size,
    workers,
    cil_loss_weight,
    rel_loss_weight,
    distil_loss_weight,
):
    num_tasks = len(train_sets)
    num_classes = len(train_sets[0].labels)

    embedder_audio = ResidualMLPProjector(emb_dim)
    embedder_vision = ResidualMLPProjector(emb_dim)
    head = Classifier(emb_dim, num_classes)
    prev_embedder_audio = None
    prev_embedder_vision = None

    criterion = ComposedLoss(
        emb_size=emb_dim,
        num_classes=num_classes,
        cil_loss_weight=cil_loss_weight,
        rel_loss_weight=rel_loss_weight,
        distil_loss_weight=0.0,
    )

    rich.print(f"[blue][INFO] Start training for {num_tasks} tasks[/]")
    model_pool = []
    for task_num, train_set in enumerate(train_sets):
        if task_num > 0:
            criterion.distil_w = distil_loss_weight
        episodic_memory = create_episodic_memory(train_sets[:task_num], memory_size)

        best_val_loss, best_epoch = train_task(
            train_set,
            episodic_memory,
            embedder_audio,
            embedder_vision,
            head,
            criterion,
            epochs=epochs,
            batch_size=batch_size,
            workers=workers,
            prev_embedder_audio=prev_embedder_audio,
            prev_embedder_vision=prev_embedder_vision,
        )
        rich.print(
            f"[blue][INFO] Task {task_num + 1}/{num_tasks}[/]: "
            f"{len(train_set)} samples + {len(episodic_memory)} from memory, "
            f"best val loss {best_val_loss:.4f} at epoch {best_epoch}/{epochs}"
        )

        prev_embedder_audio = deepcopy(embedder_audio)
        prev_embedder_vision = deepcopy(embedder_vision)
        model_pool.append(
            {
                "embedder_audio": deepcopy(embedder_audio.state_dict()),
                "embedder_vision": deepcopy(embedder_vision.state_dict()),
            }
        )
    rich.print(f"[green][DONE] Finished training for {num_tasks} tasks[/]")
    return model_pool
