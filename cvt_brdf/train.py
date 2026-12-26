"""Full configuration only. Supply a fresh destination for a new run."""

import csv
import random
from pathlib import Path

import numpy as np
import torch

from .data import materials
from .model import VAE


def loss(y, x, mask):
    valid = mask.unsqueeze(0).expand_as(x).bool()
    return (
        ((torch.log(y[valid] + 0.001) - torch.log(x[valid] + 0.001)) ** 2).mean().sqrt()
    )


def train(root, d, out, device):
    tables = [x for _, x in materials(root)]
    mask = (tables[0] != -1).to(device)
    random.seed(2025)
    np.random.seed(2025)
    torch.manual_seed(2025)
    torch.cuda.manual_seed_all(2025)
    model = VAE(latent_dim=d).to(device)
    batches = torch.utils.data.DataLoader(
        tables, batch_size=16, shuffle=True, num_workers=0
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=False)
    with (folder / "loss.csv").open("x", newline="") as f:
        log = csv.writer(f)
        log.writerow(["epoch", "loss"])
        for epoch in range(1, 15001):
            model.train()
            history = []
            for batch in batches:
                x = batch.to(device).float()
                opt.zero_grad(set_to_none=True)
                y, _, _ = model(x)
                error = loss(y, x, mask)
                if not torch.isfinite(error):
                    raise ArithmeticError(f"Nonfinite loss: {epoch}")
                error.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                history.append(error.item())
            if epoch == 1 or epoch % 10 == 0:
                log.writerow([epoch, np.mean(history)])
                f.flush()
    torch.save(model.state_dict(), folder / "checkpoint.pt")
