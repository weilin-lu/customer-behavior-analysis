"""CPU-only shared GRU. All targets and predictions are in purchased units."""
from copy import deepcopy

import numpy as np
import torch
from torch import nn

LAGS = ["lag4", "lag3", "lag2", "lag1"]
SEED = 42


class WeeklyGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(1, 16, batch_first=True)
        self.output = nn.Linear(16, 1)

    def forward(self, inputs):
        _, state = self.gru(inputs)
        return self.output(state[-1]).flatten()


def train(train_rows, valid_rows):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    mean = float(train_rows.Actual.mean())
    scale = float(train_rows.Actual.std(ddof=0)) or 1.0
    model = WeeklyGRU()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)

    def inputs(rows):
        values = (rows[LAGS].to_numpy(dtype=float) - mean) / scale
        return torch.tensor(values, dtype=torch.float32).unsqueeze(-1)

    @torch.no_grad()
    def predict(rows):
        model.eval()
        return (model(inputs(rows)) * scale + mean).clamp_min(0).numpy()

    x = inputs(train_rows)
    y = torch.tensor((train_rows.Actual.to_numpy() - mean) / scale, dtype=torch.float32)
    best = float("inf")
    best_epoch = 0
    for epoch in range(1, 201):
        model.train()
        for batch in torch.randperm(len(y)).split(32):
            optimizer.zero_grad()
            loss = nn.functional.l1_loss(model(x[batch]), y[batch])
            loss.backward()
            optimizer.step()
        mae = float(np.abs(predict(valid_rows) - valid_rows.Actual.to_numpy()).mean())
        if mae < best:
            best_epoch, best, weights = epoch, mae, deepcopy(model.state_dict())
        if epoch - best_epoch >= 20:
            break
    if not best_epoch:
        raise ValueError("No valid checkpoint")
    model.load_state_dict(weights)
    return predict, dict(seed=SEED, mean=mean, scale=scale, best_epoch=best_epoch,
                         validation_mae=best, epochs=epoch, torch_version=torch.__version__)
