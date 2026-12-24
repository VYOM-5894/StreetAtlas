"""Compact inference package for the 1,000-cell StreetAtlas classifier."""
import numpy as np
import torch
from torch import nn
from geo import refine


def load_regional(path="regional.npz"):
    with np.load(path, allow_pickle=False) as data:
        centers, countries = data["centers"], data["countries"]
        net = nn.Sequential(
            nn.Linear(512, 1024), nn.BatchNorm1d(1024), nn.GELU(), nn.Dropout(.3),
            nn.Linear(1024, 512), nn.BatchNorm1d(512), nn.GELU(), nn.Dropout(.2),
            nn.Linear(512, len(centers)),
        )
        net.load_state_dict({key: torch.from_numpy(data[key]) for key in net.state_dict()})
    return dict(network=net.eval(), centers=centers, countries=countries)


@torch.inference_mode()
def predict_regional(model, x):
    features = torch.as_tensor(x, dtype=torch.float32)
    probabilities = model["network"](features).softmax(dim=1).numpy()
    points, best = refine(probabilities, model["centers"])
    return points, model["countries"][best], probabilities.max(axis=1)
