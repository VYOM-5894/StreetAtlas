from pathlib import Path
import numpy as np
import torch
from regional import load_regional
from ranking import Regions
from geo import refine


class Engine:
    def __init__(self, folder):
        model = load_regional(folder / "regional.npz")
        self.mlp = model["network"]
        self.centers = model["centers"]
        self.regions = Regions(self.centers, model["countries"])
        self.linear = torch.nn.Linear(512, len(self.centers))
        self.linear.load_state_dict(torch.load(folder / "linear.pt", map_location="cpu", weights_only=True))
        self.index = None
        if (folder / "locations.faiss").exists():
            import faiss
            with np.load(folder / "geo.npz") as data:
                if not np.allclose(data["centers"], self.centers):
                    raise ValueError("Use the matching V2 geo.npz")
                self.locations = data["loc"]
            self.index = faiss.read_index(str(folder / "locations.faiss"))
            if self.index.d != 512 or self.index.ntotal != len(self.locations) or len(self.locations)<100:
                raise ValueError("Mismatched V2 index and locations")

    @torch.inference_mode()
    def run(self, x):
        x = np.ascontiguousarray(x, dtype=np.float32)
        if not np.allclose(np.linalg.norm(x, axis=1), 1, atol=.001):
            raise ValueError("Expected normalized CLIP features")
        features = torch.from_numpy(x)
        linear, mlp = [net(features).softmax(1).numpy() for net in (self.linear, self.mlp)]
        points, _ = refine(mlp, self.centers)
        if self.index is not None:
            scores, ids = self.index.search(x, 100)
            matches = zip(scores, self.locations[ids])
        else:
            matches = [(np.empty(0), np.empty((0, 2)))] * len(x)
        ranked = [self.regions.rank(a, b, s, loc) for a, b, (s, loc) in zip(linear, mlp, matches)]
        return [(points[i], r[0], r[2], r[3]) for i, r in enumerate(ranked)]
