"""Run one photo through the V6 core without starting Streamlit."""
import argparse
import json
import numpy as np
from features import open_rgb
from pipeline import Street, batch, python_geo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("photo")
    args = parser.parse_args()
    image = open_rgb(args.photo)
    image.info.clear()
    points, candidates, rows, fused, warning, gap = batch([image], python_geo(), Street())[0]
    if len(candidates) != 100 or not rows or not fused or not np.isfinite(list(points.values())).all():
        raise RuntimeError("Incomplete prediction")
    print(json.dumps({"candidates": len(candidates), "stages": points,
                      "regional_warning": warning, "classifier_gap_km": gap}, default=float, indent=2))


if __name__ == "__main__":
    main()
