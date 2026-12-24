"""Create a reusable cache from one or more official OSV-5M ZIPs."""
import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from PIL import Image, ImageOps


def open_rgb(source):
    with Image.open(source) as image:
        return ImageOps.exif_transpose(image).convert('RGB')


def encoder():
    import torch
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
    name = 'openai/clip-vit-base-patch32'
    device = "cpu"
    processor = CLIPImageProcessor.from_pretrained(name)
    model = CLIPVisionModelWithProjection.from_pretrained(name).to(device).eval()
    model.requires_grad_(False)

    @torch.inference_mode()
    def encode(images):
        pixels = processor(images=images, return_tensors='pt').pixel_values.to(device)
        vectors = model(pixel_values=pixels).image_embeds
        return torch.nn.functional.normalize(vectors, dim=1).cpu().numpy()
    return encode


def metadata(split, ids):
    cols = ['id', 'latitude', 'longitude', 'country']
    chunks = pd.read_csv(split+'.csv', usecols=cols, dtype={'id':str}, keep_default_na=False,
                         chunksize=100000)
    wanted = set(ids)
    matches = pd.concat([c[c.id.isin(wanted)] for c in chunks]).set_index('id')
    return matches.loc[ids]


def download(split, archives):
    from huggingface_hub import hf_hub_download
    for name in [split+'.csv'] + [f'images/{split}/{i:02}.zip' for i in range(archives)]:
        hf_hub_download('osv5m/osv5m', name, repo_type='dataset', local_dir='.')


def extract(split, archives, limit, batch, encode=None):
    import random
    import time
    cache = Path('cache') / split
    cache.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    done = 0
    for i in range(archives):
        with ZipFile(f'images/{split}/{i:02}.zip') as z:
            names = sorted(n for n in z.namelist() if n.lower().endswith(('.jpg','.jpeg','.png','.webp')))
            random.Random(i).shuffle(names)
            if not names:
                raise ValueError('No images found in archive')
            for start in range(0, min(limit, len(names)), 256):
                # Stable chunks let a larger run reuse the same prefix.
                chunk = names[start:start+256]
                target = cache / f'{i:02}-{start:06}.npz'
                if target.exists():
                    continue
                if encode is None:
                    encode = encoder()
                    started = time.monotonic()
                blocks = []
                for j in range(0, len(chunk), batch):
                    photos = [open_rgb(BytesIO(z.read(n))) for n in chunk[j:j+batch]]
                    blocks.append(encode(photos))
                tmp = target.with_suffix('.tmp')
                with tmp.open('wb') as f:
                    np.savez(f, ids=[Path(n).stem for n in chunk], x=np.vstack(blocks))
                tmp.replace(target)
                done += len(chunk)
                print(target, round(done/(time.monotonic()-started), 2), 'images/sec', flush=True)


def dataset(split, archives, limit):
    blocks, ids = [], []
    for i in range(archives):
        remaining = limit
        for path in sorted((Path('cache')/split).glob(f'{i:02}-*.npz')):
            with np.load(path) as data:
                blocks.append(data['x'][:remaining])
                ids.extend(data['ids'][:remaining])
            remaining -= len(blocks[-1])
            if remaining <= 0:
                break
        if remaining == limit:
            raise ValueError(f'Run extract first for {split} archive {i}')
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate image IDs')
    rows = metadata(split, ids)
    points = rows[['latitude','longitude']].to_numpy(float)
    if not np.isfinite(points).all() or (np.abs(points)>[90,180]).any():
        raise ValueError('Invalid GPS coordinates')
    return np.vstack(blocks), points, rows.country.to_numpy(str), np.array(ids)
