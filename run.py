
import argparse
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from features import download, extract, dataset, encoder, open_rgb
from model import train, evaluate, predict

def demo(n, seed):
    # Each imaginary city has a recognizable visual pattern plus noise.
    rng = np.random.default_rng(seed)
    city = rng.choice(4, n, p=[.4, .3, .2, .1])
    coords = np.array([[35.68,139.69], [48.86,2.35], [-33.87,151.21], [19.08,72.88]])
    features = np.eye(4)[city] + rng.normal(0, .4, (n, 4))
    return features, coords[city] + rng.normal(0, .15, (n, 2)), np.array(['JP','FR','AU','IN'])[city], np.arange(n)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['demo','download','extract','train','evaluate','predict','pipeline'])
    p.add_argument('photo', nargs='?')
    p.add_argument('--archives', type=int, default=1, help='Training ZIP count')
    p.add_argument('--tests', type=int, default=1, help='Test ZIP count')
    p.add_argument('--limit', type=int, default=2048, help='Images per training ZIP')
    p.add_argument('--test-limit', type=int, default=512)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--cells', type=int, default=20)
    p.add_argument('--backend', choices=['torch','sklearn'], default='torch')
    p.add_argument('--run', default='local')
    a = p.parse_args()
    if min(a.archives,a.tests,a.limit,a.test_limit,a.batch,a.epochs) < 1 or a.tests>5 or a.archives>98:
        p.error('Use positive sizes, up to 98 training and 5 test archives')
    folder = Path('runs') / a.run
    if a.action == 'demo':
        folder = Path('practice')
        train(demo(2000,0), folder, 4, a.epochs, a.backend)
        evaluate(demo(500,1), folder)
        return
    if a.action == 'predict':
        if not a.photo:
            p.error('Supply an image path')
        with np.load(folder/'best.npz') as m:
            point, name, prob = predict(m, encoder()([open_rgb(a.photo)]))
        print('Latitude, longitude', *point[0], 'Cell country', name[0], 'Cell probability', prob[0])
        return
    for split, num, limit in [('train',a.archives,a.limit),('test',a.tests,a.test_limit)]:
        if a.action in ('download','pipeline'):
            download(split,num)
        if a.action in ('extract','pipeline'):
            extract(split,num,limit,a.batch)
        if split=='train' and a.action in ('train','pipeline'):
            train(dataset(split,num,limit),folder,a.cells,a.epochs,a.backend)
        if split=='test' and a.action in ('evaluate','pipeline'):
            evaluate(dataset(split,num,limit),folder)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
