import numpy as np
from geo import globe, degrees, distance, refine

points = np.array([[0,179], [0,-179], [0,0]])
assert np.allclose(degrees(globe(points)), points)
assert np.isclose(distance(points[:1], points[1:2])[0], 222.39, atol=.1)
guess, best = refine(np.array([[.45,.45,.1]]), globe(points))
assert np.isclose(abs(guess[0,1]), 180)
print('Passed coordinate conversion, distance and date line checks')

from io import BytesIO
from tempfile import TemporaryDirectory
from contextlib import chdir
from zipfile import ZipFile
from pathlib import Path
from PIL import Image
import pandas as pd
from features import extract, dataset

with TemporaryDirectory() as temp, chdir(temp):
    Path('images/train').mkdir(parents=True)
    with ZipFile('images/train/00.zip','w') as archive:
        for i in range(1, 5):
            buffer = BytesIO()
            Image.new('RGB',(10,10),(i,0,0)).save(buffer,format='PNG')
            archive.writestr(f'folder/{i}.png', buffer.getvalue())
    pd.DataFrame(dict(id=[4,3,2,1], latitude=[4,3,2,1], longitude=0, country='NA')).to_csv('train.csv',index=False)
    extract('train',1,4,2,lambda images: np.array([im.getpixel((0,0)) for im in images]))
    extract('train',1,4,2,lambda images: 1/0)
    x, gps, country, ids = dataset('train',1,4)
    assert np.array_equal(x[:,0],gps[:,0]) and (country=='NA').all()
    print('Passed ZIP decoding, ID alignment and cache reuse')
