"""All geographic functions operate on batches of rows."""
import numpy as np



def globe(points):
    lat, lon = np.radians(points).T
    return np.column_stack((np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)))


def degrees(vectors):
    x, y, z = vectors.T
    return np.degrees(np.column_stack((np.arctan2(z, np.hypot(x, y)), np.arctan2(y, x))))


def distance(a, b):
    # Chord length on a unit sphere gives the great-circle angle.
    chord = np.linalg.norm(globe(a) - globe(b), axis=1)
    return 2 * 6371 * np.arcsin(np.clip(chord / 2, 0, 1))


def make_cells(points, count):
    from sklearn.cluster import MiniBatchKMeans
    km = MiniBatchKMeans(count, batch_size=10000, random_state=0, n_init=3)
    labels = km.fit_predict(globe(points))
    centers = km.cluster_centers_
    return labels, centers / np.linalg.norm(centers, axis=1, keepdims=True)


def refine(prob, centers, radius=500):
    top = np.argsort(-prob, axis=1)[:, :5]
    candidates = centers[top]
    # Dot product equals cosine of the angle between two unit vectors.
    cosine = (candidates * candidates[:, :1]).sum(axis=2)
    weights = np.take_along_axis(prob, top, axis=1)
    weights[cosine < np.cos(radius / 6371)] = 0
    return degrees((weights[:, :, None] * candidates).sum(axis=1)), top[:, 0]
