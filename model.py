"""One linear head, two training backends, portable numeric checkpoints."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from geo import globe, make_cells, refine, distance, degrees


def weights(x, y, count, epochs, backend):
    if backend == 'sklearn':
        from sklearn.neural_network import MLPClassifier
        net = MLPClassifier(hidden_layer_sizes=(), random_state=7, batch_size=min(len(x),128),
                            learning_rate_init=.01)
        for _ in range(epochs):
            net.partial_fit(x, y, classes=np.arange(count))
            w, b = net.coefs_[0], net.intercepts_[0]
            if count == 2:
                w = np.column_stack([np.zeros_like(w), w])
                b = np.r_[0., b]
            yield w, b, net.loss_
        return
    import torch
    from torch import nn
    torch.manual_seed(7)
    torch.set_num_threads(min(6, torch.get_num_threads()))
    net = nn.Linear(x.shape[1], count)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.01)
    loss_fn = nn.CrossEntropyLoss()
    inputs = torch.tensor(x, dtype=torch.float32)
    targets = torch.tensor(y, dtype=torch.long)
    for _ in range(epochs):
        total = 0.
        for idx in torch.randperm(len(y)).split(128):
            optimizer.zero_grad()
            loss = loss_fn(net(inputs[idx]), targets[idx])
            loss.backward()
            optimizer.step()
            total += loss.item()*len(idx)
        yield net.weight.detach().numpy().T, net.bias.detach().numpy(), total/len(y)


def predict(model, x):
    scores = x @ model['w'] + model['b']
    prob = np.exp(scores - scores.max(axis=1, keepdims=True))
    prob /= prob.sum(axis=1, keepdims=True)
    points, best = refine(prob, model['centers'])
    return points, model['countries'][best], prob.max(axis=1)


def train(data, folder, cells, epochs, backend):
    x, points, countries, ids = data
    # Hold out entire 0.1-degree tiles to reduce near-duplicate leakage.
    groups = np.unique(np.floor(points*10), axis=0, return_inverse=True)[1].ravel()
    fit, val = next(GroupShuffleSplit(n_splits=1, test_size=.15, random_state=7).split(x, groups=groups))
    if cells < 2 or cells > len(fit):
        raise ValueError('Choose between 2 and the training row count for --cells')
    y, centers = make_cells(points[fit], cells)
    active, y = np.unique(y, return_inverse=True)
    centers = centers[active]
    if len(active) < 2:
        raise ValueError('Need at least two occupied cells')
    names = pd.Series(countries[fit]).groupby(y).agg(lambda c: c.value_counts().idxmax()).to_numpy(str)
    print(len(fit), 'training,', len(val), 'validation,', len(active), 'occupied cells')
    folder.mkdir(parents=True, exist_ok=True)
    for report in ("metrics.csv", "confusions.csv", "predictions.csv"):
        (folder/report).unlink(missing_ok=True)
    history = []
    best = -1
    for epoch, (w,b,loss) in enumerate(weights(x[fit], y, len(active), epochs, backend), 1):
        model = dict(w=w, b=b, centers=centers, countries=names, common=np.bincount(y).argmax())
        errors = [distance(predict(model, x[idx])[0], points[idx]) for idx in np.array_split(val, (len(val)+511)//512)]
        score = geoscore(np.concatenate(errors))
        print(f'{epoch:3d}  loss {loss:.4f}  validation GeoScore {score:.1f}', flush=True)
        history.append(dict(epoch=epoch, loss=loss, validation_geoscore=score))
        if score > best:
            best = score
            np.savez(folder/'next.npz', **model, epoch=epoch, backend=backend)
            (folder/'next.npz').replace(folder/'best.npz')
        pd.DataFrame(history).to_csv(folder/'history.csv', index=False)


def geoscore(km):
    return np.mean(5000*np.exp(-km/1492.7))


def evaluate(data, folder):
    x, truth, country, ids = data
    with np.load(folder/'best.npz') as saved:
        m = dict(saved)
    guesses = [predict(m, x[i:i+512]) for i in range(0,len(x),512)]
    points, names, prob = [np.concatenate(parts) for parts in zip(*guesses)]
    common = int(m['common'])
    baseline = np.repeat(degrees(m['centers'][[common]]), len(x), axis=0)
    rows = []
    for name, pred, labels in [('baseline',baseline,m['countries'][common]), ('model',points,names)]:
        km = distance(pred, truth)
        rows.append(dict(method=name, images=len(x), mean_km=km.mean(), median_km=np.median(km),
                         country_accuracy=(labels==country).mean(), geoscore=geoscore(km)))
    summary = pd.DataFrame(rows)
    print(summary.to_string(index=False))
    summary.to_csv(folder/'metrics.csv', index=False)
    results = pd.DataFrame(dict(id=ids, latitude=truth[:,0], longitude=truth[:,1], country=country,
                                guess=names, lat=points[:,0], lon=points[:,1], probability=prob, km=km))
    results.to_csv(folder/'predictions.csv', index=False)
    results[results.country != results.guess].groupby(['country','guess']).size().sort_values(
        ascending=False).to_csv(folder/'confusions.csv', header=['count'])
