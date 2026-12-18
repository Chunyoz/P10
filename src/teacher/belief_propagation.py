"""B01 source-only minimum spanning tree and B0 exact sum-product."""

import numpy as np
import torch
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist
from scipy.special import logsumexp


@torch.no_grad()
def rooted_tree(physical, hidden, comparator):
    distance = cdist(physical, physical)
    mst = minimum_spanning_tree(
        np.where(np.eye(len(distance), dtype=bool), 0, np.maximum(distance, 1e-7))
    ).tocoo()
    if len(mst.row) != len(distance) - 1:
        raise ValueError("Source geometry did not form a connected tree.")
    edge = (
        comparator.agreement(hidden[mst.row.astype(int)], hidden[mst.col.astype(int)])
        .sigmoid()
        .cpu()
        .numpy()
    )
    neighbors = [[] for _ in distance]
    for i, j, w in zip(mst.row, mst.col, edge):
        neighbors[i].append((j, float(w)))
        neighbors[j].append((i, float(w)))
    order = [0]
    parent = np.full(len(distance), -1, dtype=np.int64)
    weight = np.zeros(len(distance))
    for i in order:
        for j, w in neighbors[i]:
            if j != parent[i]:
                order.append(j)
                parent[j] = i
                weight[j] = np.clip(w, 0.001, 0.999)
    return np.array(order), parent, weight


def normalize(x):
    return np.exp(x - logsumexp(x, axis=-1, keepdims=True))


def posterior(scores, labels, tree):
    """One upward and one downward exact sum-product pass, uniform state prior.

    Tree edge potential is 1-w+w*K*1[s_i==s_j]. Public nodes are clamped.
    """
    order, parent, weight = tree
    scores = np.asarray(scores, dtype=np.float64)
    seen = labels >= 0
    obs = scores.copy()
    obs[seen] = -np.inf
    obs[seen, labels[seen]] = scores[seen, labels[seen]]
    joint = obs + np.log(1 / obs.shape[1])
    up = np.zeros_like(joint)
    for node in order[:0:-1]:
        belief = normalize(joint[node])
        up[node] = np.log((1 - weight[node]) + weight[node] * belief * obs.shape[1])
        joint[parent[node]] += up[node]
    for node in order[1:]:
        belief = normalize(joint[parent[node]] - up[node])
        joint[node] += np.log((1 - weight[node]) + weight[node] * belief * obs.shape[1])
    return normalize(joint)
