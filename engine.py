"""Profile scoring shared by the offline benchmark and the app."""
import numpy as np


def scale(values):
    values = np.maximum(values, 0)
    return values / np.maximum(values.max(axis=-1, keepdims=True), 1e-10)


def score(profiles, model):
    parts = {key: scale(profiles @ model[key]) for key in ("Item", "SVD", "Text")}
    parts["Hybrid"] = .45 * parts["Item"] + .30 * parts["SVD"] + .25 * parts["Text"]
    return parts


def rank(values, excluded, k=10):
    eligible = np.flatnonzero(~excluded)
    return eligible[np.argsort(-values[eligible], kind="stable")[:k]]


def metrics(order, relevant):
    hits = relevant[order]
    discount = 1 / np.log2(np.arange(len(order)) + 2)
    ideal = discount[:relevant.sum()].sum()
    return [hits.mean(), hits.sum() / relevant.sum(), hits @ discount / ideal]
