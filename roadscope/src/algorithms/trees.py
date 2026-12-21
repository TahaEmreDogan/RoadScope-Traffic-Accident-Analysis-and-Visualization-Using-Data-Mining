"""Readable multi-class ID3, C4.5-style gain ratio, and Twoing trees.

Trees use pre-pruning through depth and minimum leaf size. C4.5 uses
continuous thresholds and the average-gain filter before gain ratio.
"""
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd


def entropy(counts):
    counts = np.asarray(counts, dtype=float)
    p = counts[counts > 0] / max(counts.sum(), 1)
    return float(-(p * np.log2(p)).sum())


def gini(counts):
    counts = np.asarray(counts, dtype=float)
    return float(1 - np.square(counts / counts.sum()).sum()) if counts.sum() else 0.0


def twoing(left, right):
    left, right = np.asarray(left, float), np.asarray(right, float)
    n = left.sum() + right.sum()
    if not n or not left.sum() or not right.sum():
        return 0.0
    return float(left.sum() * right.sum() / n**2 / 4 *
                 np.abs(left / left.sum() - right / right.sum()).sum()**2)


@dataclass
class Node:
    counts: np.ndarray
    feature: str | None = None
    threshold: float | None = None
    left_values: tuple | None = None
    children: dict = field(default_factory=dict)
    candidates: list = field(default_factory=list)


class TeachingTree:
    def __init__(self, criterion="ID3", max_depth=5, min_leaf=30):
        if criterion not in ("ID3", "C4.5", "Twoing"):
            raise ValueError("Bilinmeyen ağaç")
        self.criterion, self.max_depth, self.min_leaf = criterion, max_depth, min_leaf

    def fit(self, X, y):
        self.columns_ = list(X.columns)
        self.classes_, yy = np.unique(np.asarray(y), return_inverse=True)
        self.X_ = self._array_frame(X)
        self.y_ = yy
        self.root_ = self._grow(np.arange(len(yy)), self.columns_, 0)
        del self.X_, self.y_
        return self

    def _array_frame(self, X):
        frame = X[self.columns_].reset_index(drop=True).copy()
        for col in self.columns_:
            if col == "speed_limit" and self.criterion != "ID3":
                frame[col] = pd.to_numeric(frame[col], errors="coerce").fillna(-1)
            elif col == "speed_limit":
                frame[col] = pd.to_numeric(frame[col], errors="coerce").fillna(-1).map(lambda v: f"{v:g}")
            else:
                frame[col] = frame[col].fillna("Bilinmiyor").astype(str)
        return frame

    def _grow(self, idx, features, depth):
        y = self.y_[idx]
        counts = np.bincount(y, minlength=len(self.classes_))
        node = Node(counts)
        if depth >= self.max_depth or len(idx) < 2 * self.min_leaf or np.count_nonzero(counts) < 2:
            return node
        base = entropy(counts)
        options = []
        for col in features:
            vals, inv = np.unique(self.X_.loc[idx, col].to_numpy(), return_inverse=True)
            if len(vals) < 2:
                continue
            table = np.zeros((len(vals), len(counts)), dtype=int)
            np.add.at(table, (inv, y), 1)
            numeric = col == "speed_limit" and self.criterion != "ID3"
            if self.criterion == "Twoing" or numeric:
                if numeric:
                    splits = [(i,) for i in range(1, len(vals))]
                    masks = [np.arange(i) for (i,) in splits]
                elif len(vals) <= 10:
                    masks = [np.array((0,) + c) for k in range(len(vals)-1)
                             for c in combinations(range(1, len(vals)), k)]
                else:
                    order = np.argsort((table @ np.arange(len(counts))) / table.sum(axis=1))
                    masks = [order[:i] for i in range(1, len(vals))]
                best = None
                for mask in masks:
                    left = table[mask].sum(axis=0)
                    right = counts - left
                    if min(left.sum(), right.sum()) < self.min_leaf:
                        continue
                    gain = base - (left.sum()*entropy(left) + right.sum()*entropy(right))/len(idx)
                    ratio = gain / entropy([left.sum(), right.sum()]) if gain > 0 else 0
                    score = twoing(left, right) if self.criterion == "Twoing" else ratio
                    if best is None or score > best[0]:
                        threshold = float((vals[max(mask)] + vals[max(mask)+1])/2) if numeric else None
                        best = (score, gain, col, threshold, tuple(vals[mask]))
                if best:
                    options.append(best)
            else:
                sizes = table.sum(axis=1)
                gain = base - sum(n*entropy(row) for n, row in zip(sizes, table))/len(idx)
                score = gain if self.criterion == "ID3" else gain / entropy(sizes)
                options.append((score, gain, col, None, None))
        node.candidates = [{"feature": o[2], "score": float(o[0]), "gain": float(o[1]),
                            "threshold": o[3]} for o in options]
        if not options:
            return node
        eligible = options
        if self.criterion == "C4.5":
            avg = np.mean([o[1] for o in options])
            eligible = [o for o in options if o[1] >= avg - 1e-12]
        score, gain, col, threshold, left_values = max(eligible, key=lambda o: o[0])
        if score <= 1e-12 or gain <= 1e-12:
            return node
        node.feature, node.threshold, node.left_values = col, threshold, left_values
        values = self.X_.loc[idx, col].to_numpy()
        if left_values is not None:
            mask = np.isin(values, left_values)
            node.children = {True: self._grow(idx[mask], features, depth+1),
                             False: self._grow(idx[~mask], features, depth+1)}
        else:
            remaining = [f for f in features if f != col]
            node.children = {v: self._grow(idx[values == v], remaining, depth+1)
                             for v in np.unique(values)}
        return node

    def predict_proba(self, X):
        frame = self._array_frame(X)
        out = []
        for row in frame.to_dict("records"):
            node = self.root_
            while node.feature is not None:
                value = row[node.feature]
                if node.threshold is not None:
                    key = value <= node.threshold
                else:
                    key = value in node.left_values if node.left_values is not None else value
                if key not in node.children:
                    break
                node = node.children[key]
            out.append(node.counts / node.counts.sum())
        return np.asarray(out)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
