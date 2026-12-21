from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.classification.training import NAMES, make_model, split_data
from src.algorithms.trees import TeachingTree, entropy, gini, twoing
from src.association.rules import mine_rules
from src.clustering.analysis import kmeans_analysis, single_linkage
from src.geospatial.projection import projected, TO_WGS
from src.preprocessing.data import DEFAULT_CSV, FEATURES, feature_labels, prepare, read_csv


@pytest.fixture(scope="module")
def real_data():
    return prepare(read_csv(DEFAULT_CSV))[0]


def test_impurity():
    assert entropy([5, 5]) == pytest.approx(1)
    assert entropy([10, 0]) == 0
    assert gini([5, 5]) == pytest.approx(.5)
    assert twoing([10, 0], [0, 10]) == pytest.approx(.25)
    assert twoing([5, 5], [5, 5]) == 0


@pytest.mark.parametrize("criterion", ["ID3", "C4.5", "Twoing"])
def test_teaching_tree(criterion):
    X = pd.DataFrame({"speed_limit": [20]*40 + [80]*40})
    y = np.array([0]*40 + [1]*40)
    model = TeachingTree(criterion, min_leaf=2).fit(X, y)
    assert (model.predict(X) == y).all()
    assert model.root_.feature == "speed_limit"
    if criterion == "C4.5":
        assert model.root_.threshold == 50
        assert model.predict(pd.DataFrame({"speed_limit": [60]}))[0] == 1


def test_data_and_temporal_split(real_data):
    assert len(real_data) == 100927
    assert set(real_data.collision_severity.unique()) == {1, 2, 3}
    assert not {"collision_severity", "number_of_casualties", "number_of_vehicles"} & set(FEATURES)
    train, test, cutoff = split_data(real_data, 500, 200)
    assert train.date.max() < cutoff <= test.date.min()
    assert len(feature_labels(train).columns) == len(FEATURES)


def test_cleaning(real_data):
    raw = read_csv(DEFAULT_CSV).head(5).copy()
    raw = pd.concat([raw, raw.iloc[[0]], raw.iloc[[1]].assign(latitude=0)], ignore_index=True)
    clean, stats = prepare(raw)
    assert stats["Tekrar"] == 2
    assert len(clean) == 5
    raw.loc[0, "collision_index"] = "other"
    raw.loc[0, "latitude"] = 0
    _, stats = prepare(raw)
    assert stats["Geçersiz / eksik koordinat"] == 1


def test_spatial(real_data):
    data = real_data.sample(120, random_state=5)
    xy = projected(data)
    lon, lat = TO_WGS.transform(xy[:, 0], xy[:, 1])
    assert np.allclose(lon, data.longitude, atol=.0001)
    assert np.allclose(lat, data.latitude, atol=.0001)
    sample, centers, elbow, score = kmeans_analysis(data, 3)
    assert len(centers) == 3 and len(elbow) == 8 and -1 <= score <= 1
    sample, z = single_linkage(data, 3)
    assert len(z) == len(sample)-1


def test_apriori(real_data):
    rules, n = mine_rules(real_data.head(1000), .05, .3, .5)
    assert n == 1000 and not rules.empty
    assert (rules.support >= .05).all()
    assert (rules.confidence >= .3).all()
    assert (rules.lift >= .5).all()


@pytest.mark.parametrize("name", NAMES)
def test_model_training(real_data, name):
    train, test, _ = split_data(real_data, 1800, 300)
    model = make_model(name)
    model.fit(feature_labels(train), train.collision_severity.to_numpy()-1)
    p = model.predict_proba(feature_labels(test.head(5)))
    assert p.shape == (5, 3)
    assert np.allclose(p.sum(axis=1), 1, atol=1e-5)
