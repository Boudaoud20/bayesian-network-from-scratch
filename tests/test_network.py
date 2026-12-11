"""Tests of the Bayesian network: the graph, the joint, enumeration, sampling, rejection sampling and likelihood weighting.
Run from the project root:  python -m pytest tests -q
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bayesian_network import BayesianNetwork  # noqa: E402

EXACT_LIGHT: float = 0.136 / 0.787                                            # P(Rain = light | Train = on time), by hand


def make_network(approach="enumeration", n_samples=10000):
    """The network: Rain -> Maintenance -> Train -> Appointment, and Rain -> Train."""
    network = BayesianNetwork([("Rain", "Maintenance"), ("Rain", "Train"), ("Maintenance", "Train"), ("Train", "Appointment")],
                              approach=approach, n_samples=n_samples)
    network.set_cpt("Rain", {"none": 0.7, "light": 0.2, "heavy": 0.1})
    network.set_cpt("Maintenance", {"none": {"yes": 0.4, "no": 0.6}, "light": {"yes": 0.2, "no": 0.8}, "heavy": {"yes": 0.1, "no": 0.9}})
    network.set_cpt("Train", {("none", "yes"): {"on time": 0.8, "delayed": 0.2}, ("none", "no"): {"on time": 0.9, "delayed": 0.1},
                              ("light", "yes"): {"on time": 0.6, "delayed": 0.4}, ("light", "no"): {"on time": 0.7, "delayed": 0.3},
                              ("heavy", "yes"): {"on time": 0.4, "delayed": 0.6}, ("heavy", "no"): {"on time": 0.5, "delayed": 0.5}})
    network.set_cpt("Appointment", {"on time": {"attend": 0.9, "miss": 0.1}, "delayed": {"attend": 0.6, "miss": 0.4}})
    return network


# ----------------------------------------------------------------------------------------- the graph
def test_graph():
    network = make_network()
    assert set(network.graph_.edges) == {("Rain", "Maintenance"), ("Rain", "Train"), ("Maintenance", "Train"), ("Train", "Appointment")}
    assert network.order_.index("Rain") < network.order_.index("Train") < network.order_.index("Appointment")
    assert network.parents_["Train"] == ["Rain", "Maintenance"] or network.parents_["Train"] == ["Maintenance", "Rain"]


def test_cycle_is_an_error():
    with pytest.raises(ValueError):
        BayesianNetwork([("A", "B"), ("B", "A")])


# ----------------------------------------------------------------------------------------- the joint
def test_joint_probability():
    network = make_network()
    assignment = {"Rain": "light", "Maintenance": "no", "Train": "delayed", "Appointment": "miss"}
    assert np.isclose(network.joint_probability(assignment), 0.2 * 0.8 * 0.3 * 0.4)


def test_joint_sums_to_one():
    network = make_network()
    total = 0.0
    for r in ["none", "light", "heavy"]:
        for m in ["yes", "no"]:
            for t in ["on time", "delayed"]:
                for a in ["attend", "miss"]:
                    total += network.joint_probability({"Rain": r, "Maintenance": m, "Train": t, "Appointment": a})
    assert np.isclose(total, 1.0)


# ----------------------------------------------------------------------------------------- enumeration
def test_enumeration_by_hand():
    posterior = make_network().query("Appointment", {"Rain": "light", "Maintenance": "no"})
    assert np.isclose(posterior["attend"], 0.7 * 0.9 + 0.3 * 0.6)
    assert np.isclose(posterior.sum(), 1.0)


def test_enumeration_question():
    assert np.isclose(make_network().query("Rain", {"Train": "on time"})["light"], EXACT_LIGHT)


# ----------------------------------------------------------------------------------------- sampling
def test_sample_shape_and_seed():
    network = make_network()
    rows = network.sample(50, random_state=3)
    assert rows.shape == (50, 4)
    assert rows.equals(network.sample(50, random_state=3))


def test_sample_frequencies():
    rows = make_network().sample(5000)
    assert abs((rows["Rain"] == "none").mean() - 0.7) < 0.03


# ----------------------------------------------------------------------------------------- approximate inference
@pytest.mark.parametrize("approach", ["rejection", "weighting"])
def test_approximate_close_to_exact(approach):
    network = make_network(approach, n_samples=20000)
    assert abs(network.query("Rain", {"Train": "on time"})["light"] - EXACT_LIGHT) < 0.03


@pytest.mark.parametrize("approach", ["rejection", "weighting"])
def test_same_seed_same_answer(approach):
    a = make_network(approach, n_samples=500).query("Rain", {"Train": "on time"})
    b = make_network(approach, n_samples=500).query("Rain", {"Train": "on time"})
    assert a.equals(b)


def test_rejection_throws_samples_away():
    network = make_network("rejection", n_samples=2000)
    network.query("Rain", {"Train": "on time", "Maintenance": "yes"})
    assert 0 < network.n_used_ < 2000


def test_weighting_uses_every_sample():
    network = make_network("weighting", n_samples=2000)
    network.query("Rain", {"Train": "on time", "Maintenance": "yes"})
    assert network.n_used_ == 2000


# ----------------------------------------------------------------------------------------- validation
def test_wrong_parameters():
    with pytest.raises(ValueError):
        make_network().__setattr__("approach", "magic")
    with pytest.raises(TypeError):
        make_network().__setattr__("n_samples", True)
    with pytest.raises(ValueError):
        make_network().__setattr__("random_state", -1)


def test_wrong_cpts():
    network = BayesianNetwork([("A", "B")])
    with pytest.raises(ValueError):
        network.set_cpt("B", {"x": {"p": 0.5, "q": 0.5}})                          # the parent has no CPT yet
    with pytest.raises(ValueError):
        network.set_cpt("A", {"x": 0.5, "y": 0.4})                                 # does not sum to 1
    network.set_cpt("A", {"x": 0.5, "y": 0.5})
    with pytest.raises(ValueError):
        network.set_cpt("B", {"x": {"p": 0.5, "q": 0.5}})                          # the row of "y" is missing


def test_wrong_queries():
    network = make_network()
    with pytest.raises(ValueError):
        network.query("Nothing")
    with pytest.raises(ValueError):
        network.query("Rain", {"Rain": "none"})
    with pytest.raises(ValueError):
        network.query("Rain", {"Train": "cancelled"})
    with pytest.raises(ValueError):
        BayesianNetwork([("A", "B")]).query("A")                                   # no CPTs yet
