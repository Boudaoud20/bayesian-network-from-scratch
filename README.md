# bayesian-network-from-scratch

A small Bayesian network written from scratch with NumPy and pandas (networkx only for the graph). The goal is to understand every line:
the graph, the joint probability, exact inference by enumeration, and two approximate inferences that use sampling.

## What is inside

| Part | Where |
|---|---|
| Graph representation | `BayesianNetwork.graph_` (a `networkx.DiGraph`), `BayesianNetwork.draw()` |
| Computing joint probabilities | `BayesianNetwork.joint_probability` |
| Inference by enumeration | `BayesianNetwork.query` with `approach="enumeration"` |
| Sampling | `BayesianNetwork.sample` |
| Rejection sampling | `BayesianNetwork.query` with `approach="rejection"` |
| Likelihood weighting | `BayesianNetwork.query` with `approach="weighting"` |

## Setup and quick start

Python 3.10 or newer. There is no installer, run everything with `PYTHONPATH=src`.

```
pip install -r requirements.txt
PYTHONPATH=src python examples/train_appointment.py
PYTHONPATH=src python -m pytest tests -q
```

```python
from bayesian_network import BayesianNetwork

network = BayesianNetwork([("Rain", "Train"), ("Train", "Appointment")], approach="weighting", n_samples=10000)
network.set_cpt("Rain", {"none": 0.7, "light": 0.2, "heavy": 0.1})
network.set_cpt("Train", {"none": {"on time": 0.9, "delayed": 0.1},
                          "light": {"on time": 0.7, "delayed": 0.3},
                          "heavy": {"on time": 0.5, "delayed": 0.5}})
network.set_cpt("Appointment", {"on time": {"attend": 0.9, "miss": 0.1}, "delayed": {"attend": 0.6, "miss": 0.4}})
print(network.query("Rain", {"Appointment": "miss"}))
```

`examples/train_appointment.py` is the network of the slides (Rain, Maintenance, Train, Appointment). It prints the graph, the joint
`P(light, no, delayed, miss) = 0.0192`, `P(Appointment | light, no)`, some samples, and the error of rejection sampling and likelihood
weighting for more and more samples. All the numbers in the tests were checked by hand.

## Conventions

- `approach` chooses the inference: `"enumeration"` (exact), `"rejection"` or `"weighting"` (approximate, they use `n_samples` and `random_state`).
- Every parameter is validated: a wrong type raises `TypeError`, a wrong value raises `ValueError`.
- Fitted attributes end with an underscore (`graph_`, `order_`, `cpts_`, `states_`, `n_used_`). Seed default is 29.
- The CPTs are given from the roots down, a row must sum to 1.

## Limitations

- Only discrete variables, and the CPTs are given by hand (there is no learning from data).
- Enumeration builds every combination of the hidden variables, so it is slow for big networks. The sampling is plain Python loops,
  written to be readable and not fast.
- Rejection sampling needs many samples when the evidence is rare. Likelihood weighting does not throw samples away, but its
  weights can become very different from each other.
