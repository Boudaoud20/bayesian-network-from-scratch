"""The Bayesian network: will I attend my appointment? Rain -> Maintenance -> Train -> Appointment (and Rain -> Train).
Run from the project root:  PYTHONPATH=src python examples/train_appointment.py

It shows the graph (networkx), a joint probability, the exact inference (enumeration), sampling, and the two approximate inferences
(rejection sampling and likelihood weighting) for the same question, with the error for more and more samples.
"""
import matplotlib

#matplotlib.use("Agg")# save the picture, no window
import matplotlib.pyplot as plt  

from bayesian_network import BayesianNetwork 


def make_network(approach: str = "enumeration", n_samples: int = 10000) -> BayesianNetwork:
    """The network with the CPTs of the slides."""
    network = BayesianNetwork([("Rain", "Maintenance"), ("Rain", "Train"), ("Maintenance", "Train"), ("Train", "Appointment")],
                              approach=approach, n_samples=n_samples)
    network.set_cpt("Rain", {"none": 0.7, "light": 0.2, "heavy": 0.1})
    network.set_cpt("Maintenance", {"none": {"yes": 0.4, "no": 0.6},
                                    "light": {"yes": 0.2, "no": 0.8},
                                    "heavy": {"yes": 0.1, "no": 0.9}})
    network.set_cpt("Train", {("none", "yes"): {"on time": 0.8, "delayed": 0.2},
                              ("none", "no"): {"on time": 0.9, "delayed": 0.1},
                              ("light", "yes"): {"on time": 0.6, "delayed": 0.4},
                              ("light", "no"): {"on time": 0.7, "delayed": 0.3},
                              ("heavy", "yes"): {"on time": 0.4, "delayed": 0.6},
                              ("heavy", "no"): {"on time": 0.5, "delayed": 0.5}})
    network.set_cpt("Appointment", {"on time": {"attend": 0.9, "miss": 0.1},
                                    "delayed": {"attend": 0.6, "miss": 0.4}})
    return network


if __name__ == "__main__":
    network = make_network()

    print("nodes:", list(network.graph_.nodes), "\nedges:", list(network.graph_.edges)) # 1. the graph
    network.draw()
    #plt.savefig("train_appointment.png", dpi=150, bbox_inches="tight")
    plt.show()

    joint: float = network.joint_probability({"Rain": "light", "Maintenance": "no", "Train": "delayed", "Appointment": "miss"})
    print(f"\nP(light, no, delayed, miss) = {joint:.4f}")                             # 2. the joint: 0.2 * 0.8 * 0.3 * 0.4

    print("\nP(Appointment | light, no) by enumeration:")                              # 3. inference by enumeration
    print(network.query("Appointment", {"Rain": "light", "Maintenance": "no"}).round(4))

    print("\n5 samples from the network:")                                             # 4. sampling
    print(network.sample(5))

    exact: float = network.query("Rain", {"Train": "on time"})["light"]               # the query
    print(f"\nP(Rain = light | Train = on time): exact = {exact:.4f}")
    print(f"{'n_samples':>10} {'rejection':>10} {'error':>8} {'kept':>7} {'weighting':>10} {'error':>8}")
    for n_samples in [100, 1000, 10000, 50000]:                                       # 5. rejection sampling, 6. likelihood weighting
        rejection = make_network("rejection", n_samples)
        weighting = make_network("weighting", n_samples)
        a: float = rejection.query("Rain", {"Train": "on time"})["light"]
        b: float = weighting.query("Rain", {"Train": "on time"})["light"]
        print(f"{n_samples:>10} {a:>10.4f} {abs(a - exact):>8.4f} {rejection.n_used_:>7} {b:>10.4f} {abs(b - exact):>8.4f}")
