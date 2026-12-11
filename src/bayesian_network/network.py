import itertools

import networkx as nx
import numpy as np
import pandas as pd

from bayesian_network._utils import check_positive_int, check_seed


class BayesianNetwork:
    """
    A Bayesian network for discrete variables: a directed acyclic graph (DAG) where every node is a variable and has a conditional
    probability table (CPT) ``P(node | parents)``. The graph is a ``networkx.DiGraph``. Together the CPTs give the joint distribution:
    ``P(X_1, ..., X_n) = product of P(X_i | Parents(X_i))``.

    The CPTs are given with ``set_cpt``. Then ``query`` answers ``P(X | e)`` in three ways:

        - ``"enumeration"``: exact. ``P(X | e) = alpha * sum over y of P(X, e, y)``, y are the values of the hidden variables.
        - ``"rejection"``: approximate. Draw full samples from the network, throw away every sample that disagrees with the evidence,
          count the states of X in the samples that are left. When the evidence is rare almost every sample is thrown away.
        - ``"weighting"``: approximate, likelihood weighting. The evidence variables are fixed (never drawn), the other variables
          are drawn from their CPTs, and every sample gets the weight ``P(evidence | its parents)``. No sample is thrown away.
    """
    def __init__(self, edges: list[tuple[str, str]], approach: str = "enumeration", n_samples: int = 10000, random_state: int = 29) -> None:
        """
        :param edges: The arrows as ``(parent, child)`` pairs, for example ``[("Rain", "Train"), ("Train", "Appointment")]``.
        :param approach: How ``query`` computes: ``"enumeration"`` is exact, ``"rejection"`` and ``"weighting"`` are approximate
                         (they use ``n_samples`` and ``random_state``).
        :param n_samples: How many samples the approximate approaches draw.
        :param random_state: Seed of the sampling (the same seed gives the same answer).
        """
        if not isinstance(edges, (list, tuple)) or len(edges) == 0:
            raise TypeError("edges must be a not empty list of (parent, child) pairs.")
        for edge in edges:
            if not isinstance(edge, (list, tuple)) or len(edge) != 2:
                raise TypeError("every edge must be a (parent, child) pair.")
            if not all(isinstance(name, str) for name in edge):
                raise TypeError("the names of the variables must be strings.")
            if edge[0] == edge[1]:
                raise ValueError("a variable can not be its own parent.")

        graph: nx.DiGraph = nx.DiGraph()
        graph.add_edges_from([tuple(edge) for edge in edges])
        if not nx.is_directed_acyclic_graph(graph):
            raise ValueError("The graph has a cycle: a Bayesian network must be a directed acyclic graph.")

        self.graph_: nx.DiGraph = graph
        self.order_: list[str] = list(nx.topological_sort(graph))                  # the parents come before the children
        self.parents_: dict[str, list[str]] = {name: list(graph.predecessors(name)) for name in self.order_}
        self.approach = approach
        self.n_samples = n_samples
        self.random_state = random_state
        self.states_: dict[str, list] = {}
        self.cpts_: dict[str, dict] = {}
        self.n_used_: int | None = None                                           # samples not thrown away by the last rejection query

    # ----------------------------------------------------------------------------------------- parameters
    @property
    def approach(self) -> str:
        return self._approach

    @approach.setter
    def approach(self, approach: str) -> None:
        if not isinstance(approach, str):
            raise TypeError("approach must be a string.")
        if approach not in ("enumeration", "rejection", "weighting"):
            raise ValueError('approach must be "enumeration", "rejection" or "weighting".')
        self._approach: str = approach

    @property
    def n_samples(self) -> int:
        return self._n_samples

    @n_samples.setter
    def n_samples(self, n_samples: int) -> None:
        self._n_samples: int = check_positive_int("n_samples", n_samples)

    @property
    def random_state(self) -> int:
        return self._random_state

    @random_state.setter
    def random_state(self, random_state: int) -> None:
        self._random_state: int = check_seed(random_state)

    # ----------------------------------------------------------------------------------------- the graph
    def draw(self, ax=None):
        """
        Draw the graph with matplotlib: the roots on the left, the arrows going to the right (one column for every topological layer),
        and the states of every variable under its name.

        :param ax: The axes to draw on. The default is the current axes of matplotlib.
        :rtype ax: matplotlib.axes.Axes or None

        :returns: The axes.
        :rtype: matplotlib.axes.Axes
        """
        import matplotlib.pyplot as plt

        graph: nx.DiGraph = self.graph_.copy()
        for layer, names in enumerate(nx.topological_generations(graph)):
            for name in names:
                graph.nodes[name]["layer"] = layer
        position: dict = nx.multipartite_layout(graph, subset_key="layer")
        labels: dict = {name: name if name not in self.states_ else f"{name}\n{{{', '.join(str(s) for s in self.states_[name])}}}"
                        for name in self.order_}
        ax = plt.gca() if ax is None else ax
        nx.draw_networkx(graph, position, ax=ax, labels=labels, node_color="lightsteelblue", node_size=4500, font_size=8, arrowsize=20)
        ax.set_axis_off()
        return ax

    # ----------------------------------------------------------------------------------------- the CPTs
    def set_cpt(self, node: str, table: dict) -> None:
        """
        Give the CPT of one variable.

        A variable without parents takes ``{state: probability}``, for example ``{"none": 0.7, "light": 0.2, "heavy": 0.1}``.
        A variable with parents takes ``{(parent states): {state: probability}}`` with one key for every combination of the states
        of the parents, in the order of ``self.parents_[node]``, for example ``{("none", "yes"): {"on time": 0.8, "delayed": 0.2}, ...}``.
        A variable with one parent can use the state itself as key instead of a tuple of one state.
        Every row must sum to 1.

        :param node: The variable.
        :type node: str

        :param table: The CPT.
        :type table: dict

        :returns: none. The CPT is stored in ``self.cpts_[node]`` (always ``{(parent states): {state: probability}}``, the key of a
                  root is the empty tuple) and the states of the variable in ``self.states_[node]``.
        :rtype: None

        :raises ValueError: If the variable is unknown, a parent has no CPT yet (the CPTs are given from the roots down), the table
                            does not cover all the combinations of the parents, or a row does not sum to 1.
        :raises TypeError: If the table is not a dictionary.
        """
        if node not in self.parents_:
            raise ValueError(f"'{node}' is not a variable of the network.")
        if not isinstance(table, dict):
            raise TypeError("table must be a dictionary.")
        parents: list[str] = self.parents_[node]
        for parent in parents:
            if parent not in self.states_:
                raise ValueError(f"The CPT of the parent '{parent}' must be given before the CPT of '{node}'.")

        rows: dict = {(): table} if not parents else {(key if isinstance(key, tuple) else (key,)): row for key, row in table.items()}
        expected: set = set(itertools.product(*[self.states_[parent] for parent in parents]))
        if set(rows) != expected:
            raise ValueError("The table must have exactly one row for every combination of the states of the parents.")

        states: list = list(next(iter(rows.values())).keys())
        if len(states) < 2:
            raise ValueError("A variable needs at least two states.")
        for row in rows.values():
            if list(row.keys()) != states:
                raise ValueError("Every row of the table must have the same states, in the same order.")
            if any(p < 0 or p > 1 for p in row.values()):
                raise ValueError("The probabilities must be between 0 and 1.")
            if not np.isclose(sum(row.values()), 1.0):
                raise ValueError("Every row of a CPT must sum to 1.")
        self.states_[node] = states
        self.cpts_[node] = {key: dict(row) for key, row in rows.items()}

    def _check_ready(self) -> None:
        """
        Check that every variable has a CPT. The order of the variables is ``self.order_`` (topological sort of the graph).
        
        :raises ValueError: If a variable has no CPT.

        :returns: none
        :rtype: None


        """
        missing: list[str] = [name for name in self.order_ if name not in self.cpts_]
        if missing:
            raise ValueError(f"The network has no CPT for: {missing}. Use set_cpt first.")

    def _probability(self, node: str, state, assignment: dict) -> float:
        """
        ``P(node = state | its parents)``, the parents' states are taken from the assignment.
        
        :param node: The variable.
        :type node: str

        :param state: One of the states of the variable.
        :type state: Any

        :param assignment: The states of the parents, ``{parent: state}``.
        :type assignment: dict

        :returns: The probability of the state given the parents.
        :rtype: float
        """
        key: tuple = tuple(assignment[parent] for parent in self.parents_[node])
        return self.cpts_[node][key][state]

    # ----------------------------------------------------------------------------------------- the joint
    def joint_probability(self, assignment: dict) -> float:
        """
        The probability of one state for EVERY variable: the product of the CPT entries ``P(X_i = x_i | parents)``.
        For example ``P(light, no, delayed, miss) = P(light) * P(no | light) * P(delayed | light, no) * P(miss | delayed)``.

        :param assignment: ``{variable: state}`` for all the variables.
        :type assignment: dict

        :returns: ``P(X_1 = x_1, ..., X_n = x_n)``
        :rtype: float

        :raises ValueError: If a variable is missing or unknown, or a state is not a state of its variable.
        """
        self._check_ready()
        if set(assignment) != set(self.order_):
            raise ValueError("The assignment must give a state to every variable of the network.")
        for name in self.order_:
            if assignment[name] not in self.states_[name]:
                raise ValueError(f"'{assignment[name]}' is not a state of '{name}'.")
        probability: float = 1.0
        for name in self.order_:
            probability *= self._probability(name, assignment[name], assignment)
        return probability

    # ----------------------------------------------------------------------------------------- inference
    def query(self, variable: str, evidence: dict | None = None) -> pd.Series:
        """
        The posterior ``P(variable | evidence)``.

        :param variable: The query variable X.
        :type variable: str

        :param evidence: What was observed, ``{variable: state}``. ``None`` means nothing was observed (the marginal).
        :type evidence: dict or None

        :returns: A Series that sums to 1, indexed by the states of the variable.
        :rtype: pandas.Series

        :raises ValueError: If a variable is unknown or is both asked and observed, a state is not a state of its variable,
                            or the evidence is impossible (or, for rejection, no sample agrees with it).
        """
        self._check_ready()
        observed: dict = dict(evidence or {})
        for name in [variable] + list(observed):
            if name not in self.parents_:
                raise ValueError(f"'{name}' is not a variable of the network.")
        if variable in observed:
            raise ValueError("The query variable can not be observed at the same time.")
        for name, state in observed.items():
            if state not in self.states_[name]:
                raise ValueError(f"'{state}' is not a state of '{name}'.")

        if self.approach == "enumeration":
            scores: dict = self._enumerate(variable, observed)
        elif self.approach == "rejection":
            scores = self._rejection(variable, observed)
        else:
            scores = self._weighting(variable, observed)
        total: float = sum(scores.values())                                       # 1 / total is the alpha
        if total <= 0:
            raise ValueError("The evidence is impossible: it has probability 0.")
        return pd.Series({state: score / total for state, score in scores.items()}, name="P")

    def _enumerate(self, variable: str, observed: dict) -> dict:
        """
        Inference by enumeration: for every state of the query variable, sum the joint over all the values of the hidden variables.

        :param variable: The query variable.
        :type variable: str

        :param observed: The evidence, ``{variable: state}``.
        :type observed: dict
        
        :returns: The scores of the states of the query variable.
        :rtype: dict
        """
        hidden: list[str] = [name for name in self.order_ if name != variable and name not in observed]
        scores: dict = {}
        for state in self.states_[variable]:
            scores[state] = 0.0
            for values in itertools.product(*[self.states_[name] for name in hidden]):
                assignment: dict = dict(zip(hidden, values))
                assignment.update(observed)
                assignment[variable] = state
                scores[state] += self.joint_probability(assignment)
        return scores

    # ----------------------------------------------------------------------------------------- sampling
    def _draw(self, node: str, assignment: dict, rng: np.random.Generator):
        """
        One state of a variable, drawn from its CPT row selected by the states already drawn for its parents.

        :param node: The variable.
        :type node: str

        :param assignment: The states of the parents, ``{parent: state}``.
        :type assignment: dict

        :param rng: The random number generator.
        :type rng: numpy.random.Generator

        :returns: One state of the variable.
        :rtype: Any
        """
        key: tuple = tuple(assignment[parent] for parent in self.parents_[node])
        row: dict = self.cpts_[node][key]
        return rng.choice(list(row.keys()), p=list(row.values())).item()

    def _sample_one(self, rng: np.random.Generator) -> dict:
        """
        One full sample: the variables are drawn in topological order (ancestral sampling).

        :param rng: The random number generator.
        :type rng: numpy.random.Generator

        :returns: One sample, ``{variable: state}``.
        :rtype: dict
        """
        sample: dict = {}
        for name in self.order_:
            sample[name] = self._draw(name, sample, rng)
        return sample

    def sample(self, n: int, random_state: int = 29) -> pd.DataFrame:
        """
        Draw ``n`` rows from the network. The probability of a state in the rows is its probability in the network.

        :param n: Number of rows.
        :type n: int

        :param random_state: Seed.
        :type random_state: int

        :returns: A DataFrame with one column per variable (in topological order).
        :rtype: pandas.DataFrame

        :raises TypeError: If ``n`` is not an integer.
        :raises ValueError: If ``n`` is not bigger than zero or a CPT is missing.
        """
        self._check_ready()
        check_positive_int("n", n)
        rng = np.random.default_rng(check_seed(random_state))
        return pd.DataFrame([self._sample_one(rng) for _ in range(n)], columns=self.order_)

    def _rejection(self, variable: str, observed: dict) -> dict:
        """
        Rejection sampling: draw ``n_samples`` full samples, keep only the samples where every observed variable has the observed
        state, and count the states of the query variable in them. ``n_used_`` is the number of samples that were kept.

        :param variable: The query variable.
        :type variable: str

        :param observed: The evidence, ``{variable: state}``.
        :type observed: dict

        :returns: The scores of the states of the query variable.
        :rtype: dict
        """
        rng = np.random.default_rng(self.random_state)
        scores: dict = {state: 0.0 for state in self.states_[variable]}
        self.n_used_ = 0
        for _ in range(self.n_samples):
            sample: dict = self._sample_one(rng)
            if all(sample[name] == state for name, state in observed.items()):    # one wrong value and the sample is rejected
                scores[sample[variable]] += 1.0
                self.n_used_ += 1
        if self.n_used_ == 0:
            raise ValueError("No sample agrees with the evidence: use a bigger n_samples (or the weighting approach).")
        return scores

    def _weighting(self, variable: str, observed: dict) -> dict:
        """
        Likelihood weighting: the observed variables are fixed, the others are drawn from their CPTs. Every sample has the weight
        ``P(evidence | its parents)``, the product of ``P(e_i | parents)`` over the evidence variables. The score of a state is the sum
        of the weights of the samples that have it.

        :param variable: The query variable.
        :type variable: str

        :param observed: The evidence, ``{variable: state}``.
        :type observed: dict

        :returns: The scores of the states of the query variable.
        :rtype: dict
        """
        rng = np.random.default_rng(self.random_state)
        scores: dict = {state: 0.0 for state in self.states_[variable]}
        for _ in range(self.n_samples):
            sample: dict = {}
            weight: float = 1.0
            for name in self.order_:
                if name in observed:
                    sample[name] = observed[name]
                    weight *= self._probability(name, observed[name], sample)     # the parents are already in the sample
                else:
                    sample[name] = self._draw(name, sample, rng)
            scores[sample[variable]] += weight
        self.n_used_ = self.n_samples                                             # no sample is thrown away
        return scores
