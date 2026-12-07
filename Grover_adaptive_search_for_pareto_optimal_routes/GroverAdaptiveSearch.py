from IPython.display import display
import numpy as np
import random
import math
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.quantum_info import Statevector


def plot_oracle_amplitudes(state, n_qubits_x, objectives):
    labels, amplitudes = [], []

    for i, a in enumerate(state.data):
        if abs(a) < 1e-3:
            continue

        x = i & ((1 << n_qubits_x) - 1)
        label = format(x, f'0{n_qubits_x}b')

        offset = n_qubits_x

        for obj, data in objectives.items():
            n = data['n_qubits']
            fx = (i >> offset) & ((1 << n) - 1)

            label += f"\n{obj}: {fx}"
            offset += n

        labels.append(label)
        amplitudes.append(np.real(a))

    fig, ax = plt.subplots(figsize=(22, 7))
    ax.bar(labels, amplitudes)
    ax.axhline(0, color="black")
    ax.set(title="Oracle: Signed Amplitudes",
           xlabel="x (binary) | Objective values",
           ylabel="Signed Amplitude")
    ax.tick_params(axis="x", labelrotation=90)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    plt.show()
    plt.close(fig)


def plot_x_amplitudes(state, n_qubits_x, title):
    labels = []
    amplitudes = []

    for x in range(2**n_qubits_x):
        labels.append(format(x, f'0{n_qubits_x}b'))
        amplitudes.append(np.real(state.data[x]))

    fig, ax = plt.subplots(figsize=(18, 6))
    ax.bar(labels, amplitudes)
    ax.axhline(0, color="black")
    ax.set(title=title,
           xlabel="x (binary)",
           ylabel="Signed Amplitude")
    ax.tick_params(axis="x", labelrotation=90)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    plt.show()
    plt.close(fig)

class GroverAdaptiveSearch:
    def __init__(self, n_qubits_x, minimization_objectives):
        self.minimization_objectives = minimization_objectives
        self.n_qubits_fx = sum(
            obj['n_qubits'] for obj in minimization_objectives.values()
        )
        self.n_qubits_x = n_qubits_x

        self.search_space = 2 ** self.n_qubits_x
        self.total_qubits = self.n_qubits_x 
        self.total_qubits += self.n_qubits_fx

        self.rng = random.Random(42)

        self.objective_encoders = {
            obj: data['computation_circuit'].to_gate(label=f"Compute {obj}")
            for obj, data in self.minimization_objectives.items()
        }

        self.objective_encoders_inverse = {
            obj: encoder.inverse()
            for obj, encoder in self.objective_encoders.items()
        }

        self.best_x_in_dec = self.rng.randrange(self.search_space)
        self.best_x_in_binary = self.decode(self.best_x_in_dec)
        self.best_fx = {
            obj: self.hobo(obj, self.best_x_in_binary)
            for obj in self.minimization_objectives
        }

        # print intial set up
        print("Number of qubits for x:", self.n_qubits_x)
        print("Total qubits:", self.total_qubits)

    def hobo(self, obj, solution):
        fx = 0

        for variables, coefficient in self.minimization_objectives[obj]['function_equation'].items():
            product = 1

            for i in variables:
                product *= solution[i]

            fx += coefficient * product

        fx += self.minimization_objectives[obj]['constant_term']
        return int(fx)

    def decode(self, index):
        return np.array([
            (index >> i) & 1
            for i in range(self.n_qubits_x)
        ])

    def oracle(self, threshold_dict, phi=np.pi):
        oracle = QuantumCircuit(self.n_qubits_fx, name="Oracle")

        offset = 0
        control_qubits = []

        for obj, (t, n_qubits) in threshold_dict.items():
            if t < 0:
                return None

            if t >= 2**n_qubits:
                offset += n_qubits
                continue

            binary_t = format(t, f"0{n_qubits}b")
            print(f"Objective: {obj}, threshold: {t}, binary: {binary_t}")

            for k in range(n_qubits):
                if t & (1 << k):

                    prefix = binary_t[:n_qubits-k-1] + "0"

                    qubits = list(range(
                        offset + n_qubits - 1,
                        offset + n_qubits - len(prefix) - 1,
                        -1
                    ))

                    # Gather comparator control qubits
                    control_qubits.extend(qubits)

            offset += n_qubits

        control_qubits = list(dict.fromkeys(control_qubits))

        if not control_qubits:
            return oracle

        # Apply X to zero-controls
        for q in control_qubits:
            oracle.x(q)

        # Apply phase once
        if len(control_qubits) == 1:
            oracle.p(phi, control_qubits[0])
        else:
            oracle.mcp(phi, control_qubits[:-1], control_qubits[-1])

        # Restore
        for q in control_qubits:
            oracle.x(q)

        return oracle

    def diffuser(self, phi=np.pi):
        qc = QuantumCircuit(self.n_qubits_x, name="Long Diffuser")

        qc.h(range(self.n_qubits_x))
        qc.x(range(self.n_qubits_x))

        if self.n_qubits_x == 1:
            qc.p(phi, 0)
        else:
            qc.mcp(phi, list(range(self.n_qubits_x - 1)), self.n_qubits_x - 1)

        qc.x(range(self.n_qubits_x))
        qc.h(range(self.n_qubits_x))

        return qc

    def grover_circuit(self, threshold, iterations, visualize=False):
        x_reg = QuantumRegister(self.n_qubits_x, "x")
        fx_reg = QuantumRegister(self.n_qubits_fx, "f(x)")
        qc = QuantumCircuit(x_reg, fx_reg)

        all_qubits = list(range(self.total_qubits))
        x_qubits = list(range(self.n_qubits_x))
        fx_qubits = list(range(self.n_qubits_x, self.total_qubits))

        oracle = self.oracle(threshold)
        diffuser = self.diffuser()

        qc.h(x_qubits)
        qc.barrier(label="All possible x")

        for i in range(iterations):
            offset = self.n_qubits_x

            # Compute every objective into its own output register
            for obj, data in self.minimization_objectives.items():
                n_fx = data['n_qubits']

                qc.compose(
                    self.objective_encoders[obj],
                    qubits=list(range(self.n_qubits_x)) +
                            list(range(offset, offset + n_fx)),
                    inplace=True
                )

                offset += n_fx

            qc.barrier(label="Compute all objectives")

            qc.compose(oracle, qubits=fx_qubits, inplace=True)

            qc.barrier(label="Oracle")

            if visualize:
                state = Statevector.from_instruction(qc)

                plot_oracle_amplitudes(
                    state,
                    self.n_qubits_x,
                    self.minimization_objectives
                )

            # Uncompute objectives in reverse order
            offset = self.n_qubits_x + self.n_qubits_fx

            for obj, data in reversed(list(self.minimization_objectives.items())):
                n_fx = data['n_qubits']
                offset -= n_fx

                qc.compose(
                    self.objective_encoders_inverse[obj],
                    qubits=list(range(self.n_qubits_x)) +
                            list(range(offset, offset + n_fx)),
                    inplace=True
                )

            qc.barrier(label="Uncompute all objectives")

            qc.compose(diffuser, qubits=x_qubits, inplace=True)

            qc.barrier(label="After Diffuser")

            if visualize:
                state = Statevector.from_instruction(qc)

                plot_x_amplitudes(
                    state,
                    self.n_qubits_x,
                    f"After Diffuser [Iteration {i + 1}]"
                )

            if i==0 and visualize:
                display(qc.draw("mpl", scale=0.5, fold=-1))

        return qc

    def measure(self, threshold, iterations, visualize=False, tolerance=0.05):
        qc = self.grover_circuit(threshold, iterations, visualize)
        state = Statevector.from_instruction(qc)

        probabilities = state.probabilities(qargs=list(range(self.n_qubits_x)))
        amplitudes = np.sqrt(probabilities)

        target = 1 / np.sqrt(self.search_space)

        indices = [
            i for i, a in enumerate(amplitudes)
            if abs(a - target) <= tolerance
        ]

        return indices
    
    def run(self, visualize=False, max_rounds=None):
        m = 1.0
        max_m = math.sqrt(self.search_space)
        R = 0
        lower_bound = 0
        lambda_ = 1.2

        print("Initial solution:", self.best_x_in_binary)
        print("Initial costs:", self.best_fx)

        no_of_iterations = (
            math.ceil(math.log2(self.search_space) * 2)
            if max_rounds is None else max_rounds
        )

        print(f"Beginning Grover Adaptive Search for {no_of_iterations} rounds... ")

        for iteration in range(no_of_iterations):
            upper_bound = max(1, math.floor(m)) + 1
            j = self.rng.randrange(lower_bound, upper_bound) if upper_bound > lower_bound else 0

            print(f"\n\nRound {iteration + 1}, j = {j}, range = [{lower_bound}, {upper_bound}), m = {m:.2f}")

            # Current best thresholds
            threshold_dict = {
                obj: (self.best_fx[obj], data['n_qubits'])
                for obj, data in self.minimization_objectives.items()
            }

            candidate_indices = self.measure(threshold_dict, j, visualize)
            R += j

            single_candidate = self.decode(candidate_indices[0])

            candidate_cost = {
                obj: self.hobo(obj, single_candidate)
                for obj in self.minimization_objectives
            }

            # Strict improvement in ALL objectives
            improved = all(
                candidate_cost[obj] < self.best_fx[obj]
                for obj in self.minimization_objectives
            )

            if improved:
                self.best_x_in_dec = candidate_indices
                self.best_x_in_binary = single_candidate
                self.best_fx = candidate_cost

                m = j + 1

                if j != 0:
                    lower_bound = j + 1
            else:
                m = min(lambda_ * m, max_m)

            print({
                "Candidate": single_candidate.tolist(),
                "Candidate_cost": candidate_cost,
                "Best_solution": self.best_x_in_binary.tolist(),
                "Best_cost": self.best_fx,
                "Improved": improved
            })

        print("\nGAS completed")
        print("Queries:", R)

        return self.best_x_in_binary, self.best_fx
