from IPython.display import display
import numpy as np
import random
import math
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.quantum_info import Statevector

class GroverAdaptiveSearch:
    def __init__(self, state_encoder, hobo, constant_term, lambda_=1.2):

        self.state_encoder = state_encoder
        self.hobo_dict = hobo
        self.constant_term = constant_term

        self.n_qubits_x = max(max(key) for key in hobo.keys()) + 1
        max_value = sum(value if value > 0 else 0 for value in hobo.values())
        self.n_qubits_fx = max(1, math.ceil(math.log2(max_value + self.constant_term + 1)))

        self.search_space = 2 ** self.n_qubits_x
        self.total_qubits = self.n_qubits_x + self.n_qubits_fx

        self.lambda_ = lambda_
        self.rng = random.Random(42)

        self.no_of_iterations = np.pi * int(math.ceil(math.log2(self.search_space))) / 4

        self.approx_state_encoder = state_encoder.to_gate(
            label="Approximate QUBO Encoder"
        )

        # self.approx_state_encoder_inverse = self.approx_state_encoder.inverse()

        # Initial random solution
        self.best_x_in_dec = self.rng.randrange(self.search_space)
        self.best_x_in_binary = self.decode(self.best_x_in_dec)
        self.best_fx = self.hobo(self.best_x_in_binary) + self.constant_term

    def hobo(self, solution):
        fx = 0

        for variables, coefficient in self.hobo_dict.items():
            product = 1

            for i in variables:
                product *= solution[i]

            fx += coefficient * product

        return int(fx)

    def decode(self, index):
        return np.array([
            (index >> i) & 1
            for i in range(self.n_qubits_x)
        ])

    def oracle(self, d, phi=np.pi):
        '''
        d : current minimum
        Oracle marks all objective values less than d.
        Qiskit qubit 0 represents the LSB.
        '''
        oracle = QuantumCircuit(self.n_qubits_fx, name="Oracle")

        if d <= 0:
            return oracle

        if d >= 2 ** self.n_qubits_fx:
            return oracle

        binary_d = format(d, f"0{self.n_qubits_fx}b")
        print(f"Oracle threshold: {d}, binary: {binary_d}")

        for k in range(1, self.n_qubits_fx):   # lsb to msb
            if d & (1 << k):    # current bit in threshold is 1
                print(f"Marking all f(x) values with {k}th bit from lsb = 0")
                prefix = binary_d[:self.n_qubits_fx - k] + "1"
                print(f"Prefix: {prefix}")

                # Qubits corresponding to prefix (MSB first)
                control_qubits = list(range(self.n_qubits_fx - 1, self.n_qubits_fx - len(prefix) - 1, -1))
                print(f"Control qubits: {control_qubits}")

                # Convert prefix zeros to ones
                for q, bit in zip(control_qubits, prefix):
                    if bit == "0":
                        oracle.x(q)

                # Apply phase
                if len(control_qubits) == 1:
                    oracle.p(phi, control_qubits[0])
                else:
                    oracle.mcp(phi, control_qubits[:-1], control_qubits[-1])

                # Restore original bit values
                for q, bit in zip(control_qubits, prefix):
                    if bit == "0":
                        oracle.x(q)

        return oracle

    def diffuser(self):
        # Reflection about the all-zero state
        qc = QuantumCircuit(self.n_qubits_x)

        qc.x(range(self.n_qubits_x))

        if self.n_qubits_x == 1:
            qc.z(0)

        else:
            qc.h(self.n_qubits_x - 1)
            qc.mcx(list(range(self.n_qubits_x - 1)), self.n_qubits_x - 1)
            qc.h(self.n_qubits_x - 1)

        qc.x(range(self.n_qubits_x))

        return qc

    def grover_circuit(self, threshold, iterations):
        qc = QuantumCircuit(self.total_qubits)

        all_qubits = list(range(self.total_qubits))
        x_qubits = list(range(self.n_qubits_x))
        fx_qubits = list(range(self.n_qubits_x, self.total_qubits))

        oracle = self.oracle(threshold)
        diffuser = self.diffuser()

        x_reg = QuantumRegister(self.n_qubits_x, name="x")
        fx_reg = QuantumRegister(self.n_qubits_fx, name="f(x)")
        grover_circuit = QuantumCircuit(x_reg, fx_reg, name="Grover Circuit")
        grover_circuit.compose(oracle, qubits=fx_qubits, inplace=True)
        grover_circuit.barrier(label="Oracle")
        grover_circuit.compose(diffuser, qubits=x_qubits, inplace=True)
        grover_circuit.barrier(label="Diffuser")
        display(grover_circuit.draw("mpl", scale=0.5, fold=-1))

        for _ in range(iterations):
            qc.compose(grover_circuit, inplace=True)

        return qc

    def measure(self, threshold, iterations):
        qc = self.grover_circuit(threshold, iterations)
        state = Statevector.from_instruction(qc)
        probabilities = state.probabilities(qargs=list(range(self.n_qubits_x)))
        result = self.rng.choices(range(self.search_space), weights=probabilities, k=1)[0]

        return result

    def run(self, max_rounds=None):
        m = 1.0
        max_m = math.sqrt(self.search_space)
        R = 0
        lower_bound = 0

        print("Initial solution, x:", self.best_x_in_binary)
        print("Initial cost, f(x):", self.best_fx)

        self.no_of_iterations = self.no_of_iterations if max_rounds is None else max_rounds

        print("\n> Starting Grover Adaptive Search for", self.no_of_iterations, "rounds\n")

        for iteration in range(self.no_of_iterations):
            # Randomly select Grover iterations
            upper_bound = max(1, math.floor(m))+1
            if upper_bound > lower_bound:
                j = self.rng.randrange(lower_bound, upper_bound)    # BHTT # randrange(a.b) returns a random integer N such that a <= N < b
            else:
                j = 0

            print(f"Round {iteration + 1}, j = {j}, range = [{lower_bound}, {upper_bound}), m = {m:.2f}")

            # Mark all f(x) values < current best value
            threshold = self.best_fx 
            candidate_index = self.measure(threshold, j)
            R += j

            candidate = self.decode(candidate_index)
            candidate_cost = self.hobo(candidate) + self.constant_term
            improved = False

            if candidate_cost < self.best_fx:
                self.best_x_in_dec = candidate_index
                self.best_x_in_binary = candidate
                self.best_fx = candidate_cost 

                m = j + 1   # iteration window moved to current j and j + 1
                improved = True
                if j != 0: # grover search was performed, so we can increase the lower bound for j in the next round
                    lower_bound = j + 1

            else:
                m = min(self.lambda_ * m, max_m)

            current_info = {
                "Candidate": candidate.tolist(),
                "Candidate_cost": candidate_cost,
                "Best_solution": self.best_x_in_binary.tolist(),
                "Best_cost": self.best_fx,
                "Improved": improved
            }

            print(current_info)

        print("\n> Grover Adaptive Search completed")
        print(f"Number of queries: {R}")

        return self.best_x_in_binary, self.best_fx
