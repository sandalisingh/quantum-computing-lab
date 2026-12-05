import numpy as np
import random
import math
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.quantum_info import Statevector
from IPython.display import display

class GroverSearch:
    def __init__(self, dataset, state_encoder, feature_weights, offset, feature_bits, n_qubits_x, lambda_=1.2):
        self.dataset = dataset
        self.state_encoder = state_encoder
        self.feature_weights = feature_weights
        self.feature_bits = feature_bits

        self.n_qubits_x = sum(feature_bits.values())
        self.n_qubits_index = math.ceil(math.log2(len(dataset)))
        self.offset = int(offset)

        max_value = sum(
            abs(w) * (2**feature_bits[f] - 1)
            for f, w in feature_weights.items()
        )

        self.n_qubits_fx = max(1, math.ceil(math.log2(max_value + 1)))

        self.search_space = 2**self.n_qubits_index

        self.index_qubits = list(range(
            self.n_qubits_x,
            self.n_qubits_x + self.n_qubits_index
        ))

        self.fx_qubits = list(range(
            self.n_qubits_x + self.n_qubits_index,
            self.n_qubits_x + self.n_qubits_index + self.n_qubits_fx
        ))

        self.total_qubits = (
            self.n_qubits_x +
            self.n_qubits_index +
            self.n_qubits_fx
        )

        self.lambda_ = lambda_
        self.rng = random.Random(42)

        self.no_of_iterations = int(math.ceil(np.pi * (math.log2(self.search_space)) / 4))

        self.approx_state_encoder = state_encoder

        self.history = []

    def hobo(self, solution):
        return sum(
            weight * solution[feature]
            for feature, weight in self.feature_weights.items()
        )

    def decode(self, index):
        return np.array([
            (index >> i) & 1
            for i in range(self.n_qubits_x)
        ])

    def oracle(self, phi=np.pi):

        fx_reg = QuantumRegister(self.n_qubits_fx, name="pac(x)")
        oracle = QuantumCircuit(fx_reg, name="Oracle")

        binary = format(self.offset, f'0{self.n_qubits_fx}b')

        # Find every position where offset has bit 0
        for i, bit in enumerate(binary):

            if bit == '0':

                # Same prefix, but current bit becomes 1
                prefix = binary[:i] + '1'

                # Map MSB-first prefix to Qiskit qubit indices
                qubits = [
                    self.n_qubits_fx - 1 - j
                    for j in range(len(prefix))
                ]

                # Convert zero bits in prefix into ones
                for q, b in zip(qubits, prefix):
                    if b == '0':
                        oracle.x(q)

                # Apply phase to matching prefix
                if len(qubits) == 1:
                    oracle.p(phi, qubits[0])
                else:
                    oracle.mcp(phi, qubits[:-1], qubits[-1])

                # Restore original bits
                for q, b in zip(qubits, prefix):
                    if b == '0':
                        oracle.x(q)

        return oracle

    def diffuser(self):
        index_reg = QuantumRegister(self.n_qubits_index, name="index")
        qc = QuantumCircuit(index_reg, name="Diffuser")

        qc.h(range(self.n_qubits_index))
        qc.x(range(self.n_qubits_index))

        if self.n_qubits_index == 1:
            qc.z(0)
        else:
            qc.h(self.n_qubits_index - 1)
            qc.mcx(
                list(range(self.n_qubits_index - 1)),
                self.n_qubits_index - 1
            )
            qc.h(self.n_qubits_index - 1)

        qc.x(range(self.n_qubits_index))
        qc.h(range(self.n_qubits_index))

        return qc

    def grover_circuit(self, iterations):
        qc = QuantumCircuit(self.total_qubits)

        A = self.approx_state_encoder
        # A_inv = A.inverse()

        oracle = self.oracle()
        diffuser = self.diffuser()

        # Initial state preparation
        print(">> State preparation")
        qc.compose(A, inplace=True)

        print(">> Oracle and diffuser")

        input_regs = [
            QuantumRegister(self.feature_bits[f], f)
            for f in reversed(self.feature_bits)
            if self.feature_bits[f] > 0
        ]

        # Index register
        index_reg = QuantumRegister(self.n_qubits_index, "index")

        output_reg = QuantumRegister(self.n_qubits_fx, "pac(x)")

        input_regs.append(index_reg)

        grover_circuit = QuantumCircuit(*input_regs, output_reg)
        grover_circuit.compose(oracle, qubits=self.fx_qubits, inplace=True)
        grover_circuit.barrier(label="Oracle")
        grover_circuit.compose(diffuser, qubits=self.index_qubits, inplace=True)
        grover_circuit.barrier(label="Diffuser")
        display(grover_circuit.draw("mpl", scale=0.5, fold=-1))

        for _ in range(iterations):
            qc.compose(grover_circuit, inplace=True)

        return qc

    def measure(self, iterations):
        print(f"\n> Starting Grover circuit with {iterations} iterations")
        qc = self.grover_circuit(iterations)
        state = Statevector.from_instruction(qc)
        probabilities = state.probabilities(qargs=self.index_qubits)
        indices = np.where(probabilities > 1/self.search_space)[0]

        return [i for i in indices if i < len(self.dataset)]

    def run(self, max_rounds=None):
        m = 1.0
        max_m = math.sqrt(self.search_space)
        R = 0
        indices = None

        self.no_of_iterations = self.no_of_iterations if max_rounds is None else max_rounds

        print("\n> Starting Grover Search for", self.no_of_iterations, "rounds\n")

        for iteration in range(self.no_of_iterations):
            # Randomly select Grover iterations
            j = self.rng.randrange(max(1, math.ceil(m)))    # BHTT
            R += j

            output_indices = self.measure(j)
            if len(output_indices) >= 1:
                one_row = self.dataset.iloc[output_indices[0]]
                fx = self.hobo(one_row)

                if fx > self.offset:
                    return output_indices

            else:
                m = min(self.lambda_ * m, max_m)

            current_info = {
                "Round": iteration + 1,
                "Grover_iterations": j,
                "m": m
            }

            self.history.append(current_info)

            print(current_info)

        print("\n> Grover Search completed")
        print(f"Number of queries: {R}")

        return None