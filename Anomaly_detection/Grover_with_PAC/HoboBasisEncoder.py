import numpy as np
import math

from qiskit.circuit import QuantumCircuit, QuantumRegister
from qiskit.quantum_info import Statevector
from IPython.display import display

class HoboBasisEncoder:
    def __init__(self):
        self.x = None
        self.y = None
        self.n_vars = 0
        self.n_output = 0
        self.function_equation = {}
        self.compute_circuit = None
        self.qc = None
        self.offset = 0
        self.feature_qubits = {}

    def add_num(self, num, n_qubits):
        num = num % (2**n_qubits)
        num_in_binary = f"{num:0{n_qubits}b}"

        qc = QuantumCircuit(n_qubits)

        for i, bit in enumerate(reversed(num_in_binary)):
            if int(bit) == 1:
                for j in range(n_qubits - 1, i, -1):
                    # Carry occurs when all lower bits are 1
                    qc.mcx(list(range(i, j)), j)

                qc.x(i)

        return qc

    def controlled_add(self, num, controls, label=""):
        """
        Add num to output register y,
        conditioned on all control qubits being 1.
        """

        adder = self.add_num(num, len(self.y))
        adder_gate = adder.to_gate(label=label)
        controlled_gate = adder_gate.control(len(controls))
        self.compute_circuit.append(controlled_gate, controls + self.y)

    def build(self, init_qc, feature_weights, feature_bits, index_bits=2):

        self.function_equation = feature_weights

        # Allocate feature qubits in the order shown in your diagram.
        # Each feature's qubits are stored from LSB to MSB.
        self.feature_qubits = {}
        qubit_index = 0

        for feature in reversed(feature_bits):
            width = feature_bits[feature]

            if width == 0:
                continue

            self.feature_qubits[feature] = list(
                range(qubit_index, qubit_index + width)
            )

            qubit_index += width
        print("Feature qubits:", self.feature_qubits)

        self.n_vars = qubit_index + index_bits

        # Calculate the minimum and maximum possible weighted sum.
        min_value = 0
        max_value = 0

        for feature, weight in feature_weights.items():
            if feature not in feature_bits:
                continue
            max_feature_value = 2**feature_bits[feature] - 1

            contribution = int(weight) * max_feature_value

            min_value += min(0, contribution)
            max_value += max(0, contribution)

        # Offset handles negative coefficients.
        self.offset = -min_value

        # Number of qubits required for the output.
        self.n_output = max(
            1,
            math.ceil(math.log2(max_value + self.offset + 1))
        )
        print("Number of output qubits f(x):", self.n_output)

        input_regs = [
            QuantumRegister(feature_bits[f], f)
            for f in reversed(feature_bits)
            if feature_bits[f] > 0
        ]

        # Index register
        index_reg = QuantumRegister(index_bits, "index")

        output_reg = QuantumRegister(self.n_output, "pac(x)")

        input_regs.append(index_reg)

        self.x = [q for reg in input_regs for q in reg]
        self.y = list(output_reg)

        self.compute_circuit = QuantumCircuit(*input_regs, output_reg)

        # Initialize output register with offset.
        if self.offset:
            offset_adder = self.add_num(self.offset, self.n_output)

            self.compute_circuit.compose(
                offset_adder,
                qubits=self.y,
                inplace=True
            )

        # Calculate weighted sum of all features.
        for feature, weight in feature_weights.items():
            if feature not in self.feature_qubits:
                continue
            feature_qubits = self.feature_qubits[feature]

            for bit, qubit_index in enumerate(feature_qubits): # extract the bit index and qubit index
                value = weight * (2**bit) # calculate the contribution of this bit to the weighted sum

                self.controlled_add(
                    value,
                    [self.x[qubit_index]],
                    label=f"{weight}*{feature}*2^{bit}"
                )

        # Final circuit.
        self.qc = QuantumCircuit(*input_regs, output_reg)

        self.qc.compose(init_qc, inplace=True)

        self.qc.compose(self.compute_circuit, inplace=True)

        return self.qc

    def read_quantum_states(self, qc=None):
        qc = self.qc if qc is None else qc
        state = Statevector.from_instruction(qc)

        for i, amplitude in enumerate(state.data):
            if abs(amplitude) > 1e-2:
                basis = format(i, f'0{self.n_vars + self.n_output}b')

                fx = int(basis[:self.n_output], 2) - self.offset
                x = basis[self.n_output:]

                features = {
                    feature: sum(
                        int(x[self.n_vars - 1 - q]) * (2**bit)
                        for bit, q in enumerate(qubits)
                    )
                    for feature, qubits in self.feature_qubits.items()
                }

                print(f"\nFeatures: {features} ==> f(x): {fx}")

    def circuit_analysis(self):
        print("\nCIRCUIT ANALYSIS")
        print("Total qubits                                    :", self.qc.num_qubits)
        print("Circuit width (quantum bits + classical bits)   :", self.qc.width())
        print("Circuit size (total number of operations/gates) :", self.qc.size())
        print("Circuit depth/layers                            :", self.qc.depth())

        print("\nOPERATION COUNT")
        print(self.qc.count_ops())