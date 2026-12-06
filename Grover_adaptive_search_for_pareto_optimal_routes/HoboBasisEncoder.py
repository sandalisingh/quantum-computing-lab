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

    def build(self, hobo, constant_term, label=""):
        self.function_equation = hobo

        self.n_vars = max(max(key) for key in hobo.keys()) + 1
        max_value = sum(value if value > 0 else 0 for value in hobo.values())
        self.n_output = max(1, math.ceil(math.log2(max_value + self.offset + 1)))

        print(f"Number of variables: {self.n_vars}")
        print(f"Maximum value of f(x): {max_value}")
        print(f"Number of output qubits: {self.n_output}")
        print(f"Constant term: {constant_term}")

        input_reg = QuantumRegister(self.n_vars, "edge")
        output_reg = QuantumRegister(self.n_output, f"{label}")

        self.x = list(input_reg)
        self.y = list(output_reg)

        # Circuit for computing f(x), without superposition
        self.compute_circuit = QuantumCircuit(input_reg, output_reg)

        # # Initialize output register with offset
        if constant_term:
            constant_term_adder = self.add_num(constant_term, self.n_output)
            self.compute_circuit.compose(constant_term_adder, qubits=self.y, inplace=True)
            # self.compute_circuit.barrier(label=f"Added constant term = {constant_term} | {constant_term:b}")

        # Apply QUBO terms
        for variables, coefficient in hobo.items():
            if len(variables) == 1:
                i = variables[0]
                self.controlled_add(coefficient, [self.x[i]], label=f"({coefficient}.x{i})")

            elif len(variables) == 2:
                i, j = variables
                self.controlled_add(coefficient, [self.x[i], self.x[j]], label=f"({coefficient}.x{i}.x{j})")

        # Final basis-encoded circuit
        self.qc = QuantumCircuit(input_reg, output_reg, name=label)
        # self.qc.h(self.x)
        # self.qc.barrier(label="All possible x")
        self.qc.compose(self.compute_circuit, inplace=True)
        # self.qc.barrier(label="Compute f(x)")

        return self.qc, self.n_vars, self.n_output

    def read_quantum_states(self, qc=None):
        if qc == None:
            qc = self.qc
        state = Statevector.from_instruction(qc)

        for i, amplitude in enumerate(state.data):
            if abs(amplitude) > 1e-2:
                basis = format(i, f'0{self.n_vars + self.n_output}b')

                fx_in_binary = basis[:self.n_output]
                fx = int(fx_in_binary, 2)
                x_in_binary = basis[self.n_output:]
                x = int(x_in_binary, 2)

                print(f"x = {x_in_binary}\t==>\tf(x) = {fx}")

    def circuit_analysis(self):
        print("\nCIRCUIT ANALYSIS")
        print("Total qubits                                    :", self.qc.num_qubits)
        print("Circuit width (quantum bits + classical bits)   :", self.qc.width())
        print("Circuit size (total number of operations/gates) :", self.qc.size())
        print("Circuit depth/layers                            :", self.qc.depth())

        print("\nOPERATION COUNT")
        print(self.qc.count_ops())