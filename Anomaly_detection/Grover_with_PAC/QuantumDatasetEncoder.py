
import numpy as np
import pandas as pd
import math

from qiskit import QuantumCircuit, QuantumRegister
from qiskit.quantum_info import Statevector


class QuantumDatasetEncoder:
    def encode(self, df, feature_bits):
        # Separate features and labels
        X = df.drop(columns=["isFraud"])
        y = df["isFraud"].to_numpy()

        feature_names = X.columns.tolist()
        dataset = X.to_numpy(dtype=int)

        # Calculate required qubits
        N_I, N_D = dataset.shape

        n_index_q = max(1, math.ceil(math.log2(N_I)))

        total_feature_q = sum(
            feature_bits[name] for name in feature_names
        )

        total_qubits = n_index_q + total_feature_q

        # Create Index register
        I = QuantumRegister(n_index_q, "Index")

        # Create individual feature registers
        feature_registers = {
            name: QuantumRegister(feature_bits[name], name)
            for name in feature_names
        }

        # Circuit order: Feature_n ... Feature_1 Index
        qc = QuantumCircuit(
            *[feature_registers[name] for name in feature_names[::-1]],
            I
        )

        print("Index qubits:", n_index_q)
        print("Feature qubits:", total_feature_q)
        print("Total qubits:", total_qubits)

        # Prepare target state
        target = np.zeros(2**total_qubits, dtype=complex)

        amplitude = 1 / np.sqrt(N_I)

        # Calculate bit positions of each feature
        feature_shifts = {}

        shift = n_index_q

        for name in feature_names:
            feature_shifts[name] = shift
            shift += feature_bits[name]

        # Encode each complete row
        for i in range(N_I):

            index = i  # Row index in least significant qubits

            for j, name in enumerate(feature_names):

                value = dataset[i, j]

                bits = feature_bits[name]

                # Validate feature value
                if value < 0 or value >= 2**bits:
                    raise ValueError(
                        f"{name} value {value} cannot fit "
                        f"in {bits} qubits"
                    )

                # Encode feature value
                index |= value << feature_shifts[name]

            target[index] = amplitude

        # Initialize quantum circuit
        qc.initialize(target, qc.qubits)

        return qc, Statevector(target), feature_names, y
