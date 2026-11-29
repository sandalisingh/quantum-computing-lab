import math
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, state_fidelity

class ApproximateCircuit():

    def __init__(self):
        self.rng = np.random.default_rng()

    def approximate(self, qc, depth=3, epochs=300, learning_rate=0.1):
        # Get the state prepared by the original circuit
        target_state = Statevector.from_instruction(qc)

        # Train a PQC to approximate the target state
        parameters, approx_qc, fidelity = self.train_circuit(target_state, depth, epochs, learning_rate)

        print("\n> Circuit approximation completed")
        print("Original circuit depth:", qc.depth())
        print("Approximate circuit depth:", approx_qc.depth())
        print("Original circuit size:", qc.size())
        print("Approximate circuit size:", approx_qc.size())
        print("Approximation fidelity:", fidelity)

        return approx_qc

    def fidelity_cost_function(self, parameters, target_amplitudes, depth, n_qubits):
        qc = self.pqc(parameters, depth, n_qubits)
        state = Statevector.from_instruction(qc)
        target_state = Statevector(target_amplitudes)
        fidelity = state_fidelity(state, target_state)
        
        return (1-fidelity), fidelity
 
    def parameter_shift_gradient(self, parameters, objective):
        """
        Calculate the MMD loss gradient using the parameter-shift rule:
        grad = (L(theta + pi/2) - L(theta - pi/2)) / 2
        """
        grad = np.zeros_like(parameters)
        shift = np.pi / 2

        for i in range(len(parameters)):    # O(depth * n_qubits)
            plus = parameters.copy()
            minus = parameters.copy()
            plus[i] += shift
            minus[i] -= shift

            # Evaluate the full cost function L at the shifted parameters
            # (Note: cost_function returns tuple: (L, fidelity))
            L_plus, _ = objective(plus)
            L_minus, _ = objective(minus)

            # Apply the parameter-shift rule formula
            grad[i] = (L_plus - L_minus) / 2

        return grad

    def adam_optimizer(self, objective, initial_parameters, epochs, learning_rate=0.005):
        print("\n> Using adam optimization....")

        parameters = initial_parameters.copy()
        m = np.zeros_like(parameters) # creates an array of zeros with the same shape as parameters
        v = np.zeros_like(parameters)
        beta1, beta2 = 0.9, 0.999
        epsilon = 1e-8
        loss_history = []
        fidelity_history = []
        best_parameters = initial_parameters.copy()

        best_fidelity = -float("inf")
        patience = 10 # number of epochs to wait for improvement before stopping
        min_delta = 1e-6 # minimum change in the loss to qualify as an improvement
        wait = 0

        for epoch in range(1, epochs + 1):
            gradient = self.parameter_shift_gradient(parameters, objective)

            m = (beta1 * m) + ((1 - beta1) * gradient)
            v = (beta2 * v) + ((1 - beta2) * (gradient**2))

            m_hat = m / (1 - beta1**epoch)
            v_hat = v / (1 - beta2**epoch)

            # lr = learning_rate if epoch <= 100 else learning_rate/10
            parameters -= learning_rate * m_hat / (np.sqrt(v_hat) + epsilon)

            loss, fidelity = objective(parameters)
            loss_history.append(loss)
            fidelity_history.append(fidelity)

            # print(f"Gradient ({gradient.shape}) = ", gradient)
            print(f"Epoch {epoch} - Loss {loss} - Fidelity {fidelity}")

            if fidelity > best_fidelity + min_delta:
                best_fidelity = fidelity
                best_parameters = parameters.copy()
                wait = 0
            else:
                wait += 1

            # early stopping if the loss does not improve for a certain number of epochs

            # if wait >= patience:
            #     print(f"Early stopping at epoch {epoch}")
            #     break

        epochs = range(1, len(loss_history) + 1)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        # Subplot 1: MMD Loss
        ax1.plot(epochs, loss_history, color='tab:blue')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('MMD Loss')
        ax1.set_title('MMD Loss')
        ax1.grid(True)

        # Subplot 2: Fidelity Loss
        ax2.plot(epochs, fidelity_history, color='tab:orange')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Fidelity Loss')
        ax2.set_title('Fidelity')
        ax2.grid(True)

        plt.tight_layout()
        plt.show()

        return best_parameters, best_fidelity
    
    def pqc(self, parameters, depth, n_qubits):
        expected_params = depth * n_qubits

        if len(parameters) != expected_params:
            raise ValueError(f"Expected {expected_params} parameters, but received {len(parameters)}. depth={depth}, n_qubits={n_qubits}")

        qc = QuantumCircuit(n_qubits)

        for d in range(depth):

            # Rotation layer
            for q in range(n_qubits):
                qc.ry(parameters[d * n_qubits + q], q)

            # Entangling layer only between rotation layers
            if d < depth - 1:

                # Even-indexed pairs
                for q in range(0, n_qubits - 1, 2):
                    qc.cx(q, q + 1)

                # Odd-indexed pairs
                for q in range(1, n_qubits - 1, 2):
                    qc.cx(q, q + 1)

        return qc

    def train_circuit(self, target_amplitudes, depth, epochs, learning_rate=0.1):
        """Train a parameterized circuit to approximate a target state."""
        print("\n> Starting training....")

        if isinstance(target_amplitudes, Statevector):
            target_amplitudes = target_amplitudes.data
        target_amplitudes = np.asarray(target_amplitudes, dtype=complex).real

        n_qubits = int(round(math.log2(len(target_amplitudes))))

        num_parameters = depth * n_qubits
        initial_parameters = self.rng.uniform(-np.pi, np.pi, num_parameters)
        print(f"\nNumber of parameters = {num_parameters}")

        def objective(parameters):
            loss, fidelity = self.fidelity_cost_function(
                parameters, target_amplitudes, depth, n_qubits
            )
            return loss, fidelity
                
        
        trained_parameters, best_fidelity = self.adam_optimizer(
            objective, initial_parameters, epochs, learning_rate
        )

        trained_circuit = self.pqc(trained_parameters, depth, n_qubits)
        
        print(f"\n> Training finished.")
        print(f"Number of qubits: {n_qubits}")
        print(f"Circuit depth (layers): {depth}")
        print(f"Number of parameters: {num_parameters}")
        print(f"Best fidelity achieved: {best_fidelity:.8f}")

        return trained_parameters, trained_circuit, best_fidelity