# src/analog_ecc_mheight/generator.py
import numpy as np
import itertools
import time
import os
from datetime import datetime
import typing
from scipy.optimize import linprog

from .checkpoint import CheckpointManager


class AnalogECCGenerator:
    """
    Class for generating optimal generator matrices for analog error correction codes.

    This implementation uses a genetic algorithm approach to find matrices with minimal "m-height",
    which corresponds to better error correction capabilities.
    """

    def __init__(
        self,
        input_dimension: int,
        encoded_length: int,
        error_correction: int,
        num_retained: int,
        num_initial: int,
        num_iterations: int,
        iterations_per_run: int,
        mutation_scale: float,
        integer_range: int,
    ):
        # Store parameters
        self.input_dimension = input_dimension    # k
        self.encoded_length = encoded_length      # n
        self.error_correction = error_correction  # m
        self.num_retained = num_retained          # N
        self.num_initial = num_initial            # Nc
        self.num_iterations = num_iterations      # Np
        self.iterations_per_run = iterations_per_run  # Nt
        self.mutation_scale = mutation_scale      # delta
        self.integer_range = integer_range        # d

        # RNG
        self.rng = np.random.default_rng()

        # Checkpoint manager
        self.checkpoint_manager = CheckpointManager()

        # Logging
        self._setup_logging()

    def _setup_logging(self):
        os.makedirs("logs", exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_filename = (
            f"logs/ecc_generator_{self.input_dimension}_"
            f"{self.encoded_length}_{self.error_correction}_{ts}.log"
        )
        self.log_file = open(log_filename, "a")
        self.log_file.write("=== ECC Generator initialized with parameters ===\n")
        self.log_file.write(
            f"input_dimension={self.input_dimension}, "
            f"encoded_length={self.encoded_length}, "
            f"error_correction={self.error_correction}, "
            f"num_retained={self.num_retained}, "
            f"num_initial={self.num_initial}, "
            f"num_iterations={self.num_iterations}, "
            f"iterations_per_run={self.iterations_per_run}, "
            f"mutation_scale={self.mutation_scale}, "
            f"integer_range={self.integer_range}\n"
        )
        self.log_file.write("=" * 50 + "\n")
        self.log_file.flush()

    def __del__(self):
        if hasattr(self, "log_file"):
            self.log_file.close()

    # ---------- Initial matrices ----------

    def generate_initial_matrices(self) -> list:
        matrices = []
        i = 0

        while True:
            I = np.eye(self.input_dimension)
            P = self.rng.integers(
                -self.integer_range,
                self.integer_range,
                size=(self.input_dimension, self.encoded_length - self.input_dimension),
            )
            generator_matrix = np.hstack((I, P))

            if self.compute_m_height(generator_matrix) == float("inf"):
                print(i, "ineligible candidate...")
                time.sleep(5)
                continue

            matrices.append(generator_matrix)
            i += 1
            print(i, "eligible")

            if i == self.num_initial - 1:
                break

        print("All candidates are eligible")
        return matrices

    # ---------- Tuple / LP helpers ----------

    def generate_quasi_sorted_permutation(self):
        for a in range(self.encoded_length):
            for b in range(self.encoded_length):
                if a == b:
                    continue

                remaining = [j for j in range(self.encoded_length) if j not in {a, b}]

                for X in itertools.combinations(
                    remaining, self.error_correction - 1
                ):
                    for psi in itertools.product(
                        [-1, 1], repeat=self.error_correction
                    ):
                        yield a, b, X, psi

    def tau_inverse_fn(self, a, b, X):
        X_sorted = sorted(X)
        Y = sorted(set(range(self.encoded_length)) - {a, b} - set(X))
        tau = [a] + list(X_sorted) + [b] + Y
        return {j: idx for idx, j in enumerate(tau)}

    def _setup_lp_constraints(self, generator_matrix, a, b, X, psi, tau_inverse):
        constraints = []

        # Objective (minimize in linprog, so negative sign)
        c = [-psi[0] * generator_matrix[i, a] for i in range(self.input_dimension)]

        # X-related constraints
        for j in X:
            s_j = psi[tau_inverse[j]]

            constraints.append(
                [
                    s_j * generator_matrix[i, j] - psi[0] * generator_matrix[i, a]
                    for i in range(self.input_dimension)
                ]
            )
            constraints.append(
                [-s_j * generator_matrix[i, j] for i in range(self.input_dimension)]
            )

        # Y-related constraints
        Y = set(range(self.encoded_length)) - {a, b} - set(X)
        for j in Y:
            constraints.append(
                [generator_matrix[i, j] for i in range(self.input_dimension)]
            )
            constraints.append(
                [-generator_matrix[i, j] for i in range(self.input_dimension)]
            )

        b_ub = [0] * (2 * len(X)) + [1] * (2 * len(Y))

        A_eq = [[generator_matrix[i, b] for i in range(self.input_dimension)]]
        b_eq = [1]

        return c, constraints, b_ub, A_eq, b_eq

    def _solve_single_lp(self, generator_matrix, a, b, X, psi, tau_inverse):
        c, A_ub, b_ub, A_eq, b_eq = self._setup_lp_constraints(
            generator_matrix, a, b, X, psi, tau_inverse
        )

        result = linprog(
            c=c,
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=(None, None),
            method="highs",
        )

        if result.success:
            return -result.fun
        elif result.status == 2:  # infeasible
            return 0
        elif result.status in (3, 4):  # unbounded
            return float("inf")
        else:
            raise RuntimeError(f"Unexpected LP status: {result.status}")

    def compute_m_height(self, generator_matrix):
        max_height = 0
        tuple_generator = self.generate_quasi_sorted_permutation()

        for a, b, X, psi in tuple_generator:
            tau_inverse = self.tau_inverse_fn(a, b, X)
            result = self._solve_single_lp(
                generator_matrix, a, b, X, psi, tau_inverse
            )

            if result == float("inf"):
                print("M height is infinite .. skipping matrix")
                return float("inf")

            max_height = max(max_height, result)

        self.log_file.write(f"Max height for G: {max_height}\n")
        self.log_file.write(f"Generator matrix:\n{generator_matrix}\n")
        self.log_file.flush()

        print(f" m-height: {max_height}")
        print(generator_matrix)

        return max_height

    # ---------- GA helpers ----------

    def perturb_matrix(self, generator_matrix: np.ndarray) -> np.ndarray:
        new_matrix = generator_matrix.copy()
        P_perturbation = self.rng.integers(
            -1,
            2,
            size=(self.input_dimension, self.encoded_length - self.input_dimension),
        )
        new_matrix[:, self.input_dimension:] += P_perturbation
        return new_matrix

    def select_best_matrices(self, matrices: list) -> list:
        return sorted(matrices, key=self.compute_m_height)[: self.num_retained]

    # ---------- GA main loop ----------

    def generate_analog_ecc_matrices(
        self,
        resume_checkpoint: str = None,
        save_interval: int = 50,
    ) -> typing.List[np.ndarray]:
        m_height_cache = {}

        def get_m_height(generator_matrix):
            matrix_tuple = tuple(map(tuple, generator_matrix))
            if matrix_tuple not in m_height_cache:
                m_height_cache[matrix_tuple] = self.compute_m_height(generator_matrix)
            return m_height_cache[matrix_tuple]

        if resume_checkpoint:
            checkpoint = self.checkpoint_manager.load_checkpoint(resume_checkpoint)
            params = checkpoint["generator_params"]
            self.__init__(
                params["input_dimension"],
                params["encoded_length"],
                params["error_correction"],
                params["num_retained"],
                params["num_initial"],
                5,
                params["iterations_per_run"],
                0.1,
                params.get("integer_range", self.integer_range),
            )
            self.rng.bit_generator.state = checkpoint["rng_state"]
            matrices = checkpoint["matrices"]
            start_iteration = checkpoint["iteration"]
        else:
            matrices = self.generate_initial_matrices()
            start_iteration = 0

        matrices = sorted(matrices, key=get_m_height)[: self.num_retained]

        no_improvement_count = 0
        best_m_height = float("inf")

        for iteration in range(start_iteration, self.num_iterations):
            new_matrices = []

            for _ in range(self.iterations_per_run):
                # Mutation
                G = self.rng.choice(matrices)
                P = self.rng.integers(
                    -2,
                    3,
                    size=(
                        self.input_dimension,
                        self.encoded_length - self.input_dimension,
                    ),
                )
                sigma = self.mutation_scale

                G_new = G.copy()
                G_new[:, self.input_dimension:] = (
                    G[:, self.input_dimension:] + np.round(sigma * P)
                )

                m_height_G = get_m_height(G)
                m_height_G_new = get_m_height(G_new)

                while m_height_G_new < m_height_G:
                    new_matrices.append(G_new)
                    G = G_new
                    sigma *= 2
                    G_new = G.copy()
                    G_new[:, self.input_dimension:] = (
                        G[:, self.input_dimension:] + np.round(sigma * P)
                    )
                    m_height_G = m_height_G_new
                    m_height_G_new = get_m_height(G_new)

                # Crossover
                G1, G2 = self.rng.choice(matrices, size=2, replace=False)
                G3 = G1.copy()

                for j in range(self.input_dimension, self.encoded_length):
                    if self.rng.random() < 0.5:
                        G3[:, j] = G1[:, j]
                    else:
                        G3[:, j] = G2[:, j]

                m_height_G3 = get_m_height(G3)
                m_height_G1 = get_m_height(G1)
                m_height_G2 = get_m_height(G2)

                if m_height_G3 < min(m_height_G1, m_height_G2):
                    new_matrices.append(G3)

            matrices.extend(new_matrices)
            matrices = self.select_best_matrices(matrices)

            current_best = get_m_height(matrices[0])

            if current_best < best_m_height:
                best_m_height = current_best
                no_improvement_count = 0
            else:
                no_improvement_count += 1

            print(f"Iteration {iteration} ... Best m-height: {current_best}")
            self.log_file.write(
                f"Iteration {iteration} ... Best m-height: {current_best}\n"
            )
            self.log_file.flush()

            if no_improvement_count > self.iterations_per_run:
                break

        checkpoint_params = {
            "input_dimension": self.input_dimension,
            "encoded_length": self.encoded_length,
            "error_correction": self.error_correction,
            "num_retained": self.num_retained,
            "num_initial": self.num_initial,
            "num_iterations": self.num_iterations,
            "iterations_per_run": self.iterations_per_run,
            "mutation_scale": self.mutation_scale,
            "integer_range": self.integer_range,
        }

        self.checkpoint_manager.save_checkpoint(
            generator_params=checkpoint_params,
            S=matrices[: self.num_retained],
            iteration=iteration,
            rng_state=self.rng.bit_generator.state,
            prefix=f"last__{self.encoded_length}_{self.input_dimension}_{self.error_correction}_",
        )

        return matrices[: self.num_retained]

    # ---------- helpers used by SA ----------

    def read_checkpoint_matrix(self, checkpoint_path, reuse=False):
        checkpoint_data = self.checkpoint_manager.load_checkpoint(checkpoint_path)

        if reuse:
            return (
                checkpoint_data["matrices"][0]
                if isinstance(checkpoint_data["matrices"], list)
                else checkpoint_data["matrices"]
            )
        else:
            matrix = (
                checkpoint_data["matrices"][0]
                if isinstance(checkpoint_data["matrices"], list)
                else checkpoint_data["matrices"]
            )
            perturbed = matrix.copy()
            perturbed[:, self.input_dimension:] += self.rng.integers(
                -1,
                2,
                size=(
                    self.input_dimension,
                    self.encoded_length - self.input_dimension,
                ),
            ) * 0.1
            perturbed[:, self.input_dimension:] = np.round(
                perturbed[:, self.input_dimension:]
            )

            return perturbed

    def _save_matrix_checkpoint(self, matrix, iteration, prefix=""):
        checkpoint_params = {
            "input_dimension": self.input_dimension,
            "encoded_length": self.encoded_length,
            "error_correction": self.error_correction,
            "num_retained": self.num_retained,
            "num_initial": self.num_initial,
            "num_iterations": self.num_iterations,
            "iterations_per_run": self.iterations_per_run,
            "mutation_scale": self.mutation_scale,
            "integer_range": self.integer_range,
        }

        self.checkpoint_manager.save_checkpoint(
            generator_params=checkpoint_params,
            S=matrix,
            iteration=iteration,
            rng_state=self.rng.bit_generator.state,
            prefix=f"{prefix}matrix_{self.encoded_length}_{self.input_dimension}_{self.error_correction}_",
        )
