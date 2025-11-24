# src/analog_ecc_mheight/simulated_annealing.py
import numpy as np
from typing import Optional

from .generator import AnalogECCGenerator


def simulated_annealing_search(
    gen: AnalogECCGenerator,
    given_matrix: Optional[np.ndarray] = None,
    temperature: float = 10.0,
    cooling_rate: float = 0.99,
    min_temperature: float = 0.01,
    save_interval: int = 1000,
    resume_checkpoint: Optional[str] = None,
    reuse: bool = False,
) -> np.ndarray:
    """
    Run simulated annealing using an AnalogECCGenerator instance
    to minimize m-height.

    This is refactored from AnalogECCGenerator.generate_matrix_using_simu,
    now as a standalone function.
    """
    # ----- initialize starting matrix -----
    if resume_checkpoint:
        current_matrix = gen.read_checkpoint_matrix(resume_checkpoint, reuse=reuse)
        gen.log_file.write(f"Resumed from checkpoint: {resume_checkpoint}\n")
        gen.log_file.flush()
        start_iteration = 0
    elif given_matrix is not None:
        if given_matrix.shape != (gen.input_dimension, gen.encoded_length):
            raise ValueError(
                f"Given matrix dimensions {given_matrix.shape} do not match "
                f"required dimensions ({gen.input_dimension}, {gen.encoded_length})"
            )
        current_matrix = given_matrix.copy()
        gen.log_file.write("Starting with provided matrix\n")
        gen.log_file.flush()
        start_iteration = 0
    else:
        I = np.eye(gen.input_dimension)
        P = gen.rng.integers(
            -gen.integer_range,
            gen.integer_range,
            size=(gen.input_dimension, gen.encoded_length - gen.input_dimension),
        )
        current_matrix = np.hstack((I, P))

        while gen.compute_m_height(current_matrix) == float("inf"):
            P = gen.rng.integers(
                -gen.integer_range,
                gen.integer_range,
                size=(gen.input_dimension, gen.encoded_length - gen.input_dimension),
            )
            current_matrix = np.hstack((I, P))

        gen.log_file.write("Starting with new random matrix\n")
        gen.log_file.flush()
        start_iteration = 0

    # ----- initial m-height -----
    current_height = gen.compute_m_height(current_matrix)
    best_matrix = current_matrix.copy()
    best_height = current_height

    gen.log_file.write(f"Initial m-height: {current_height}\n")
    gen.log_file.write(f"Initial matrix:\n{current_matrix}\n")
    gen.log_file.flush()

    # ----- SA loop -----
    iteration = start_iteration
    no_improvement_count = 0
    max_no_improvement = 1000

    while temperature > min_temperature and no_improvement_count < max_no_improvement:
        neighbor_matrix = current_matrix.copy()

        row = gen.rng.integers(0, gen.input_dimension)
        col = gen.rng.integers(gen.input_dimension, gen.encoded_length)

        delta = gen.rng.integers(-1, 2)
        neighbor_matrix[row, col] += delta

        try:
            neighbor_height = gen.compute_m_height(neighbor_matrix)
        except Exception as e:
            gen.log_file.write(f"Error computing m-height: {str(e)}\n")
            gen.log_file.flush()
            iteration += 1
            continue

        if neighbor_height < current_height:
            current_matrix = neighbor_matrix
            current_height = neighbor_height

            if current_height < best_height:
                best_matrix = current_matrix.copy()
                best_height = current_height
                no_improvement_count = 0

                gen.log_file.write(
                    f"Iteration {iteration}: New best m-height: {best_height}\n"
                )
                gen.log_file.flush()
            else:
                no_improvement_count += 1
        else:
            delta_height = neighbor_height - current_height
            acceptance_probability = np.exp(-delta_height / temperature)

            if gen.rng.random() < acceptance_probability:
                current_matrix = neighbor_matrix
                current_height = neighbor_height
                no_improvement_count += 1
            else:
                no_improvement_count += 1

        if iteration % 100 == 0:
            temperature *= cooling_rate

        if iteration % save_interval == 0 and iteration > 0:
            gen._save_matrix_checkpoint(best_matrix, iteration)
            gen.log_file.write(
                f"Checkpoint saved at iteration {iteration}\n"
            )
            gen.log_file.flush()

        if iteration % 100 == 0:
            print(
                f"Iteration {iteration}: Current m-height: {current_height}, "
                f"Best: {best_height}, Temp: {temperature:.4f}"
            )
            gen.log_file.write(
                f"Iteration {iteration}: Current m-height: {current_height}, "
                f"Best: {best_height}, Temp: {temperature:.4f}\n"
            )
            gen.log_file.flush()

        iteration += 1

    # final checkpoint
    gen._save_matrix_checkpoint(best_matrix, iteration, prefix="final_")
    gen.log_file.write(
        f"Simulated annealing completed after {iteration} iterations\n"
    )
    gen.log_file.write(f"Final best m-height: {best_height}\n")
    gen.log_file.write(f"Final best matrix:\n{best_matrix}\n")
    gen.log_file.flush()

    return best_matrix
