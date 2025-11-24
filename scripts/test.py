#!/usr/bin/env python

import os
import numpy as np

# If you haven't installed the package yet, this makes sure Python can find src/
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

from analog_ecc_mheight.generator import AnalogECCGenerator
from analog_ecc_mheight.simulated_annealing import simulated_annealing_search


def test_compute_m_height():
    """
    Basic sanity check: build a small [k=2, n=4] generator matrix [I|P]
    and make sure compute_m_height runs and returns a finite value.
    """
    gen = AnalogECCGenerator(
        input_dimension=2,    # k
        encoded_length=4,     # n
        error_correction=2,   # m
        num_retained=2,
        num_initial=2,
        num_iterations=1,
        iterations_per_run=2,
        mutation_scale=0.1,
        integer_range=2,
    )

    # Build a tiny [I | P] matrix by hand
    I = np.eye(2)
    P = np.array([[1, -1],
                  [0,  1]])
    G = np.hstack((I, P))

    print("Testing compute_m_height on:")
    print(G)

    h = gen.compute_m_height(G)
    print("Computed m-height:", h)

    if h == float("inf"):
        print("m-height is infinite (this matrix is ineligible).")
    else:
        print("compute_m_height ran successfully and returned a finite value.")


def test_ga_search():
    """
    Run a tiny GA search using generate_analog_ecc_matrices with very small params.
    Just checks that the loop runs and returns matrices.
    """
    gen = AnalogECCGenerator(
        input_dimension=2,
        encoded_length=4,
        error_correction=2,
        num_retained=2,
        num_initial=2,
        num_iterations=1,       # keep tiny so it’s fast
        iterations_per_run=2,   # also small
        mutation_scale=0.1,
        integer_range=2,
    )

    print("\nRunning GA search (generate_analog_ecc_matrices)...")
    best_mats = gen.generate_analog_ecc_matrices()
    print("Returned", len(best_mats), "matrices")
    for i, G in enumerate(best_mats):
        print(f"\nMatrix {i}:")
        print(G)
        print("m-height:", gen.compute_m_height(G))
    print("GA search completed without crashing.")


def test_simulated_annealing():
    """
    Run simulated annealing with very small settings to verify wiring.
    """
    gen = AnalogECCGenerator(
        input_dimension=2,
        encoded_length=4,
        error_correction=2,
        num_retained=2,
        num_initial=2,
        num_iterations=1,
        iterations_per_run=2,
        mutation_scale=0.1,
        integer_range=2,
    )

    print("\nRunning simulated annealing search...")
    best_G = simulated_annealing_search(
        gen,
        temperature=3.0,
        cooling_rate=0.9,
        min_temperature=0.5,
        save_interval=50,   # high so it probably won't trigger in this tiny run
    )

    print("Best matrix from SA:")
    print(best_G)
    print("m-height:", gen.compute_m_height(best_G))
    print("Simulated annealing completed without crashing.")


if __name__ == "__main__":
    print("=== TEST 1: compute_m_height ===")
    test_compute_m_height()

    print("\n=== TEST 2: GA search ===")
    test_ga_search()

    print("\n=== TEST 3: Simulated annealing ===")
    test_simulated_annealing()

    print("\nAll tests ran. Check above for any tracebacks/errors.")
