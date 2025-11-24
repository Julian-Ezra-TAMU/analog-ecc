
import os
import numpy as np

# If you haven't installed the package yet, this makes sure Python can find src/
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

from analog_ecc_mheight import AnalogECCGenerator, simulated_annealing_search
from analog_ecc_mheight.generator import AnalogECCGenerator

gen = AnalogECCGenerator(
    input_dimension=4,
    encoded_length=9,
    error_correction=4,
    num_retained=10,
    num_initial=10,
    num_iterations=5,
    iterations_per_run=1000,
    mutation_scale=0.1,
    integer_range=4,
)

best_G = simulated_annealing_search(gen, temperature=10.0, cooling_rate=0.98)
print("Best m-height:", gen.compute_m_height(best_G))
print(best_G)

