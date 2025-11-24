# Analog ECC Generator & m-Height Search

This repository implements a complete system for generating analog error-correcting codes with improved **m-height**, using:

- LP-based m-height computation  
- Genetic Algorithm (GA) optimization  
- Simulated Annealing (SA) optimization  
- Checkpointing  
- Result extraction tools (pickles → text / CSV)

The system searches matrices of the form:

[ G = [I_k | P] ]

with the goal of minimizing the m-height.


## 🔧 Features

### ✔ LP-based m-height computation  
Implements full tuple enumeration (a, b, X, ψ) and linear programming.

### ✔ Genetic Algorithm search  
Mutation, crossover, and elitism to evolve better analog ECC matrices.

### ✔ Simulated Annealing  
Temperature-based search for local and global improvements.

### ✔ Checkpointing system  
Stores:
- generator parameters  
- matrices  
- RNG state  
- iteration numbers  

### ✔ Tools for exporting results  
Includes scripts to convert pickle outputs into readable `.txt` or `.csv`.


## Repository Structure

analog-ecc/
├── src/
│   └── analog_ecc_mheight/
│       ├── generator.py              # GA engine + LP solver
│       ├── simulated_annealing.py    # SA search
│       ├── checkpoint.py             # checkpoint IO
│       └── __init__.py
│
├── scripts/
│   ├── test_repo.py                  # sanity tests
│   ├── export_mheight_text.py        # text dump (matrix + m-height)
│   └── extract_mheights.py           # csv dump
│
├── generated_codes/                  # recommended storage for all outputs
│   ├── matrices.pkl
│   ├── m_heights.pkl
│   └── …
│
└── README.md


## Getting Started





### Test Everything
python scripts/test_repo.py


## 🔍 Genetic Algorithm Example

from analog_ecc_mheight.generator import AnalogECCGenerator

gen = AnalogECCGenerator(
    input_dimension=4,
    encoded_length=9,
    error_correction=4,
    num_retained=10,
    num_initial=10,
    num_iterations=20,
    iterations_per_run=100,
    mutation_scale=0.1,
    integer_range=4,
)

best_matrices = gen.generate_analog_ecc_matrices()
print(best_matrices[0])


## Simulated Annealing Example

from analog_ecc_mheight.generator import AnalogECCGenerator
from analog_ecc_mheight.simulated_annealing import simulated_annealing_search

gen = AnalogECCGenerator(...)

best_matrix = simulated_annealing_search(gen, temperature=10.0, cooling_rate=0.99)
print(best_matrix)


## Extracting Results From Pickle Files

### Text Dump
python scripts/export_mheight_text.py matrices.pkl m_heights.pkl

### CSV Export
python scripts/extract_mheights.py matrices.pkl m_heights.pkl


## Citation
Please cite:
A. Jiang — ICCAD 2024  
"Error Correction and Detection for Analog AI Computing in Edge Systems"


## Recommended Folder for Pickle Results
generated_codes/

Store results as:
generated_codes/
    n9_k4/
        matrices.pkl
        m_heights.pkl
        dump.txt


## License
MIT License.


## Contributing
Pull requests and issues welcome.
