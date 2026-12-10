# electrostatic-solvers

This project solves Laplace’s equation for electrostatic potential on 2D and 3D grids and compares the convergence and runtime of various solvers:

1. Jacobi
2. Gauss-Seidel
3. Red-Black Gauss-Seidel
4. Parallel Jacobi
5. Parallel Red-Black Gauss-Seidel

## Run

From the project directory, run these commands with Python 3.14:

```sh
python -m pip install -r requirements.txt
python main.py
```

The experiments save plots in `results/`.
