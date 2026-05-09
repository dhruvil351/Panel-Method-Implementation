# Panel Method Aerodynamic Solver

A high-fidelity Hess-Smith Panel Method solver written in Python, designed to simulate inviscid aerodynamic flows around 2D airfoils. It calculates highly accurate pressure distributions, aerodynamic centers, and moments, automatically comparing the results to Thin Airfoil Theory.

This project features a fully modular architecture and generates professional, presentation-ready academic plots dynamically.

## Features
* **Hess-Smith Panel Method**: Solves for potential flow using source and vortex panels with exact Kutta condition enforcement.
* **Empirical Stall Estimator**: Analyzes the inviscid adverse pressure gradient to predict physically realistic boundary layer separation limits.
* **Automated Convergence Studies**: Automatically evaluates circulation convergence for panel densities ranging from 10 to 100 panels.
* **Dynamic Plotting Engine**: Renders 6 distinct high-quality figures:
  * $C_L$ vs $\alpha$ Curve
  * Surface $C_p$ Distributions
  * Pitched Airfoil Geometry explicitly mapping AC and CP locations
  * Scaled $C_p$ Normal Vectors along the airfoil surface
* **Folder Organization**: Automatically routes output plots into parameter-specific directories.

## Installation
Ensure you have Python 3 installed along with the required scientific libraries:
```bash
pip install numpy scipy matplotlib
```

## Usage
The solver is built around a central execution script that can be configured directly from the command line.

### Basic Run (Default: $\alpha = 10^\circ$, 100 panels)
```bash
python3 main.py
```

### Custom Run
Specify your exact target Angle of Attack (AoA) and the number of panels per surface:
```bash
python3 main.py --alpha 15.0 --panels 150
```

### Output
All plots are beautifully saved to the `savedplots/` directory, cleanly separated by your exact runtime parameters to avoid overwriting files.

## Project Structure
* `main.py`: Central execution loop, CLI argument parsing, and output routing.
* `core.py`: Pure aerodynamic mathematics (Solver logic, Thin Airfoil Theory, Stall Estimation).
* `data_loader.py`: Airfoil geometry parsing and robust linear resampling algorithms.
* `plots.py`: Isolated Matplotlib visualization logic.
* `config.py`: Global parameters (styles, fonts, limits).

## License
MIT License
