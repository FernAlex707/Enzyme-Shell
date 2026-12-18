# Detailed Roadmap: Protein-Immobilized Enzymes in a Batch Reactor

**Course:** CHME 5137 — Computational Modeling  
**Authors:** Alex Fernandez, Kamal Kamal, and Dileep Reddy  
**Institution:** Northeastern University  
**Semester:** Fall 2026

The project overview, installation instructions, and summary of results are provided in the [README](README.md). This document describes the development of the computational model, from the initial research objectives to the final implementation.

The project investigates the performance of alcohol dehydrogenase (AdhD) encapsulated within bacteriophage P22 protein shells. The computational model accounts for reversible enzyme kinetics, shell permeability, external mass transfer, temperature dependence, thermal deactivation, and enzyme recovery across repeated batch cycles.

---

## Table of Contents

- [Research Questions](#research-questions)
- [Scope and Assumptions](#scope-and-assumptions)
- [Model Development](#model-development)
- [Numerical Methods](#numerical-methods)
- [Model Parameters](#model-parameters)
- [Shell Design](#shell-design)
- [Simulation Studies](#simulation-studies)
- [Sensitivity Analysis](#sensitivity-analysis)
- [Model Verification](#model-verification)
- [Project Milestones](#project-milestones)
- [Report and Presentation](#report-and-presentation)
- [Limitations](#limitations)
- [Future Work](#future-work)
- [Requirements](#requirements)
- [Repository Structure](#repository-structure)
- [Use of Artificial Intelligence](#use-of-artificial-intelligence)

---

## Research Questions

The project was developed to address the following research questions:

1. How do pore size, pore number, and protein shell geometry influence mass transfer and enzyme performance?
2. How does encapsulation affect enzyme performance during individual and repeated batch cycles?
3. Can improvements in thermal stability and enzyme recovery compensate for reductions in intrinsic catalytic activity?
4. Under what operating conditions does encapsulation become more beneficial than the use of free enzymes?
5. Which kinetic, operating, and geometric parameters have the greatest influence on the performance of the enzyme-shell system?

---

## Scope and Assumptions

### Selected System

| Item | Description |
|---|---|
| Enzyme | Alcohol dehydrogenase (AdhD) |
| Organism | *Pyrococcus furiosus* |
| Protein shell | Bacteriophage P22 capsid |
| Reaction | Reversible oxidation of ethanol |
| Cofactor | NAD⁺ |
| Reactor | Isothermal stirred batch reactor |
| Reactor volume | 1 L |
| Baseline temperature | 50 °C |
| Baseline pH | 8.8 |
| Initial ethanol concentration | 10 mM |
| Initial NAD⁺ concentration | 10 mM |
| Baseline batch duration | 34 hours |
| Number of batch cycles | 10 |

### Model Assumptions

- The bulk reaction mixture is perfectly mixed.
- Temperature and pH remain constant throughout each individual simulation.
- Both reactor systems contain the same initial quantity of enzyme.
- The protein shells are modeled as spherical structures with uniformly sized pores.
- The shell interior is treated as well mixed and quasi-steady.
- Molecular transport occurs through diffusion and external film mass transfer.
- Thermal deactivation follows first-order kinetics.
- Enzyme recovery is represented by a constant retention fraction per wash.
- Fresh substrate and cofactor are introduced at the beginning of each batch.
- P22 capsid geometry remains unchanged within the modeled operating temperature range.
- Cofactor regeneration, pore blockage, and downstream separation costs are excluded.

---

## Model Development

The computational model was developed in stages, beginning with the free-enzyme system and subsequently incorporating the additional physical processes associated with enzyme encapsulation.

### Step 1: Free-Enzyme Kinetics

- Establish the stoichiometry of ethanol oxidation.
- Account for both the forward and reverse reactions.
- Develop a Haldane-consistent reversible two-substrate rate law.
- Incorporate Michaelis constants for ethanol, NAD⁺, acetaldehyde, and NADH.
- Determine the equilibrium conversion at the specified pH.

The reaction investigated is:

**Ethanol + NAD⁺ ⇌ Acetaldehyde + NADH + H⁺**

Unlike a conventional single-substrate Michaelis–Menten model, the implemented rate law accounts for both reactants and products, allowing the reaction to approach its thermodynamic equilibrium.

### Step 2: Protein Shell Geometry

Represent the P22 capsid using the following geometric parameters:

- Outer shell radius
- Shell wall thickness
- Pore radius
- Number of pores
- Number of encapsulated enzymes
- Shell surface area
- Internal volume
- Pore open-area fraction
- Internal molecular crowding

These parameters establish the physical constraints of the encapsulated enzyme system.

### Step 3: Molecular Transport

Account for molecular transport through the pores of the protein shell using the Renkin hindrance equation.

The pore open-area fraction is calculated as:

$$
\varepsilon = \frac{N_p r_p^2}{4R^2}
$$

The ratio between molecular radius and pore radius is:

$$
\lambda_i = \frac{a_i}{r_p}
$$

The transport model considers the molecular size and diffusivity of each reaction species, together with pore geometry and tortuosity.

### Step 4: External Mass Transfer

Incorporate the resistance to molecular transport between the bulk reaction mixture and the outer surface of the protein shell.

The overall permeability is determined by combining the resistance of the shell wall and the external fluid film:

$$
P_i =
\left[
\frac{\tau L}{D_i\varepsilon\Phi(\lambda_i)}
+
\frac{1}{k_L}
\right]^{-1}
$$

A Ranz–Marshall-type Sherwood correlation is used to estimate the external mass transfer coefficient.

### Step 5: Encapsulated-Enzyme Kinetics

Account for changes in enzyme kinetics following encapsulation.

Two kinetic ratios are introduced:

- Turnover number ratio, $\rho_k$
- Michaelis constant ratio, $\rho_K$

The baseline values are:

| Parameter | Value |
|---|---:|
| Turnover number ratio | 0.126 |
| Michaelis constant ratio | 0.197 |

These values originate from experimental studies of acetoin reduction using P22-encapsulated AdhD. Their application to ethanol oxidation is treated as a modeling assumption.

An additional scenario considers unchanged intrinsic kinetics, with both ratios equal to 1.

### Step 6: Temperature Dependence

Incorporate the effects of temperature on catalytic activity and thermal deactivation.

- Apply the Arrhenius equation to the turnover number.
- Model temperature-dependent thermal deactivation.
- Use the reported enzyme half-life at 100 °C as a reference.
- Introduce a thermal stability enhancement factor for the encapsulated enzyme.

Thermal deactivation follows:

$$
\frac{dE}{dt}=-k_d(T)E
$$

For the encapsulated enzyme:

$$
k_{d,\mathrm{enc}}=\frac{k_d}{\Gamma}
$$

The stability enhancement factor, $\Gamma$, is varied to determine the improvement in thermal stability required for encapsulation to become beneficial.

### Step 7: Repeated Batch Operation

Extend the model from an individual batch to ten consecutive batch cycles.

Each cycle consists of:

1. Introduction of fresh ethanol and NAD⁺.
2. Operation of the reactor for the specified batch duration.
3. Thermal deactivation of the enzyme during operation.
4. Recovery and washing of the remaining enzyme.
5. Reuse of the recovered enzyme in the subsequent batch.

The fraction of active enzyme available at the beginning of cycle $i$ is:

$$
a_i=f_r^{i-1}\exp[-k_dt_b(i-1)]
$$

The baseline illustrative scenario assumes:

- 80% recovery of free enzyme per wash.
- 100% recovery of encapsulated enzyme per wash.
- A tenfold reduction in the thermal deactivation rate constant of the encapsulated enzyme.

These values are assumptions rather than experimentally established properties of the selected enzyme-shell system.

---

## Numerical Methods

### Primary Computational Model

The primary model uses a reaction-extent formulation to simulate the reversible batch reaction.

- Separate the time-dependent enzyme activity from the concentration-dependent reaction rate.
- Transform the reaction extent to improve numerical resolution near equilibrium.
- Apply trapezoidal numerical integration.
- Generate an interpolation table for each parameter set.
- Use the interpolation table to calculate conversion throughout all ten batch cycles.
- Solve the encapsulated-enzyme transport equations using a fixed-point formulation and bisection.

This approach reduces the computational cost associated with repeated simulations and global sensitivity analysis.

### Independent Numerical Solver

An independent numerical implementation is used to verify the primary model.

- Direct integration using `scipy.integrate.solve_ivp`.
- LSODA integration method.
- Brent's method for the shell transport calculation.
- Comparison of predicted conversions from both numerical approaches.

### Radial Finite-Volume Model

A radial finite-volume model is also implemented to investigate concentration gradients within the shell interior.

The numerical effectiveness factor is compared against the analytical Thiele solution for a spherical geometry.

The small Thiele modulus obtained under the selected operating conditions supports the use of a well-mixed lumen in the primary computational model.

---

## Model Parameters

Parameters are classified according to their origin.

| Classification | Description |
|---|---|
| Literature | Values obtained directly from published literature |
| Derived | Values calculated using published experimental data |
| Assumed | Values selected where relevant experimental data are unavailable |
| Design | Values determined through the shell geometry evaluation |
| Operating | Reactor conditions selected for the simulations |

Particular attention is given to the following parameters:

- Turnover number
- Michaelis constants
- Equilibrium constant
- Activation energy
- Thermal deactivation activation energy
- Enzyme half-life
- Molecular diffusivities
- Shell geometry
- Enzyme recovery fractions
- Thermal stability enhancement factor

The complete parameter tables, sources, and sensitivity ranges are provided in the final report.

Parameters that have not been experimentally established are investigated through sensitivity analysis and break-even calculations.

---

## Shell Design

Candidate protein shell geometries are evaluated using four design constraints.

| Constraint | Purpose |
|---|---|
| Steric retention | Prevent the encapsulated enzyme from escaping through the pores |
| Open-area fraction | Limit the fraction of shell surface occupied by pores |
| Molecular crowding | Maintain sufficient internal volume |
| Transport effectiveness | Maintain an effectiveness factor of at least 0.99 |

A total of 176 candidate geometries are evaluated, of which 156 satisfy the imposed constraints.

### Selected Shell Geometry

| Parameter | Selected Value |
|---|---:|
| Outer shell radius | 29 nm |
| Shell wall thickness | 4 nm |
| Pore radius | 0.95 nm |
| Number of pores | 60 |
| Enzymes per shell | 204 |
| Open-area fraction | Approximately 1.6% |
| Internal crowding fraction | Approximately 35.3% |
| Transport effectiveness factor | Approximately 0.9995 |

The selected design satisfies all four imposed constraints while maintaining negligible predicted mass transfer limitations.

---

## Simulation Studies

### Study 1: First-Cycle Performance

Compare free and encapsulated AdhD during the first reaction cycle.

Evaluate:

- Reaction rate
- Ethanol conversion
- Approach to equilibrium
- Effect of altered intrinsic kinetic properties

### Study 2: Repeated Batch Performance

Compare the performance of both enzyme systems across ten consecutive batch cycles.

Evaluate:

- Conversion per cycle
- Remaining enzyme activity
- Mean conversion advantage
- Total turnover number (TTN)
- Operational half-life

### Study 3: Temperature Dependence

Investigate the influence of operating temperature on:

- Catalytic activity
- Thermal deactivation
- Conversion
- Cumulative productivity
- Relative performance of free and encapsulated enzymes

### Study 4: Break-Even Analysis

Determine the conditions at which the encapsulated enzyme matches the cumulative performance of the free enzyme.

Investigate:

- Thermal stability enhancement factor
- Free-enzyme recovery fraction
- Encapsulated-enzyme recovery fraction
- Turnover number ratio
- Shell permeability
- Combined thermal stability and recovery advantages

### Summary of Results

| Result | Finding |
|---|---|
| Equilibrium conversion at baseline pH | Approximately 7.36% |
| Transport effectiveness | Greater than 0.999 |
| Encapsulated-enzyme TTN advantage at 50 °C | Approximately 38% under the illustrative baseline assumptions |
| Free-enzyme TTN advantage without encapsulation benefits | Approximately 56% |
| Influence of shell geometry | Negligible within the investigated parameter ranges |

The results indicate that the primary trade-off is between the reduction in intrinsic catalytic activity and the potential improvements in thermal stability and enzyme recovery.

---

## Sensitivity Analysis

Both local and global sensitivity analyses are performed.

### One-at-a-Time Sensitivity Analysis

Individual parameters are varied while all remaining parameters are maintained at their nominal values.

Tornado plots are used to display the influence of each parameter on the selected performance metrics.

### Sobol Sensitivity Analysis

First-order and total-order Sobol indices are calculated to evaluate individual parameter contributions and interactions.

Two parameter sets are considered:

| Parameter Set | Number of Parameters | Description |
|---|---:|---|
| Set A | 13 | Literature-bounded and operating parameters |
| Set B | 22 | Set A with additional uncertain and assumed parameters |

The sensitivity analysis uses:

- Scrambled Sobol sampling
- A base sample size of 1,024 per parameter set
- First-order sensitivity indices
- Total-order sensitivity indices
- Bootstrap 95% confidence intervals

A combined total of 39,936 model evaluations is performed for the Sobol analyses.

The results are used to identify the parameters that have the greatest influence on enzyme performance and to establish priorities for future experimental measurements.

---

## Model Verification

The model includes 18 automated verification tests.

| Verification Category | Description |
|---|---|
| Physical limits | Conversion remains within physically permissible bounds |
| Reaction equilibrium | Predicted equilibrium satisfies the equilibrium expression |
| Numerical integration | Primary solver agrees with independent ODE integration |
| Analytical solutions | Numerical solutions agree with analytical reference solutions |
| Lumen transport | Finite-volume results agree with the analytical Thiele solution |
| Thermal deactivation | Predicted half-life agrees with the reference value |
| Repeated batch operation | Activity decreases consistently with deactivation and recovery losses |
| Shell design | Selected geometry satisfies all four design constraints |
| Sensitivity analysis | Sobol estimators reproduce analytical Ishigami indices |
| Parameter sampling | Sampled parameters remain within their prescribed ranges |

All 18 automated verification tests pass.

The tests can be executed using:

```bash
python enzyme_shells.py --test
```

Alternatively:

```bash
pytest
```

Numerical verification establishes consistency between the implemented equations and numerical solutions. It does not constitute experimental validation of the complete enzyme-shell system.

---

## Project Milestones

The following milestones summarize the development stages of the completed computational project.

| Phase | Milestone | Status |
|---|---|---|
| 1 | Establish research questions and project scope | Completed |
| 1 | Collect literature and select the enzyme-shell system | Completed |
| 1 | Develop the reversible free-enzyme kinetic model | Completed |
| 2 | Develop the shell transport model | Completed |
| 2 | Incorporate external mass transfer | Completed |
| 2 | Incorporate temperature dependence and thermal deactivation | Completed |
| 2 | Develop the repeated batch reactor model | Completed |
| 2 | Implement numerical solvers | Completed |
| 3 | Evaluate candidate protein shell geometries | Completed |
| 3 | Compare free and encapsulated enzyme performance | Completed |
| 3 | Perform temperature and break-even analyses | Completed |
| 3 | Perform local and global sensitivity analyses | Completed |
| 3 | Complete automated numerical verification | Completed |
| 4 | Generate figures and organize numerical results | Completed |
| 4 | Prepare project presentation | Completed |
| 4 | Prepare final written report | Completed |
| 4 | Complete repository documentation | Completed |

---

## Report and Presentation

The final report is organized into the following major sections:

1. Abstract
2. Introduction
3. Background
4. Mathematical Modeling
5. Computational Modeling
6. Results
7. Discussion
8. Conclusion
9. References
10. Appendices

The report presents the governing equations, parameter tables, numerical methods, verification procedures, and simulation results.

The computational model generates 11 figures, covering the principal simulation studies and numerical verification.

The accompanying appendices provide detailed sensitivity parameter ranges, additional sensitivity results, and the automated verification test suite.

---

## Limitations

The following limitations should be considered when interpreting the results:

- Complete experimental kinetic parameters for ethanol oxidation using AdhD are unavailable.
- Encapsulation-related kinetic ratios are transferred from acetoin reduction studies.
- Thermal stability improvements have not been experimentally quantified for the selected system.
- Enzyme recovery fractions are assumed.
- Thermal deactivation is represented by first-order kinetics.
- Protein shell morphology is assumed to remain constant within the modeled temperature range.
- The model neglects cofactor regeneration and downstream separation costs.
- Molecular crowding is represented through a geometric constraint.
- Pore blockage and time-dependent changes in shell permeability are not modeled.

Consequently, the quantitative benefits of encapsulation depend on the selected assumptions and operating conditions.

---

## Future Work

Possible extensions of the computational model include:

- Experimental determination of ethanol-specific kinetic constants for free and encapsulated AdhD.
- Experimental measurement of thermal deactivation at multiple temperatures.
- Measurement of enzyme recovery during washing and separation.
- Investigation of alternative P22 capsid morphologies.
- Incorporation of nonuniform pore sizes and pore size distributions.
- Development of a time-dependent pore blockage model.
- Incorporation of cofactor regeneration.
- Investigation of product removal to increase achievable conversion.
- Evaluation of continuous reactor configurations.
- Economic comparison of free and encapsulated enzyme systems.

Several of these features were considered in the original project roadmap but were excluded from the final implementation to maintain a manageable computational scope.

---

## Requirements

The computational model requires:

- Python 3
- NumPy
- SciPy
- Matplotlib
- Pytest for automated verification

Install the required dependencies using:

```bash
python -m pip install -r requirements.txt
```

Run the computational model and generate the simulation results using:

```bash
python enzyme_shells.py
```

Run the automated verification tests using:

```bash
python enzyme_shells.py --test
```

Compile the LaTeX report using:

```bash
latexmk -pdf report.tex
```

A LaTeX installation with the required packages is necessary to compile the report locally.

---

## Repository Structure

```text
.
├── README.md
├── ROADMAP.md
├── enzyme_shells.py
├── enzyme_shells_annotated.ipynb
├── requirements.txt
├── tests/
│   └── test_model.py
├── figures/
├── report.tex
├── references.bib
├── CLAUDE.md
└── .gitignore
```

| File or Directory | Purpose |
|---|---|
| `README.md` | Project overview and execution instructions |
| `ROADMAP.md` | Detailed project development roadmap |
| `enzyme_shells.py` | Primary computational model |
| `enzyme_shells_annotated.ipynb` | Annotated computational notebook |
| `requirements.txt` | Python dependencies |
| `tests/` | Automated verification tests |
| `figures/` | Generated figures and numerical results |
| `report.tex` | LaTeX source code for the final report |
| `references.bib` | Bibliography of literature sources |
| `CLAUDE.md` | AI-related project instructions and context |

---

## Use of Artificial Intelligence

Generative AI tools were used throughout the development and documentation of this project, consistent with the CHME 5137 course policy.

Applications of AI included:

- Assistance with literature searches.
- Assistance with computational model development and debugging.
- Assistance with numerical verification and interpretation.
- Generation and modification of LaTeX equations and tables.
- Assistance with technical writing and formatting.
- Organization of repository documentation.

AI-generated material is subject to author review. Safety-related information should be independently verified, and unpublished or sponsor-restricted research data must not be entered into commercial AI tools.

Additional documentation regarding AI usage is provided in the [README](README.md) and the final project report.

The authors retain responsibility for the computational model, numerical results, written report, and conclusions.

---

**Project Status:** Completed — Fall 2026
