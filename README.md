# Protein-Immobilized Enzymes in a Batch Reactor

**CHME 5137 — Computational Modeling in Chemical Engineering**

Northeastern University | Fall 2026

**Authors:** Alex Fernandez, Kamal Kamal, and Dileep Reddy

## Project Overview

This project investigates the performance of free alcohol dehydrogenase (AdhD) from *Pyrococcus furiosus* and AdhD encapsulated within the bacteriophage P22 protein shell. A computational model was developed to compare the performance of both enzyme systems during the oxidation of ethanol over ten consecutive batch cycles.

The primary objective is to determine whether improvements in enzyme recovery and thermal stability can compensate for reductions in intrinsic catalytic activity and additional mass transfer resistance introduced by enzyme encapsulation.

### Project Files

- [Final Report (LaTeX)](report.tex)
- [Computational Model](enzyme_shells.py)
- [Annotated Jupyter Notebook](enzyme_shells_annotated.ipynb)
- [Original Project Roadmap](ROADMAP.md)
- [References](references.bib)
- [Python Requirements](requirements.txt)

## Summary of Results

### Protein Shell Design

Of the 176 protein shell configurations investigated, 156 satisfied all four design constraints. The selected P22 shell possesses the following properties:

| Property | Selected Value |
|---|---:|
| Outer radius | 29 nm |
| Wall thickness | 4 nm |
| Pore radius | 0.95 nm |
| Number of pores | 60 |
| Enzymes per shell | 204 |
| Open-area fraction | 0.016 |
| Lumen occupancy | 0.353 |
| Ethanol permeability | 8.0 × 10⁻⁴ m/s |
| NAD(H) permeability | 4.9 × 10⁻⁶ m/s |
| Ethanol Damköhler number | 2.7 × 10⁻⁶ |
| Cofactor Damköhler number | 4.5 × 10⁻⁴ |
| Minimum transport effectiveness factor | 0.9995 |

The results indicate that the mass transfer limitations introduced by the selected protein shell are negligible under the investigated design conditions.

### Repeated-Batch Performance

The baseline operating conditions consist of a 1 L reactor, a pH of 8.8, initial ethanol and NAD⁺ concentrations of 10 mM, and a batch duration of 34 hours.

The following results assume a thermal stability enhancement factor of Γ = 10, 80% recovery of the free enzyme per wash, and complete recovery of the encapsulated enzyme.

| Operating Temperature | Free-Enzyme TTN | Encapsulated-Enzyme TTN | Encapsulated/Free TTN |
|---|---:|---:|---:|
| 50 °C | 10,179 | 14,047 | 1.38 |
| 65 °C | 6,723 | 16,168 | 2.40 |
| 75 °C | 3,655 | 15,245 | 4.17 |

TTN represents the total turnover number, expressed in moles of product per mole of initial enzyme.

At 50 °C, the encapsulated enzyme achieves a 38% greater total turnover number across ten batch cycles. However, when the assumed improvements in thermal stability and enzyme recovery are excluded, the free enzyme achieves a 56% greater total turnover number.

![Repeated-Batch Performance](figures/fig05_50_c.png)

### Break-Even Analysis

The break-even analysis determines the conditions under which the improvements in thermal stability and enzyme recovery compensate for the reduction in intrinsic catalytic activity.

| Temperature | Required Γ with Complete Free-Enzyme Recovery | Free-Enzyme Recovery Threshold with Γ = 1 |
|---|---:|---:|
| 50 °C | Not achieved | 0.83 |
| 60 °C | 3.0 | 0.79 |
| 70 °C | 1.7 | 0.58 |
| 75 °C | 1.6 | 0.34 |

### Sensitivity Analysis

A total of 39,936 model evaluations were conducted as part of the Sobol sensitivity analysis.

| Parameter Set | Number of Parameters | Model Evaluations |
|---|---:|---:|
| Set A | 13 | 15,360 |
| Set B | 22 | 24,576 |
| Total | — | 39,936 |

The turnover number ratio and operating temperature were identified as major factors influencing the performance of encapsulated AdhD. Variations in protein shell geometry had a negligible influence within the investigated parameter ranges.

These results are computational predictions under the specified model assumptions and are not experimentally validated measurements.

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/FernAlex707/Enzyme-Shell.git
cd Enzyme-Shell
```

Alternatively, if SSH is configured:

```bash
git clone git@github.com:FernAlex707/Enzyme-Shell.git
cd Enzyme-Shell
```

### 2. Install the Requirements

Python 3.10 or newer is required. The dependencies are listed in [requirements.txt](requirements.txt).

#### Using Conda

```bash
conda create -n enzyme-shell -c conda-forge python=3.12
conda activate enzyme-shell
conda install -c conda-forge --file requirements.txt
```

#### Using pip on macOS or Linux

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

#### Using pip on Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 3. Run the Computational Model

The complete model is implemented in [enzyme_shells.py](enzyme_shells.py).

Run the following command from the project directory:

```bash
python enzyme_shells.py
```

The program evaluates the computational model, prints the numerical results, and generates eleven figures and corresponding CSV result tables in the `figures/` directory.

The full simulation typically requires a few minutes, depending on the computational hardware.

The PNG files are tracked in Git because the final report references them directly. The generated CSV files are not committed.

If the computational model or plotting code is modified, regenerate the figures and confirm that their filenames correspond to those referenced in `report.tex`.

### 4. Run the Verification Tests

The computational model contains 18 automated verification tests. The tests can be executed using either of the following commands:

```bash
python enzyme_shells.py --test
```

```bash
pytest
```

The `test_` functions are located near the end of `enzyme_shells.py`. The Pytest wrapper, located in `tests/test_model.py`, automatically collects these functions.

All 18 verification tests passed when the supplied computational model was checked.

| Test Group | Description |
|---|---|
| Physical limits | Conversion remains within physical and equilibrium limits. |
| Equilibrium | The calculated equilibrium extent satisfies the apparent equilibrium constant. |
| Numerical solver | The table-based solution agrees with direct ODE integration using `solve_ivp`. |
| Equivalent enzyme systems | Free and encapsulated enzyme models produce equivalent results when their kinetic, stability, recovery, and transport properties are identical. |
| Analytical verification | Initial reaction rate, Thiele effectiveness factor, operational half-life, and low-conversion activity decay agree with analytical results. |
| Constants and trends | Reference half-life, Arrhenius behavior, conversion trends, shell design constraints, and batch duration are verified. |
| Sensitivity analysis | Sobol indices reproduce the analytical Ishigami benchmark, and sampled Set A parameters remain within their specified ranges. |

These tests assess numerical consistency and expected physical behavior. They do not constitute experimental validation.

Run the verification tests after modifying the computational model and before committing changes.

### 5. Jupyter Notebooks

Two notebook formats are associated with the computational model:

- **`enzyme_shells_annotated.ipynb`** contains explanations of the computational methods and individual model components. It is maintained separately from the main Python script.
- **`enzyme_shells.ipynb`** is a plain notebook generated from the Python script using Jupytext. This notebook is excluded from Git.

Generate or synchronize the plain notebook using:

```bash
jupytext --sync enzyme_shells.py
```

The Python script uses the Jupytext percent format:

- `# %%` identifies a code cell.
- `# %% [markdown]` identifies a Markdown cell.

The main Python script remains the authoritative executable implementation.

#### Using Jupytext in VS Code

The recommended extensions are listed in [.vscode/extensions.json](.vscode/extensions.json).

1. Install the Python, Jupyter, and Jupytext Sync extensions.
2. Select the project's Python interpreter using **Python: Select Interpreter**.
3. Open `enzyme_shells.py`.
4. Execute **Jupytext: Open paired Notebook via Jupytext** from the Command Palette.
5. Save or synchronize the files before committing changes.

If synchronization fails, use:

```bash
jupytext --sync enzyme_shells.py
```

The [Jupytext Sync extension](https://marketplace.visualstudio.com/items?itemName=caenrigen.jupytext-sync) requires Jupytext to be installed in the selected Python environment.

### 6. Compile the Final Report

The final report is written in LaTeX using `report.tex`, `references.bib`, and the figures stored in `figures/`.

The report can be compiled in Overleaf or locally using a complete LaTeX installation:

```bash
latexmk -pdf report.tex
```

Verify that all citations, cross-references, and figures resolve in the generated PDF.

## Repository Structure

| File or Directory | Description |
|---|---|
| `enzyme_shells.py` | Main computational model and verification tests |
| `enzyme_shells_annotated.ipynb` | Annotated computational notebook |
| `tests/` | Automated verification test wrapper |
| `figures/` | Figures generated by the computational model |
| `report.tex` | Final project report |
| `references.bib` | Bibliography |
| `requirements.txt` | Required Python libraries |
| `ROADMAP.md` | Original project plan |
| `README.md` | Project documentation |
| `CLAUDE.md` | Repository-specific AI development documentation |
| `.vscode/` | Recommended VS Code extensions and settings |

## Chemical System

Alcohol dehydrogenase catalyzes the reversible oxidation of ethanol to acetaldehyde:

**Ethanol + NAD⁺ ⇌ Acetaldehyde + NADH + H⁺**

Both enzyme systems operate in an isothermal, well-mixed batch reactor at a constant pH.

At the end of each reaction cycle, the enzyme is recovered and reused, while fresh substrate and cofactor are introduced. Thermal deactivation and enzyme losses during recovery are accounted for throughout the ten consecutive batch cycles.

The free and encapsulated enzyme systems differ in four primary properties:

1. Intrinsic enzyme kinetics.
2. Thermal deactivation.
3. Enzyme recovery.
4. Resistance to transport through the protein shell.

## Mathematical Model

| Model Component | Mathematical Approach |
|---|---|
| Chemical kinetics | Reversible two-substrate Michaelis–Menten rate law |
| Chemical equilibrium | Apparent equilibrium constant accounting for pH |
| Temperature dependence | Arrhenius equation |
| Thermal deactivation | First-order deactivation kinetics |
| Shell permeability | Renkin hindered-diffusion equation |
| External mass transfer | Sherwood-number correlation |
| Internal mass transfer | Thiele modulus and radial finite-volume model |
| Batch reactor | Activity-dependent reaction rate and repeated-batch operation |
| Numerical solution | Tabulation, numerical integration, and interpolation |
| Global sensitivity analysis | Sobol variance decomposition |
| Local sensitivity analysis | One-at-a-time parameter variation |

### Protein Shell Design

The geometric design search evaluates two outer shell radii, two pore counts, and 44 pore radii, resulting in 176 candidate configurations.

Each configuration is evaluated against the following criteria:

- Pore radius less than 90% of the enzyme radius.
- Open surface area less than or equal to 30%.
- Lumen occupancy less than or equal to 40%.
- Transport effectiveness factor greater than or equal to 0.99.

The selected configuration satisfies all four design constraints.

### Numerical Solution

The computational model separates the time-dependent enzyme activity factor from the reaction rate associated with reaction extent. The integrated rate expression is evaluated numerically and tabulated.

Conversion is then determined through interpolation of the tabulated results. Direct integration using SciPy's `solve_ivp` provides an independent numerical reference for the table-based solver.

## Sensitivity Analysis Parameters

The following parameter ranges are defined in `UNC_A` and `UNC_ASSUMED` in Section 9 of the Python script.

Set A consists of 13 literature-bounded and operating parameters. Set B consists of the parameters in Set A and nine additional parameters with assumed or estimated ranges.

| Parameter | Nominal Value | Range | Sampling | Set |
|---|---:|---|---|---|
| Temperature | 50 °C | 25–75 °C | Linear | A |
| Initial ethanol concentration | 10 mM | 5–50 mM | Log | A |
| Initial NAD⁺ concentration | 10 mM | 5–50 mM | Log | A |
| Number of shells | 10¹⁵ | 3 × 10¹⁴ – 3 × 10¹⁵ | Log | A |
| Relative ethanol activity | 0.01 | 0.001–0.01 | Log | A |
| Ethanol Michaelis constant | 86.8 mM | 10–120 mM | Log | A |
| Turnover number ratio | 0.126 | 0.126–1 | Linear | A |
| Michaelis constant ratio | 0.197 | 0.197–1 | Linear | A |
| pH | 8.8 | 8.0–9.5 | Linear | A |
| Enzymes per shell | 204 | 175–250 | Linear | A |
| Shell radius | 29 nm | 28–32 nm | Linear | A |
| Pore radius | 0.95 nm | 0.95–2.2 nm | Linear | A |
| Pore count | 60 | 60–72 | Linear | A |
| Reaction activation energy | 24.2 kJ/mol | 15–35 kJ/mol | Linear | B |
| Deactivation activation energy | 100 kJ/mol | 60–140 kJ/mol | Linear | B |
| Thermal stability enhancement | 10 | 1–100 | Log | B |
| Acetaldehyde Michaelis constant | 5 mM | 0.5–50 mM | Log | B |
| Pore tortuosity | 1.5 | 1–3 | Linear | B |
| Ethanol diffusivity | 1.0 × 10⁻⁹ m²/s | 0.6–1.23 × 10⁻⁹ m²/s | Linear | B |
| Stirring rate | 300 rpm | 100–600 rpm | Log | B |
| Free-enzyme recovery | 0.80 | 0.70–1.00 | Linear | B |
| Encapsulated-enzyme recovery | 1.00 | 0.90–1.00 | Linear | B |

The nominal values correspond to the baseline conditions of the computational model.

## Model Limitations

Several assumptions must be considered when interpreting the computational results:

- The literature-derived encapsulation kinetic ratios were obtained from acetoin reduction rather than ethanol oxidation.
- The Michaelis constant for ethanol was approximated using experimental data for 2,3-butanediol.
- The thermal stability enhancement factor and enzyme recovery fractions have not been experimentally established for the investigated enzyme-shell system.
- Cofactor regeneration is not incorporated into the computational model.
- The baseline equilibrium conversion of ethanol is approximately 7.36%.
- Changes in P22 capsid morphology above 75 °C are outside the scope of the model.
- Molecular crowding is represented by a geometric constraint rather than an explicit modification of enzyme kinetics or molecular diffusivity.
- Separation of the enzyme activity factor and shell transport is an approximation.
- Economic considerations associated with enzyme encapsulation and downstream separation are not included.

Consequently, the calculated break-even conditions should be interpreted as engineering performance targets rather than experimentally established requirements.

## Key References

The complete bibliography is available in [references.bib](references.bib).

1. Machielsen, R.; Uria, A. R.; Kengen, S. W. M.; van der Oost, J. (2006). Production and characterization of a thermostable alcohol dehydrogenase that belongs to the aldo-keto reductase superfamily. *Applied and Environmental Microbiology*, 72, 233–238. https://doi.org/10.1128/AEM.72.1.233-238.2006

2. Patterson, D. P.; Prevelige, P. E.; Douglas, T. (2012). Nanoreactors by programmed enzyme encapsulation inside the capsid of the bacteriophage P22. *ACS Nano*, 6, 5000–5009. https://doi.org/10.1021/nn300545z

3. Selivanovitch, E.; LaFrance, B.; Douglas, T. (2021). Molecular exclusion limits for diffusion across a porous capsid. *Nature Communications*, 12, 2903. https://doi.org/10.1038/s41467-021-23200-1

4. Renkin, E. M. (1954). Filtration, diffusion, and molecular sieving through porous cellulose membranes. *Journal of General Physiology*, 38, 225–243. https://doi.org/10.1085/jgp.38.2.225

5. Thiele, E. W. (1939). Relation between catalytic activity and size of particle. *Industrial & Engineering Chemistry*, 31, 916–920. https://doi.org/10.1021/ie50355a027

6. Saltelli, A.; Annoni, P.; Azzini, I.; et al. (2010). Variance based sensitivity analysis of model output. Design and estimator for the total sensitivity index. *Computer Physics Communications*, 181, 259–270. https://doi.org/10.1016/j.cpc.2009.09.018

## Project Team

The following responsibilities correspond to the original project plan and do not necessarily describe every contribution to the final submission.

| Team Member | Original Responsibilities |
|---|---|
| Alex Fernandez | Chemical kinetics, free-enzyme model, and model verification |
| Dileep Reddy | Shell transport, permeability, radial solver, and numerical verification |
| Kamal Kamal | Literature review, model parameters, and parameter sourcing |
| All Members | Repeated-batch operation, sensitivity analysis, figures, and project documentation |

| Team Member | Final Report |
|---|---|
| Alex Fernandez | Abstract, Introduction, Background, Mathematical Model, Computational Model |
| Dileep Reddy | Results, Discussion, Conclusions, Appendix |
| Kamal Kamal | Literature review, github |
| All Members | formatting, checking work |

## Use of Generative AI

The use of generative AI was encouraged under the [CHME 5137 course AI policy](https://github.com/CHME5137/Syllabus/blob/main/README.md#use-of-ai), provided that its application was documented and its output was appropriately verified.

Generative AI tools assisted with the development, writing, formatting, and numerical review of the computational model and final report.

### AI Usage Log

| Date | Tool | Application | Verification and Follow-Up |
|---|---|---|---|
| Nov 2026 | Claude (Anthropic) | Converted the original roadmap PDF into a README. | Compared the generated README with the original project roadmap. |
| Nov 2026 | Claude (Anthropic), with web search | Assisted with project organization, literature identification, preliminary parameter ranges, and shell transport formulation. | Recorded the need to verify references, parameter values, and analytical transport estimates. |
| Dec 16, 2026 | Claude (Anthropic, Opus 5.5) | Assisted with repository cleanup, consolidation of the computational model, figure organization, test development, and revision of the repository documentation. | The original project log records successful execution of all 18 tests, regeneration of eleven figures, and confirmation that an intentionally introduced error could be detected. |
| Dec 17, 2026 | ChatGPT (OpenAI) | Assisted with technical writing, mathematical explanations, LaTeX equations and tables, document formatting, and revision of the abstract, mathematical model, computational model, Results, Discussion, Conclusion, and appendices. | Compared revised content with the supplied report and checked preservation of numerical results, tables, and figures. Final author review remains required. |
| Dec 17, 2026 | ChatGPT (OpenAI), with Python execution | Assisted with numerical verification of the computational model, shell design results, repeated-batch performance, break-even thresholds, sensitivity indices, and the alternative Michaelis constant scenario. | Recalculated numerical results and compared them with the report. All 18 automated verification tests passed on the supplied Python script. |
| Dec 17, 2026 | ChatGPT (OpenAI) | Updated the README and documentation to reflect the completed computational model and final report. | Compared the updated documentation with the supplied computational model and final report. |

### Responsibility and Verification

The authors are responsible for the final computational model, parameter selections, numerical results, references, and conclusions.

AI-generated code incorporated substantially as provided should be acknowledged at the relevant point in the source code. AI-assisted computational verification does not constitute independent human verification of safety-critical results or experimental validation.

In accordance with the course policy, safety-related conclusions require independent verification, and unpublished or sponsor-restricted research data must not be provided to commercial AI tools.
