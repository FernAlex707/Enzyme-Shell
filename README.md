# Computational Model of Protein-Shell Immobilized ADH

CHME 5137 course project. We compare free alcohol dehydrogenase (AdhD) with AdhD packed inside the P22 virus-like protein shell, used as a reusable catalyst in a repeated-batch reactor. The write-up is [report.tex](report.tex); the original plan and timeline are in [ROADMAP.md](ROADMAP.md).

## Getting started

### 1. Get the code

```bash
git clone git@github.com:FernAlex707/Enzyme-Shell.git
cd Enzyme-Shell
```

### 2. Install the requirements

You need Python 3.10 or newer. The packages are listed in [requirements.txt](requirements.txt). Install them with conda or with pip.

With conda (make a separate environment for this project):

```bash
conda create -n enzyme-shell -c conda-forge python=3.12
conda activate enzyme-shell
conda install -c conda-forge --file requirements.txt
```

With pip (in a virtual environment):

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Run the model

The whole model is in [enzyme_shells.py](enzyme_shells.py). Run it from the project folder:

```bash
python enzyme_shells.py
```

It takes one to two minutes. It prints the results of each section and writes eleven figures (`figNN_<title>.png`) and some CSV tables into `figures/`. The PNGs in `figures/` are committed, because the report includes them from there (`\graphicspath{{figures/}}`); the CSVs are not. If a change to the model changes a figure, rerun the script and commit the new PNGs together with the code.

Figures are numbered in the order they are made and named from their plot title, so adding a figure or changing a title renames files that `report.tex` refers to. Check the `\includegraphics` lines after such a change.

### 4. Run the tests

The model's 18 verification tests compare it with analytical solutions, limiting cases and an independent ODE integration. They are the `test_` functions near the end of `enzyme_shells.py`, and there are two ways to run them:

```bash
pytest                          # uses tests/test_model.py, which collects them from the script
python enzyme_shells.py --test  # the same tests, without pytest
```

Both take a couple of seconds. Run them after every change to the model and before you commit. A new test only has to be added to the script: `tests/test_model.py` picks up every `test_` function automatically. Make sure a new test can fail by breaking the model on purpose once.

| Group | What the tests check |
|---|---|
| Physical limits | Conversion is between 0 and the equilibrium conversion; the equilibrium satisfies K'; a long batch without deactivation reaches equilibrium |
| Solver | The fast table-based batch solver agrees with `solve_ivp`; an "encapsulated" enzyme with free-enzyme kinetics, no transport resistance and equal stability and retention reproduces the free enzyme |
| Analytical results | Initial rate against its closed form; lumen effectiveness factor against the Thiele solution; well-mixed lumen against the radial finite-volume model; activity decay and operational half-life; low-conversion cycle decay |
| Constants and trends | 130 min half-life at 100 °C; Arrhenius reference value; conversion falls with cycle number and rises with enzyme loading; lower retention or stability never helps; the chosen shell meets every design constraint; the batch time reaches 90 % of equilibrium |
| Sensitivity analysis | The Sobol estimator reproduces the analytical Ishigami indices; samples stay inside the parameter ranges |

### 5. Notebooks

- **`enzyme_shells_annotated.ipynb`** is the version to read. It has the same code as `enzyme_shells.py`, cell for cell, with a written explanation before each step. It is a separate copy, not synced: if you change the code in the script, copy the change into this notebook too, or say in the notebook which commit it matches.
- **`enzyme_shells.ipynb`** (not committed) is a plain notebook of the script, paired with it by [jupytext](https://jupytext.readthedocs.io/). Create it with `jupytext --sync enzyme_shells.py`. The `.py` file uses the "percent" format: every `# %%` line starts a code cell and every `# %% [markdown]` line starts a text cell. In JupyterLab with jupytext installed, or in VS Code with the Jupytext Sync extension, saving either file updates the other. In any other editor, run `jupytext --sync enzyme_shells.py` after editing; jupytext keeps whichever file changed most recently, so sync before switching from one to the other.

#### Using the Jupytext Sync extension in VS Code

[Jupytext Sync](https://marketplace.visualstudio.com/items?itemName=caenrigen.jupytext-sync) (extension ID `caenrigen.jupytext-sync`, source at [jupytext/vscode-jupytext](https://github.com/jupytext/vscode-jupytext)) is a front end for the `jupytext` command. It doesn't include jupytext itself, so complete step 2 first.

1. **Install it.** When you open the project folder, VS Code should offer to install the extensions it recommends (listed in [.vscode/extensions.json](.vscode/extensions.json)): Jupytext Sync, plus Microsoft's **Python** and **Jupyter** extensions. Accept the offer. If you don't see it, run **Extensions: Show Recommended Extensions** from the Command Palette, or open the Extensions view (<kbd>Ctrl</kbd>/<kbd>Cmd</kbd>+<kbd>Shift</kbd>+<kbd>X</kbd>), search for `jupytext-sync`, and install **Jupytext Sync**, then install **Python** and **Jupyter** the same way.
2. **Choose the project's Python.** Run **Python: Select Interpreter** from the Command Palette (<kbd>Ctrl</kbd>/<kbd>Cmd</kbd>+<kbd>Shift</kbd>+<kbd>P</kbd>) and pick the `enzyme-shell` conda environment (or `.venv`). The extension looks for jupytext in that interpreter first, and then in any `python` on your `PATH`. To check what it found, run **Jupytext: Locate Python and Jupytext**. If it finds the wrong one, set `jupytextSync.pythonExecutable` in your settings to the full path of the environment's `python`.
3. **Open the notebook.** Open `enzyme_shells.py`, then run **Jupytext: Open paired Notebook via Jupytext** from the Command Palette. This creates the `.ipynb` if it doesn't exist and opens it in the notebook editor. You don't need **Jupytext: Pair via Jupytext**: the `.py` is already paired, because its header says `formats: ipynb,py:percent`.
4. **Edit and save.** Saving either file (<kbd>Ctrl</kbd>/<kbd>Cmd</kbd>+<kbd>S</kbd>) writes the change into the other. Save before you switch to the other file: VS Code won't reload a file that has unsaved edits.

If the files stop syncing, **Jupytext: Show Logs** shows what the extension ran and any errors. You can always fall back to running `jupytext --sync` in a terminal.

`.gitignore` excludes `*.ipynb` (except the annotated notebook), so the paired notebook never goes into git and **only the `.py` counts**: sync before you commit, or notebook-only edits are lost. If the paired notebook gets into a mess, delete it and run `jupytext --sync enzyme_shells.py` to rebuild it.

Commit from the command line, VS Code or GitHub Desktop rather than by uploading files on the GitHub website: web uploads ignore `.gitignore`.

## The system and the question

AdhD from *Pyrococcus furiosus* oxidizes ethanol with NAD⁺, reversibly, at pH 8.8:

Ethanol + NAD⁺ ⇌ Acetaldehyde + NADH + H⁺

Each batch runs for a fixed time; then the enzyme is washed, separated and reused with fresh substrate and cofactor. Free and encapsulated AdhD carry the same enzyme inventory and follow the same protocol. They differ in four ways only: the intrinsic kinetics (encapsulation changes k<sub>cat</sub> and K<sub>m</sub>), thermal deactivation (the shell may stabilize the enzyme by a factor Γ), the fraction of enzyme kept at each wash, and the shell's resistance to transport.

**The question:** under which conditions is it worth putting AdhD in a P22 shell for repeated batch use, and does the shell's pore design matter?

The model answers it in three parts:

1. **Shell design.** We search shell radius, wall thickness, pore radius, pore number and enzyme loading for designs that keep the enzyme in (r<sub>pore</sub> < 0.9 r<sub>enzyme</sub>) while letting ethanol and NAD(H) through (transport effectiveness ≥ 0.99), with limits on open area and lumen crowding. For every feasible design the Damköhler number is about 10⁻⁶ and η ≈ 1: the shell is not transport-limiting, so pore size and pore number barely affect the rate.
2. **Free against encapsulated.** First-cycle conversion, conversion over repeated cycles, total turnover number and operational half-life, at 50 to 75 °C. A break-even analysis finds how much thermal stabilization Γ, or how much loss of free enzyme per wash, encapsulation needs to come out ahead.
3. **Sensitivity.** One-at-a-time and Sobol analyses (N = 1024, bootstrap 95 % intervals) over 13 literature-bounded parameters (Set A) and 22 parameters including assumed ones (Set B).

## Inputs → physics → outputs

| Inputs | Physics | Outputs |
|---|---|---|
| Shell radius, wall thickness, pore radius, pore number, enzymes per shell | Pore permeability with Renkin hindrance; shell and external film (Sherwood correlation at the Kolmogorov scale) resistances in series; lumen reaction–diffusion (Thiele modulus, radial finite volumes) | Feasible shell designs and their constraint margins; Da and η for ethanol and NAD(H) |
| Initial ethanol and NAD⁺, number of shells, pH | Reversible two-substrate Michaelis–Menten rate law, consistent with the Haldane relation, with an apparent equilibrium constant K' = K<sub>eq</sub>/[H⁺]; inside a shell, a quasi-steady lumen concentration set by the shell's permeability | Conversion against time; equilibrium conversion |
| Temperature | Arrhenius k<sub>cat</sub>(T); first-order thermal deactivation k<sub>d</sub>(T) anchored to the 130 min half-life at 100 °C; shell stabilization Γ = k<sub>d,free</sub>/k<sub>d,enc</sub> | Conversion and turnover against temperature |
| Number of cycles, batch time, retention per wash | Enzyme activity carried from cycle to cycle (deactivation during the batch, loss at each wash) | Conversion per cycle, total turnover number, operational half-life, break-even Γ and retention |
| Uncertain parameter ranges (below) | Sobol variance decomposition (Saltelli S1, Jansen ST) | First-order and total sensitivity indices |

## Uncertain inputs

These are the ranges the sensitivity analysis samples (`UNC_A` and `UNC_ASSUMED` in Section 9 of the script). The sources for each value are in Section 1 of the script and in the report's parameter table.

| Parameter | Range | Set |
|---|---|---|
| Temperature | 25–75 °C | A |
| Initial ethanol, initial NAD⁺ | 5–50 mM each | A |
| Number of shells (1 L reactor) | 3 × 10¹⁴ – 3 × 10¹⁵ | A |
| Ethanol activity relative to 2,3-butanediol | 0.001–0.01 | A |
| Ethanol K<sub>m</sub> (a 2,3-butanediol proxy; no ethanol value is published) | 10–120 mM | A |
| k<sub>cat,enc</sub>/k<sub>cat,free</sub> | 0.126–1 | A |
| K<sub>m,enc</sub>/K<sub>m,free</sub> | 0.197–1 | A |
| pH | 8.0–9.5 | A |
| Enzymes per shell | 175–250 | A |
| Shell radius | 28–32 nm | A |
| Pore radius | 0.95–2.2 nm | A |
| Pores per shell | 60–72 | A |
| Activation energy E<sub>a</sub> | 15–35 kJ/mol | B (assumed) |
| Deactivation energy E<sub>d</sub> | 60–140 kJ/mol | B (assumed) |
| Thermal stabilization Γ | 1–100 | B (assumed) |
| Acetaldehyde K<sub>m</sub> | 0.5–50 mM | B (assumed) |
| Pore tortuosity τ | 1–3 | B (assumed) |
| Ethanol diffusivity | 0.6–1.23 × 10⁻⁹ m²/s | B (assumed) |
| Stirring rate | 100–600 rpm | B (assumed) |
| Free-enzyme retention per wash | 0.7–1.0 | B (assumed) |
| Encapsulated-enzyme retention per wash | 0.9–1.0 | B (assumed) |

## Key references

The full list is in [references.bib](references.bib). The model rests mainly on these:

1. Machielsen, R.; Uria, A. R.; Kengen, S. W. M.; van der Oost, J. (2006). Production and characterization of a thermostable alcohol dehydrogenase that belongs to the aldo-keto reductase superfamily. *Applied and Environmental Microbiology* 72, 233–238. https://doi.org/10.1128/AEM.72.1.233-238.2006. Using it for: AdhD kinetics, its temperature dependence and its half-life at 100 °C.
2. Patterson, D. P.; Prevelige, P. E.; Douglas, T. (2012). Nanoreactors by programmed enzyme encapsulation inside the capsid of the bacteriophage P22. *ACS Nano*. https://doi.org/10.1021/nn300545z. Using it for: k<sub>cat</sub> and K<sub>m</sub> of encapsulated against free AdhD (measured for acetoin reduction, not ethanol oxidation).
3. Selivanovitch, E.; LaFrance, B.; Douglas, T. (2021). Molecular exclusion limits for diffusion across a porous capsid. *Nature Communications*. https://doi.org/10.1038/s41467-021-23200-1. Using it for: P22 pore sizes and what can cross the shell.
4. Saltelli, A.; Annoni, P.; Azzini, I.; et al. (2010). Variance based sensitivity analysis of model output. Design and estimator for the total sensitivity index. *Computer Physics Communications*. Using it for: Sobol indices.

## Who does what, for now

| Person | Responsibility |
|---|---|
| Alex | Kinetics module (Michaelis–Menten → bi-bi, inhibition), free-enzyme validation |
| Dileep | Shell transport (Renkin, permeability, radial solver), numerical verification |
| Kamal | Literature and parameter table (values, units, sources), fitting |
| Everyone | Cycles, washing, blockage; sensitivity analysis and figures |
| Everyone | Weekly check of the parameter table and this README |

## Use of AI

We add a row every time we use an AI tool for this project.

| Date | Tool | What we used it for | How we checked it |
|---|---|---|---|
| Nov 2026 | Claude (Anthropic) | Converted our roadmap PDF into a README | Compared section by section against the PDF |
| Nov 2026 | Claude (Anthropic), with web search | Restructured the README into this plan; proposed the three references and first-pass parameter ranges; suggested treating the shell as a permeable boundary | **To do:** open each reference and confirm authors, title and every number we cite; redo the Da and φ estimates by hand |
| Dec 16, 2026 | Claude (Anthropic, Opus 5.5) | Repository clean-up after the model rewrite: renamed the script to `enzyme_shells.py`, removed the `(OLD)` files, moved the figures into `figures/`, replaced the old test suite with one that runs the script's 18 tests, updated `.gitignore`, `requirements.txt`, this README and `CLAUDE.md` | Ran `pytest` and `python enzyme_shells.py --test` (18/18 pass), broke one constant on purpose to confirm a test fails, reran the full script and checked it writes the same eleven figure names `report.tex` uses. **To do:** read this README against the code and report |
