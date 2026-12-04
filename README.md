# Computational Model of Protein-Shell Immobilized ADH

*One-page project plan. The full step-by-step roadmap and weekly timeline are in [ROADMAP.md](ROADMAP.md).*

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

The model is in `enzyme_shells.py`. You can run it as a plain Python script or as a Jupyter notebook. Only the `.py` file is kept in git. To make the notebook, `enzyme_shells.ipynb`, from it, run:

```bash
jupytext --sync enzyme_shells.py
```

The notebook has the same code, with a heading for each section.

To run the script:

```bash
python enzyme_shells.py
```

It prints the main results (shell geometry, permeabilities, dimensionless groups, conversions) and saves every figure as a PNG in `figures/`. As a notebook, open the `.ipynb` in JupyterLab (`jupyter lab`) or VS Code and run all cells. The figures then appear inline and are also saved to `figures/`.

### 4. Run the tests

The checks that the model is right are unit tests in [tests/](tests/), not part of the script. Each one compares the code with an analytical solution, a limiting case or a conservation law. Run them from the project folder:

```bash
pytest
```

They take a few seconds. Run them after every change to the model, and before you commit. A failing test means the change broke agreement with a result we know is true, so find out why before going on.

| File | What it checks |
|---|---|
| `test_parameters.py` | Free and encapsulated cases have the same total catalytic capacity; `porosity()` rejects impossible pore geometries |
| `test_free_enzyme.py` | Free-enzyme batch against the integrated Michaelis–Menten equation (Lambert W); mass balance; first- and zero-order limits |
| `test_shell_transport.py` | Renkin hindrance; well-mixed shell at zero and infinite permeability; η = 1/(1 + Da) in the first-order limit; spherical η limits; Da = φ²/(3 Bi); encapsulated never faster than free |
| `test_radial.py` | Finite-volume grid geometry; first-order profile against the analytical sinh solution; transient conservation and bounds; radial model against the well-mixed one |
| `test_external_mass_transfer.py` | Sh = 2 for a stagnant sphere; slip velocity continuous at the Kolmogorov scale; film and shell resistances in series; the film never raises conversion |

When you add a new piece of the model, add its check as a test in the same way.

### 5. Keep the two files in sync

The notebook and the script are *paired* with [jupytext](https://jupytext.readthedocs.io/). The `.py` file uses the "percent" format: every `# %%` line starts a code cell and every `# %% [markdown]` line starts a text cell.

- In **JupyterLab** (with jupytext installed), saving the notebook updates the `.py` file as well, and opening the notebook picks up any changes made to the `.py` file.
- In **VS Code**, install the **Jupytext Sync** extension (see below) and the files sync each time you save.
- In any other editor, the files don't sync on their own. After editing one, run this to update the other:

  ```bash
  jupytext --sync enzyme_shells.py
  ```

  Jupytext keeps whichever file changed most recently, so sync before you switch from editing one file to editing the other.

#### Using the Jupytext Sync extension in VS Code

[Jupytext Sync](https://marketplace.visualstudio.com/items?itemName=caenrigen.jupytext-sync) (extension ID `caenrigen.jupytext-sync`, source at [jupytext/vscode-jupytext](https://github.com/jupytext/vscode-jupytext)) is a front end for the `jupytext` command. It doesn't include jupytext itself, so complete step 2 first.

1. **Install it.** When you open the project folder, VS Code should offer to install the extensions it recommends (listed in [.vscode/extensions.json](.vscode/extensions.json)): Jupytext Sync, plus Microsoft's **Python** and **Jupyter** extensions. Accept the offer. If you don't see it, run **Extensions: Show Recommended Extensions** from the Command Palette, or open the Extensions view (<kbd>Ctrl</kbd>/<kbd>Cmd</kbd>+<kbd>Shift</kbd>+<kbd>X</kbd>), search for `jupytext-sync`, and install **Jupytext Sync**, then install **Python** and **Jupyter** the same way.
2. **Choose the project's Python.** Run **Python: Select Interpreter** from the Command Palette (<kbd>Ctrl</kbd>/<kbd>Cmd</kbd>+<kbd>Shift</kbd>+<kbd>P</kbd>) and pick the `enzyme-shell` conda environment (or `.venv`). The extension looks for jupytext in that interpreter first, and then in any `python` on your `PATH`. To check what it found, run **Jupytext: Locate Python and Jupytext**. If it finds the wrong one, set `jupytextSync.pythonExecutable` in your settings to the full path of the environment's `python`.
3. **Open the notebook.** Open `enzyme_shells.py`, then run **Jupytext: Open paired Notebook via Jupytext** from the Command Palette. This creates the `.ipynb` if it doesn't exist and opens it in the notebook editor. You don't need **Jupytext: Pair via Jupytext**: the `.py` is already paired, because its header says `formats: ipynb,py:percent`.
4. **Edit and save.** Saving either file (<kbd>Ctrl</kbd>/<kbd>Cmd</kbd>+<kbd>S</kbd>) writes the change into the other. Save before you switch to the other file: VS Code won't reload a file that has unsaved edits.

If the files stop syncing, **Jupytext: Show Logs** shows what the extension ran and any errors. You can always fall back to running `jupytext --sync` in a terminal.

Only the `.py` file goes into git (`.gitignore` excludes `*.ipynb`), so **sync before you commit**. If you don't, changes you made in the notebook stay out of the commit. The `.py` is plain code, so its diffs are easy to read; a notebook stores its outputs and images as JSON. If the notebook goes missing or gets into a mess, delete it and run the same `jupytext --sync` command to rebuild it from the script.

## The system and the question

We model alcohol dehydrogenase (ADH) encapsulated in a porous protein shell used as a reusable catalyst in a repeated-batch reactor. Our reference case is AdhD from *Pyrococcus furiosus* packaged inside the bacteriophage P22 capsid, because it is the best-characterized ADH-in-a-shell system. We want to find out how pore size and pore number set the shell's diffusional resistance and effectiveness factor, how activity decays over repeated cycles through enzyme deactivation, leaching and pore blockage, and which pore design gives the best conversion over a run.

## Inputs → physics → outputs

| Inputs (what we vary) | Physics (what connects them) | Outputs (what we predict, and what we compare with) |
|---|---|---|
| Pore radius and pore number (→ porosity ε) | Michaelis–Menten kinetics, later with NAD(H) as a second substrate and product inhibition | Effectiveness factor η vs. Thiele modulus φ / Damköhler number Da |
| Shell radius *R* | Reaction–diffusion in a sphere: $\partial C/\partial t = D\,\frac{1}{r^2}\partial_r(r^2\partial_r C) - v(C)$ | Conversion and yield per batch |
| Enzyme loading per shell | Shell as a permeable boundary: $\text{flux} = P_{shell}(C_{out} - C_{in})$, with $P_{shell} = \varepsilon H D / (\tau L_{shell})$ and *H* from the Renkin equation | Radial concentration profiles |
| Mixing rate | External film: Sherwood correlation for $k_L$ (Sh → 2 for nanoparticles) | Activity vs. cycle number |
| Temperature | Arrhenius $k_{cat}(T)$; thermal deactivation $dE/dt = -k_d(T)E$ | Design map: conversion over pore size × pore number |
| Number of cycles | Washing step with size-dependent leaching; pore blockage $d\varepsilon/dt = -k_b\cdot(\text{foulant})$ | **Compare with:** free vs. encapsulated kinetics (Ref. 3), size-exclusion trends across P22 morphologies (Ref. 2), limit cases φ → 0 (η → 1) and large φ (η ≈ 1/φ) |

## Uncertain inputs

Rough first list. Milestone 2's sensitivity analysis starts here. All ranges still need checking against the original papers.

| Input | Range | Where the range came from |
|---|---|---|
| Pore radius | ~1.25–5 nm (2.5–10 nm diameter) | ~2.5 nm pores in P22 procapsid (Ref. 3); ~10 nm openings in the "wiffleball" form (Ref. 2) |
| Shell permeability $P_{shell}$ | 10⁻⁷ to 10 cm/s | Low end: values explored in the microcompartment model (Ref. 1); high end: Ref. 1's estimate for free diffusion through the open pore area. The gap is attributed to pore electrostatics, which Renkin ignores |
| *k*<sub>cat</sub> | 0.46–0.80 s⁻¹ | Encapsulated vs. free AdhD (Ref. 3, SI) |
| *K*<sub>m</sub> | 3.0–4.7 mM | Free vs. encapsulated AdhD (Ref. 3, SI) |
| Enzymes per shell | ~50–250 | ~204 AdhD per capsid (Ref. 2); fewer when co-assembled with scaffold protein (Ref. 3). Range is our guess |
| Shell radius *R* | 25–35 nm | 58 nm P22 diameter (Ref. 3); expanded forms are larger |
| Substrate *D* (small alcohol/ketone) | 0.8–1.3 × 10⁻⁹ m²/s | Typical small-solute values in water (ethanol ≈ 1.2 × 10⁻⁹); to confirm for our substrate |
| NAD(H) *D* | 2–7 × 10⁻¹⁰ m²/s | Stokes–Einstein estimate from molecular size; needs a literature value |
| Tortuosity τ | 1–3 | Assumed; a thin monolayer shell is likely close to 1. To be fitted |
| *k*<sub>d</sub> | 0 to ~9 × 10⁻⁵ s⁻¹ | Upper bound from AdhD's 130 min half-life at 100 °C (Machielsen et al. 2006); much lower at our temperatures |
| *k*<sub>b</sub> (pore blockage) | Unknown; span 0 to "50 % porosity loss in 10 cycles" | No source yet. To be fitted or treated as a scenario parameter |

## Three key references

1. Sutter, M.; Boehringer, D.; Gutmann, S.; et al. (2008). Structural basis of enzyme encapsulation into a bacterial nanocompartment. Nature Structural & Molecular Biology. Using it for: shell structure, pore sizes, and how enzymes sit inside a protein shell.
   https://pubmed.ncbi.nlm.nih.gov/19172747/
2. Johnson, K. A.; Goody, R. S. (2011). The original Michaelis constant: translation of the 1913 Michaelis-Menten paper. Biochemistry. Takeaway:  the kinetic equation and its assumptions.
   https://pmc.ncbi.nlm.nih.gov/articles/PMC3381512/
   
3. Sensitivity analysis
Saltelli, A.; Annoni, P.; Azzini, I.; et al. (2010). Variance based sensitivity analysis of model output. Design and estimator for the total sensitivity index. Computer Physics Communications. Using it for: Sobol indices.
  https://www.sciencedirect.com/science/article/abs/pii/S0010465509003087

## The first thing we'll compute

Steady-state effectiveness factor for one substrate and one Michaelis–Menten enzyme inside a sphere of radius *R*, with the shell as a permeable boundary. First the well-mixed-interior version, which is a single algebraic equation:

$$\frac{3P_{shell}}{R}\,(C_{out} - C_{in}) = \frac{V_{max}\,C_{in}}{K_m + C_{in}}, \qquad \eta = \frac{v(C_{in})}{v(C_{out})}$$

Then the same problem with radial finite volumes, checked against it. We sweep $P_{shell}$ across the full uncertain range and plot η against $\text{Da} = V_{max}R / (3P_{shell}K_m)$. A back-of-envelope estimate with the values above puts Da ≈ 1 near $P_{shell}$ ≈ 5 × 10⁻⁷ cm/s, inside our uncertain range. Whether the shell limits the rate at all is therefore the first thing this model tells us. Diffusion *inside* the ~25 nm lumen looks negligible (internal φ² ~ 10⁻⁷), so the shell boundary is where the resistance sits.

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
