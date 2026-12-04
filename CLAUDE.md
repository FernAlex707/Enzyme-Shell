# Enzyme-Shell

A student course project for CHME 5137 (Modeling). It models alcohol dehydrogenase (AdhD) packed inside a porous protein shell (the P22 capsid) and used as a reusable catalyst in a repeated-batch reactor. The questions: how do pore size and pore number set the shell's effectiveness factor, how fast does activity decay over cycles, and which pore design works best. GitHub: `FernAlex707/Enzyme-Shell`. Changes come in as pull requests.

Read [README.md](README.md) first: it has the plan, the input/physics/output table, the uncertain-parameter ranges and the team's split of work. [ROADMAP.md](ROADMAP.md) has the full step-by-step plan. (Of the roadmap's "suggested layout", only `tests/` and `figures/` exist; there is no `src/`.)

## Files

- `enzyme_shells.py`: **the whole model, in one ~2,000-line script.** It and `tests/` are the only code in git.
- `enzyme_shells.ipynb`: the same code as a notebook, paired with the script by jupytext. It is git-ignored (`*.ipynb` in `.gitignore`).
- `tests/`: the pytest suite, which holds all the model's verification checks (see **Tests** below). `pytest.ini` points pytest at it.
- `figures/`: PNGs the script writes. Git-ignored; run the script to regenerate them.
- `requirements.txt`: numpy, scipy, matplotlib, pytest, plus jupytext ≥ 1.17.3, jupyterlab and ipykernel.
- `.vscode/extensions.json`: recommends the Python, Jupyter and Jupytext Sync extensions.

## Running it

```bash
python enzyme_shells.py
```

Parts 1 and 2 together take about 15 s. As a script it uses the `Agg` backend, prints results, and saves every figure to `figures/` next to the script. In a notebook the figures show inline and are saved too (`IN_NOTEBOOK` switches this behaviour). The README suggests a conda env called `enzyme-shell`.

**Only Part 1 runs by default.** The `if __name__ == "__main__":` block at the end calls `run_part1()`, and `run_part2()` is commented out. Uncomment it to also run Sections 9–10 (figures 9–15). Section 8 only builds the grid and has no run function. `run_part3()` does not exist yet.

## Tests

```bash
pytest
```

About 50 tests run in a couple of seconds. They're in `tests/`, one file per group of sections (`test_parameters.py` for Sections 1–2, `test_free_enzyme.py` for 3–4, `test_shell_transport.py` for 5–7, `test_radial.py` for 8–9, `test_external_mass_transfer.py` for 10). `conftest.py` imports `enzyme_shells` as a module and puts the slow solves in session-scoped fixtures. The script itself has no verification code apart from the Section 1 input-validation asserts, which it still has. Helpers used only for checking, such as `analytical_mm` (Lambert W) and `steady_first_order_profile`, live in the test files, not the script.

Run the tests after every change to the model. When a new section is built, its analytical, limiting-case and conservation checks go in a new `tests/test_*.py`, not in the script. Make sure a new test can fail: break the model on purpose and watch it fail. The Renkin limits at λ = 0 and 1 hold whatever the polynomial's coefficients are, so a mid-range value is needed as well.

Figures are named `figNN_<axes title>.png`. `save_figures()` numbers them in the order they are made, using a global counter, and builds the name from the first axes' title. So adding a figure renumbers everything after it, and changing a plot title renames its file.

## Script layout

Cells are jupytext "percent" format: `# %%` starts a code cell and `# %% [markdown]` starts a heading cell. Sections are numbered and grouped into parts:

| Part | Sections | State |
|---|---|---|
| 1 | 1 Parameters · 2 Derived parameters · 3 Free-enzyme Michaelis–Menten · 4 Its verification (now only a pointer to `tests/`) · 5 Pore geometry and Renkin hindrance · 6 Well-mixed shell interior · 7 Dimensionless analysis (φ, Da, Bi) | Done, run by `run_part1()` |
| 2 | 8 Radial finite-volume grid (building blocks only) · 9 Transient reaction–diffusion (`solve_ivp`, sparse Jacobian) · 10 External mass transfer (Kolmogorov/Sherwood `kL`) | Done, run by `run_part2()` (off by default) |
| 2 | 11 Cofactor and product inhibition · 12 Temperature | Comment-only to-do lists |
| 3 | 13 Leaching · 14 Pore blockage · 15 Repeated batch · 16 Numerical verification · 17 Parameter estimation · 18 Sensitivity · 19 Pore design optimization · 20 Final figures | Comment-only to-do lists |

The to-do comments in Sections 11–20 are the team's plan for each section. Build each new section to that plan, then add a `run_sectionN()` and hook it into a `run_partN()`, as Sections 8–10 do.

## Conventions in the code

- **SI units throughout.** Concentrations are mol/m³, which is the same as mM (the printed output says mM). Lengths are in m, so the shell radius is `29.0e-9`.
- All parameters are module-level globals in Section 1, each with a units comment and a note such as `assumed` or `provisional`. Functions read these globals as default arguments (for example `build_radial_grid(radius=R_inner, n_cells=N_cells)`). Changing a value in Section 1 affects everything after it.
- The free-enzyme and encapsulated cases must have the same total catalytic capacity (`Vmax_shell * V_lumen_total == Vmax_free * V_reactor`). `test_parameters.py` checks this. Keep it true so the comparison stays fair.
- Each new model is checked against an analytical or simpler result before it's used: integrated Michaelis–Menten (Lambert W, plus a `brentq` check), the φ→0 and large-φ limits, and the radial model against the well-mixed one. These checks are tests in `tests/`. Keep doing this.
- Functions are each preceded by a one-line comment saying what they compute, and they raise `ValueError` on non-physical inputs (negative radius, porosity > 1).
- Line endings are LF.

## Editing: keep the script and notebook paired

Edit the `.py` file. Then rebuild the notebook from it:

```bash
jupytext --sync enzyme_shells.py
```

Jupytext keeps whichever file changed most recently. If someone has edited the `.ipynb` in VS Code or JupyterLab, sync **before** editing the `.py`, or their edits are lost. Leave the jupytext YAML header at the top of the `.py` alone. Only the `.py` is committed, so anything that exists only in the notebook isn't in git.

## Numbers to keep in mind

With the default parameters (from a run on 2026-12-04):

- The geometry-derived shell permeability, about 2 × 10⁻³ m/s, gives η ≈ 1. Only the low test value `P_shell = 5e-9` m/s (η ≈ 0.93, Da ≈ 0.63) shows any shell limitation. The critical permeability is about 3 × 10⁻⁹ m/s.
- Internal diffusion doesn't matter (φ ≈ 6 × 10⁻⁴) and nor does the external film (Bi ≈ 10⁻⁷, Sh ≈ 2).
- Conversion over a 1 h batch is only about 3.8%, because `N_shells = 1e15` in 1 L gives little enzyme.

Many parameters are still marked provisional. The README's "Use of AI" table says the references and ranges still need checking against the original papers. Don't treat them as verified.

## AI use is logged

The README has a **Use of AI** table, and the team adds a row each time an AI tool is used on the project (date, tool, what for, how it was checked). If you make a substantial contribution, remind the user to add a row. Don't add one silently.


## Update this file
Keep the CLAUDE.md up to date as things change.
