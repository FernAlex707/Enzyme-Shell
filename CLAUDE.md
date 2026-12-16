# Enzyme-Shell

A student course project for CHME 5137 (Modeling). It compares free alcohol dehydrogenase (AdhD) with AdhD packed inside the P22 protein shell, used as a reusable catalyst in a repeated-batch reactor that oxidizes ethanol with NAD⁺ (reversible, pH 8.8). The question: when is encapsulation worth it, and does the shell's pore design matter? GitHub: `FernAlex707/Enzyme-Shell`.

Read [README.md](README.md) first: it has the question, the input/physics/output table, the uncertain-parameter ranges and the team's split of work. The write-up is `report.tex` (with `references.bib`). [ROADMAP.md](ROADMAP.md) is the original plan and is out of date in places.

## Files

- `enzyme_shells.py`: **the whole model, in one ~1,200-line script**, including its 18 verification tests (the `test_` functions just before the Run section).
- `enzyme_shells_annotated.ipynb`: the same code with a written explanation before each step. A hand-maintained copy, **not** jupytext-paired: a code change in the script must be copied here by hand. Tracked through an exception in `.gitignore`.
- `enzyme_shells.ipynb`: the jupytext-paired notebook of the script (`formats: ipynb,py:percent`). Git-ignored; create it with `jupytext --sync enzyme_shells.py`.
- `tests/`: `test_model.py` collects every `test_` function from the script so `pytest` runs them; `conftest.py` puts the project root on the path.
- `figures/`: PNGs and CSVs the script writes. The PNGs are tracked because `report.tex` includes them (`\graphicspath{{figures/}}`); the CSVs are ignored.
- `requirements.txt`: numpy, scipy, matplotlib, pytest, plus jupytext ≥ 1.17.3, jupyterlab and ipykernel.

## Running it

```bash
python enzyme_shells.py          # all three parts, about 1–2 minutes, writes figures/
python enzyme_shells.py --test   # the 18 tests, a couple of seconds
pytest                           # the same 18 tests through pytest
```

As a script it uses the `Agg` backend; in a notebook figures show inline (`IN_NOTEBOOK` switches this).

## Script layout

Jupytext "percent" cells: `# %%` starts a code cell and `# %% [markdown]` a heading cell.

| Part | Sections |
|---|---|
| 1 | 1 Parameters (`BASE`, `P_(**overrides)`) · 2 Shell transport, reversible rate law and exact batch solver · 3 Free-enzyme performance (sets the batch time) |
| 2 | 4 Shell design search (`select_design()` → `DESIGN`) · 5 Free vs encapsulated first cycle · 6 Break-even analysis (Γ, k<sub>cat</sub> ratio, free-enzyme retention) |
| 3 | 7 Repeated cycles (TTN, operational half-life) · 8 Temperature · 9 Sensitivity analysis (OAT + Sobol, Sets A and B) · 10 Analytical vs numerical checks |

Each section has a `run_sectionN()`; `run_part1/2/3()` call them, and the `__main__` block runs all three parts.

## Conventions in the code

- **SI units.** Concentrations are mol/m³ (= mM), lengths in m.
- Parameters are module-level constants in Section 1 plus the `BASE` dict. Pass changes through `P_(name=value)`, which rejects unknown names.
- Free and encapsulated cases have the same enzyme inventory and protocol; they differ only in kinetics ratios, thermal stability (Γ), retention per wash and shell transport. Keep it that way.
- New model pieces get an analytical, limiting-case or independent-solver check as a new `test_` function in the script. `tests/test_model.py` picks it up automatically. Make sure the test can fail.
- Figures are named `figNN_<axes title>.png`, numbered in creation order. Adding a figure or changing a title renames files that `report.tex` includes; check the `\includegraphics` lines afterwards.

## Known open issues

- Baseline: `BASE` uses `gamma=10.0`, `ret_free=0.80`. These are illustrative values that favour encapsulation; neither is measured. The report leads with the break-even thresholds (Section 6 of the script, including the single-advantage table) rather than with the baseline comparison. Set A of the sensitivity analysis holds both at these values.
- The ethanol K<sub>m</sub> is a 2,3-butanediol proxy (86.8 mM). A literature value of 4.36 mM lies outside the Set A range; the report discusses its effect as a limitation. The encapsulation ratios come from acetoin reduction (Patterson et al. 2012).
- Many parameters are estimates; don't treat them as verified.

## AI use is logged

The README has a **Use of AI** table, and the team adds a row each time an AI tool is used on the project. If you make a substantial contribution, remind the user to add a row. Don't add one silently.

## Update this file

Keep this CLAUDE.md up to date as things change.
