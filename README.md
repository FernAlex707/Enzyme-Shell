Protein-Immobilized Enzymes in a Batch Reactor
CHME 5137 — Computational Modeling in Chemical Engineering
Northeastern University · Fall 2026
Alex Fernandez, Kamal Kamal, and Dileep Reddy

This project evaluates whether encapsulating alcohol dehydrogenase (AdhD) from Pyrococcus furiosus inside the P22 protein capsid improves its performance during repeated-batch ethanol oxidation. The model compares free and encapsulated AdhD under identical initial reaction conditions, accounting for intrinsic kinetics, thermal deactivation, enzyme recovery, and mass transfer.

The final report is available as [report.tex](report.tex), with its bibliography in [references.bib](references.bib). The original plan and timeline are retained in [ROADMAP.md](ROADMAP.md).
Summary of results
The numerical results described below are model predictions under specified assumptions, rather than experimentally measured improvements.
Protein shell design
Of 176 candidate configurations, 156 satisfied the design constraints for enzyme retention, open area, lumen crowding, and transport effectiveness. The selected P22 shell has the following properties:
Property	Value
Outer radius	29 nm
Wall thickness	4 nm
Pore radius	0.95 nm
Number of pores	60
Enzymes per shell	204
Open-area fraction	0.016
Lumen occupancy	0.353
Ethanol permeability	8.0 × 10⁻⁴ m/s
NAD(H) permeability	4.9 × 10⁻⁶ m/s
Ethanol Damköhler number	2.7 × 10⁻⁶
NAD(H) Damköhler number	4.5 × 10⁻⁴
Minimum transport effectiveness factor	0.9995
Mass transfer resistance is negligible for the selected geometry under the design conditions.
Repeated-batch performance
The baseline model uses a 1 L reactor at pH 8.8 with 10 mM ethanol and NAD⁺, a batch duration of 34 h, and ten consecutive reaction cycles. The illustrative recovery and stability assumptions are Γ = 10, 80% free-enzyme recovery per wash, and 100% encapsulated-enzyme recovery per wash.
Temperature	Free-enzyme TTN	Encapsulated-enzyme TTN	Encapsulated/free TTN
50 °C	10,179	14,047	1.38
65 °C	6,723	16,168	2.40
75 °C	3,655	15,245	4.17
Total turnover number (TTN) is expressed in moles of product per mole of initial enzyme. At 50 °C, encapsulation yields approximately 38% greater cumulative turnover despite its lower first-cycle conversion (0.0486 compared with 0.0666 for the free enzyme). With both stability and recovery advantages removed, the free enzyme instead yields approximately 56% greater turnover (17,399 compared with 11,172).

Break-even and sensitivity analysis
The break-even study identifies the improvement in thermal stability or enzyme recovery needed to offset the intrinsic kinetic penalty of encapsulation. With complete free-enzyme recovery, the required stability enhancement factor is approximately 3.0 at 60 °C, 1.7 at 70 °C, and 1.6 at 75 °C. At 50 °C, thermal stabilization alone is insufficient under the investigated conditions.

The Sobol analysis comprises 39,936 model evaluations: 15,360 for Set A (13 parameters) and 24,576 for Set B (22 parameters). The turnover number ratio and operating temperature exert substantially greater influence on the cumulative encapsulation advantage than shell geometry.

Main finding: Encapsulation can improve repeated-batch performance if the gains in thermal stability or enzyme recovery compensate for the reduction in intrinsic catalytic activity. Experimental measurements are needed to establish whether these improvements occur in practice.
Getting started
1. Get the code
git clone https://github.com/FernAlex707/Enzyme-Shell.git
cd Enzyme-Shell
2. Install the requirements
You need Python 3.10 or newer. The packages are listed in [requirements.txt](requirements.txt). Install them with conda or with pip.

With conda (make a separate environment for this project):
conda create -n enzyme-shell -c conda-forge python=3.12
conda activate enzyme-shell
conda install -c conda-forge --file requirements.txt
With pip (in a virtual environment):
python -m venv .venv
source .venv/bin/activate        # macOS/Linux; on Windows PowerShell use .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
3. Run the model
The whole model is in [enzyme_shells.py](enzyme_shells.py). Run it from the project folder:
python enzyme_shells.py
The full run typically takes a few minutes, depending on the system. It prints the results of each section and writes eleven figures (figNN_<title>.png) and some CSV tables into figures/. The PNGs in figures/ are committed, because the report includes them from there (\graphicspath{{figures/}}); the CSVs are not. If a change to the model changes a figure, rerun the script and commit the new PNGs together with the code.

Figures are numbered in the order they are made and named from their plot title, so adding a figure or changing a title renames files that report.tex refers to. Check the \includegraphics lines after such a change.
4. Run the tests
The model's 18 verification tests compare it with analytical solutions, limiting cases, and an independently implemented ODE integration. All 18 tests passed when the supplied Python script was checked. These tests establish numerical consistency rather than experimental validation. They are the test_ functions near the end of enzyme_shells.py, and there are two ways to run them:
pytest                          # uses tests/test_model.py, which collects them from the script
python enzyme_shells.py --test  # the same tests, without pytest
Run the test suite after every change to the model and before committing. A new test only has to be added to the script: tests/test_model.py picks up every test_ function automatically. Make sure a new test can fail by breaking the model on purpose once.
Group	What the tests check
Physical limits	Conversion is between 0 and the equilibrium conversion; the equilibrium satisfies K'; a long batch without deactivation reaches equilibrium
Solver	"The fast table-based batch solver agrees with solve_ivp; an ""encapsulated"" enzyme with free-enzyme kinetics, no transport resistance and equal stability and retention reproduces the free enzyme"
Analytical results	Initial rate against its closed form; lumen effectiveness factor against the Thiele solution; well-mixed lumen against the radial finite-volume model; activity decay and operational half-life; low-conversion cycle decay
Constants and trends	130 min half-life at 100 °C; Arrhenius reference value; conversion falls with cycle number and rises with enzyme loading; lower retention or stability never helps; the chosen shell meets every design constraint; the batch time reaches 90 % of equilibrium
Sensitivity analysis	The Sobol estimator reproduces the analytical Ishigami indices; sampled inputs remain within the Set A parameter ranges
5. Notebooks
- enzyme_shells_annotated.ipynb is the version to read. It has the same code as enzyme_shells.py, cell for cell, with a written explanation before each step. It is a separate copy, not synced: if you change the code in the script, copy the change into this notebook too, or say in the notebook which commit it matches.
- enzyme_shells.ipynb (not committed) is a plain notebook of the script, paired with it by jupytext. Create it with jupytext --sync enzyme_shells.py. The .py file uses the "percent" format: every # %% line starts a code cell and every # %% [markdown] line starts a text cell. In JupyterLab with jupytext installed, or in VS Code with the Jupytext Sync extension, saving either file updates the other. In any other editor, run jupytext --sync enzyme_shells.py after editing; jupytext keeps whichever file changed most recently, so sync before switching from one to the other.
Using the Jupytext Sync extension in VS Code
Jupytext Sync (extension ID caenrigen.jupytext-sync, source at jupytext/vscode-jupytext) is a front end for the jupytext command. It doesn't include jupytext itself, so complete step 2 first.
1. Install it. When you open the project folder, VS Code should offer to install the extensions it recommends (listed in [extensions.json](.vscode/extensions.json)): Jupytext Sync, plus Microsoft's Python and Jupyter extensions. Accept the offer. If you don't see it, run Extensions: Show Recommended Extensions from the Command Palette, or open the Extensions view (<kbd>Ctrl</kbd>/<kbd>Cmd</kbd>+<kbd>Shift</kbd>+<kbd>X</kbd>), search for jupytext-sync, and install Jupytext Sync, then install Python and Jupyter the same way.
2. Choose the project's Python. Run Python: Select Interpreter from the Command Palette (<kbd>Ctrl</kbd>/<kbd>Cmd</kbd>+<kbd>Shift</kbd>+<kbd>P</kbd>) and pick the enzyme-shell conda environment (or .venv). The extension looks for jupytext in that interpreter first, and then in any python on your PATH. To check what it found, run Jupytext: Locate Python and Jupytext. If it finds the wrong one, set jupytextSync.pythonExecutable in your settings to the full path of the environment's python.
3. Open the notebook. Open enzyme_shells.py, then run Jupytext: Open paired Notebook via Jupytext from the Command Palette. This creates the .ipynb if it doesn't exist and opens it in the notebook editor. You don't need Jupytext: Pair via Jupytext: the .py is already paired, because its header says formats: ipynb,py:percent.
4. Edit and save. Saving either file (<kbd>Ctrl</kbd>/<kbd>Cmd</kbd>+<kbd>S</kbd>) writes the change into the other. Save before you switch to the other file: VS Code won't reload a file that has unsaved edits.
If the files stop syncing, Jupytext: Show Logs shows what the extension ran and any errors. You can always fall back to running jupytext --sync in a terminal.

.gitignore excludes *.ipynb (except the annotated notebook), so the paired notebook never goes into git and only the .py counts: sync before you commit, or notebook-only edits are lost. If the paired notebook gets into a mess, delete it and run jupytext --sync enzyme_shells.py to rebuild it.

Commit from the command line, VS Code or GitHub Desktop rather than by uploading files on the GitHub website: web uploads ignore .gitignore.
6. Compile the report
Open [report.tex](report.tex) in Overleaf with [references.bib](references.bib) and the figures/ directory, or compile locally from the repository root using a complete LaTeX installation:
latexmk -pdf report.tex
Ensure that all figures and bibliographic citations resolve in the final PDF.
The system and the question
AdhD from Pyrococcus furiosus oxidizes ethanol with NAD⁺, reversibly, at pH 8.8:

Ethanol + NAD⁺ ⇌ Acetaldehyde + NADH + H⁺

Each batch runs for a fixed time; then the enzyme is washed, separated and reused with fresh substrate and cofactor. Free and encapsulated AdhD carry the same enzyme inventory and follow the same protocol. They differ in four ways only: the intrinsic kinetics (encapsulation changes k<sub>cat</sub> and K<sub>m</sub>), thermal deactivation (the shell may stabilize the enzyme by a factor Γ), the fraction of enzyme kept at each wash, and the shell's resistance to transport.

The question: under which conditions is it worth putting AdhD in a P22 shell for repeated batch use, and does the shell's pore design matter?

The model answers it in three parts:
1. Shell design. The design search evaluates two outer radii (28 and 29 nm), two pore counts (60 and 72), and 44 pore radii between 0.80 and 2.95 nm, with fixed wall thickness and enzyme loading. The constraints are enzyme retention (r<sub>pore</sub> < 0.9 r<sub>enzyme</sub>), transport effectiveness ≥ 0.99 for ethanol and NAD(H), open area ≤ 30%, and lumen occupancy ≤ 40%. For the selected design, both Damköhler numbers are below 5 × 10⁻⁴ and the minimum transport effectiveness is 0.9995.
2. Free against encapsulated. First-cycle conversion, conversion over repeated cycles, total turnover number and operational half-life, at 50 to 75 °C. A break-even analysis finds how much thermal stabilization Γ, or how much loss of free enzyme per wash, encapsulation needs to come out ahead.
3. Sensitivity. One-at-a-time and Sobol analyses (1024 base samples per set, bootstrap 95% confidence intervals) over 13 literature-bounded and operating parameters (Set A) and 22 parameters including additional assumed inputs (Set B).
Inputs → physics → outputs
Inputs	Physics	Outputs
Shell radius, wall thickness, pore radius, pore number, enzymes per shell	Pore permeability with Renkin hindrance; shell and external film (Sherwood correlation at the Kolmogorov scale) resistances in series; lumen reaction–diffusion (Thiele modulus, radial finite volumes)	Feasible shell designs and their constraint margins; Da and η for ethanol and NAD(H)
Initial ethanol and NAD⁺, number of shells, pH	Reversible two-substrate Michaelis–Menten rate law, consistent with the Haldane relation, with an apparent equilibrium constant K' = K<sub>eq</sub>/[H⁺]; inside a shell, a quasi-steady lumen concentration set by the shell's permeability	Conversion against time; equilibrium conversion
Temperature	Arrhenius k<sub>cat</sub>(T); first-order thermal deactivation k<sub>d</sub>(T) anchored to the 130 min half-life at 100 °C; shell stabilization Γ = k<sub>d,free</sub>/k<sub>d,enc</sub>	Conversion and turnover against temperature
Number of cycles, batch time, retention per wash	Enzyme activity carried from cycle to cycle (deactivation during the batch, loss at each wash)	Conversion per cycle, total turnover number, operational half-life, break-even Γ and retention
Uncertain parameter ranges (below)	Sobol variance decomposition (Saltelli S1, Jansen ST)	First-order and total sensitivity indices
Uncertain inputs
These are the ranges the sensitivity analysis samples (UNC_A and UNC_ASSUMED in Section 9 of the script). The sources for each value are in Section 1 of the script and in the report's parameter table.
Parameter	Range	Set
Temperature	25–75 °C	A
Initial ethanol, initial NAD⁺	5–50 mM each	A
Number of shells (1 L reactor)	3 × 10¹⁴ – 3 × 10¹⁵	A
Ethanol activity relative to 2,3-butanediol	0.001–0.01	A
Ethanol K<sub>m</sub> (2,3-butanediol proxy; ethanol-specific AdhD value unavailable in the literature consulted)	10–120 mM	A
k<sub>cat,enc</sub>/k<sub>cat,free</sub>	0.126–1	A
K<sub>m,enc</sub>/K<sub>m,free</sub>	0.197–1	A
pH	8.0–9.5	A
Enzymes per shell	175–250	A
Shell radius	28–32 nm	A
Pore radius	0.95–2.2 nm	A
Pores per shell	60–72	A
Activation energy E<sub>a</sub>	15–35 kJ/mol	B (assumed)
Deactivation energy E<sub>d</sub>	60–140 kJ/mol	B (assumed)
Thermal stabilization Γ	1–100	B (assumed)
Acetaldehyde K<sub>m</sub>	0.5–50 mM	B (assumed)
Pore tortuosity τ	1–3	B (assumed)
Ethanol diffusivity	0.6–1.23 × 10⁻⁹ m²/s	B (assumed)
Stirring rate	100–600 rpm	B (assumed)
Free-enzyme retention per wash	0.7–1.0	B (assumed)
Encapsulated-enzyme retention per wash	0.9–1.0	B (assumed)
Model limitations
- The literature-derived encapsulation kinetic ratios are based on acetoin reduction rather than ethanol oxidation. The ethanol kinetic parameters also include estimates and a proxy Michaelis constant.
- The stability enhancement factor, deactivation activation energy, and enzyme recovery fractions have not been measured for the investigated system. The baseline stability and recovery assumptions favor encapsulation.
- Cofactor regeneration and downstream separation costs are outside the scope of the model. The baseline equilibrium conversion is approximately 7.36%.
- P22 procapsid geometry is assumed constant up to 75 °C; results above this temperature are extrapolations.
- Lumen crowding is represented by a geometric constraint rather than explicit changes in enzyme activity or diffusivity. Separation of enzyme activity decay from shell transport is an approximation appropriate to the selected non-limiting geometry.
The model provides a comparative computational assessment, not an experimentally validated process design or a safety assessment.
Key references
The full list is in [references.bib](references.bib). The model rests mainly on these:
1. Machielsen, R.; Uria, A. R.; Kengen, S. W. M.; van der Oost, J. (2006). Production and characterization of a thermostable alcohol dehydrogenase that belongs to the aldo-keto reductase superfamily. Applied and Environmental Microbiology 72, 233–238. https://doi.org/10.1128/AEM.72.1.233-238.2006. Using it for: AdhD kinetics, its temperature dependence and its half-life at 100 °C.
2. Patterson, D. P.; Prevelige, P. E.; Douglas, T. (2012). Nanoreactors by programmed enzyme encapsulation inside the capsid of the bacteriophage P22. ACS Nano. https://doi.org/10.1021/nn300545z. Using it for: k<sub>cat</sub> and K<sub>m</sub> of encapsulated against free AdhD (measured for acetoin reduction, not ethanol oxidation).
3. Selivanovitch, E.; LaFrance, B.; Douglas, T. (2021). Molecular exclusion limits for diffusion across a porous capsid. Nature Communications. https://doi.org/10.1038/s41467-021-23200-1. Using it for: P22 pore sizes and what can cross the shell.
4. Saltelli, A.; Annoni, P.; Azzini, I.; et al. (2010). Variance based sensitivity analysis of model output. Design and estimator for the total sensitivity index. Computer Physics Communications. Using it for: Sobol indices.
Team and original division of responsibilities
The following areas were recorded in the original project plan; they do not necessarily describe every contribution to the final submission.
Person	Responsibility
Alex	Kinetics module (Michaelis–Menten → bi-bi, inhibition), free-enzyme validation
Dileep	Shell transport (Renkin, permeability, radial solver), numerical verification
Kamal	Literature and parameter table (values, units, sources), fitting
Everyone	Cycles, washing, blockage; sensitivity analysis and figures
Everyone	Weekly check of the parameter table and this README
Use of AI
The CHME 5137 AI-use policy encourages documented use of AI for the project. The following log retains the original entries and records subsequent assistance with the final report and repository documentation.
Date	Tool	What we used it for	How we checked it
Nov 2026	Claude (Anthropic)	Converted our roadmap PDF into a README	Compared section by section against the PDF
Nov 2026	Claude (Anthropic), with web search	Restructured the README into this plan; proposed the three references and first-pass parameter ranges; suggested treating the shell as a permeable boundary	Recorded follow-up: open each reference and confirm authors, title and every number we cite; redo the Da and φ estimates by hand
Dec 16, 2026	Claude (Anthropic, Opus 5.5)	Repository clean-up after the model rewrite: renamed the script to enzyme_shells.py, removed the (OLD) files, moved the figures into figures/, replaced the old test suite with one that runs the script's 18 tests, updated .gitignore, requirements.txt, this README and CLAUDE.md	Ran pytest and python enzyme_shells.py --test (18/18 pass), broke one constant on purpose to confirm a test fails, reran the full script and checked it writes the same eleven figure names report.tex uses. Recorded follow-up: read this README against the code and report
Dec 17, 2026	ChatGPT (OpenAI)	Assisted with report wording, technical explanations, LaTeX equations and tables, and revision of the abstract, mathematical and computational modeling sections, Results, Discussion, Conclusion, and appendices.	Compared revised material with the supplied report and checked preservation of figure/table structure and numerical results. The authors are responsible for final review of the equations, references, and claims.
Dec 17, 2026	ChatGPT (OpenAI), with Python execution	Checked the supplied model's numerical results, recalculated geometry, first-cycle and repeated-batch results, break-even thresholds, Sobol indices, and the alternative Michaelis-constant scenario; reran the 18 verification tests.	All 18 automated tests passed. Results were compared with the report. This constitutes AI-assisted numerical verification, not independent human verification or experimental validation.
Dec 17, 2026	ChatGPT (OpenAI)	Updated the README to reflect the completed project and document its results, reproducibility, limitations, and AI use.	Cross-checked the supplied code, report, and existing README.
The authors are responsible for the final code, report, parameter values, references, and scientific conclusions. AI-generated code used substantially as provided should be acknowledged at the relevant point in the source. Safety-related conclusions require independent human verification; unpublished or sponsor-restricted research data and undisclosed intellectual property must not be entered into commercial AI tools.
