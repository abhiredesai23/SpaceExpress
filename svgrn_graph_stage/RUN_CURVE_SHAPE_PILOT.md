Offset-and-amplitude-invariant curve-shape pilot (V2)

Run in the existing code\svgrn folder on Windows:
    & "D:\Abhay\svgrn-env\Scripts\python.exe" -u .\test_curve_shapes.py

Version: CURVE_SHAPE_PILOT_V2_AFFINE
Input figures: D:\AHSVGRN\figures\THREE_combined_figures
Alignment: results\spaceexpress_f2_s18\shared_alignment
NEW output: D:\AHSVGRN\figures\curve_shape_affine_pilot
The first pilot remains in curve_shape_pilot.
Dependencies: numpy, scipy, pandas, matplotlib. Use --figures-root if inputs are elsewhere.

Scope
Two top-ranked TFs each for 5-HT2alpha and Dop3: four relationships, four shared
dimensions each, 16 primary tests. source_d weights were averaged per location
by the plotting workflow; they are not separate biological replicates.
Uses all locally supported per-cell weights, not fitted E-plot points.
No SVGRN training or new alignment. Node IDs, coordinates and hashes are verified.

Every PNG/PDF has a distinct basename identifying TF, TG, sections and test:
    LOC408716__to__5-HT2alpha__f2_vs_s18__offset_and_scale.png
Each lives under TG\TF and has four rows (dimensions 1–4).
Left: baseline-adjusted curves, descriptive; amplitude retained.
Right: centered unit-RMS curves with the NEW exploratory normalized-shape p-value.

Outputs
figure_manifest.csv: each pair and its PNG/PDF path.
shape_test_summary.csv: normalized_shape_rms, p_spatial_bootstrap,
q_BH_pilot_primary, block diagnostics, null scale and test status.
block_size_sensitivity.csv: descriptive comparison between block sizes.
method.json: settings, input hashes and limitations.
completion.json: written only when all requested tests finish.
Per pair: shape_tests.csv, shape_test_curves.csv and bootstrap null distributions.

New null
    soldier(x) = offset + positive_scale * forager(x)
Shifts or positive vertical stretching alone are not shape changes. Changed
peak locations or slopes can be. Horizontal shifts and sign reversals are NOT
removed, because the shared coordinate has a fixed interpretation.

Use 15 fixed cubic B-splines with common knots. The common spline, two
intercepts and positive amplitude ratio form a nonlinear least-squares null.
The alternative has separate splines. Center and standardize each section's
response before fitting, making the procedure invariant to positive affine
transforms of either response. Profile the positive ratio with a 1D log-scale
search; withhold p-values for boundary or unidentified fits.

Statistic: mean squared difference of separately centered, unit-RMS fitted
curves on a common uniform grid. normalized_shape_rms is its square root.
Zero means identical normalized fits. Use bins with >=10 cells in BOTH
sections and require at least half the grid covered. Flag nearly flat curves
relative to response spread; do not report normalized p-values for them.

Bootstrap
Generate samples from the fitted positive-affine common-shape null, using
wild residual signs shared by spatial block within each section and tangent
design HC2 leverage adjustment. Refit each separate spline and REESTIMATE its
centering and RMS in EVERY draw. The statistic only uses separate normalized
curves: re-fitting the restricted model in each draw is unnecessary. This is
a NEW null distribution; V1's offset-only bootstrap is never reused.

Aggregate residual scores by block for efficient separate-spline refits,
equivalent to constructing each cell-level bootstrap sample.
499 repetitions, seed 42; minimum p=0.002. Primary block width is 20 times
median nearest-neighbor spacing per section; sensitivity width is 10 times.
Require >=20 occupied blocks per section and none containing >25% of cells.
These conditions do not prove block independence. Any unstable bootstrap
normalization withholds its p-value.

BH correction covers the 16 PRIMARY pilot tests only, not the sensitivity
calculations or all 618 pairs. If a primary test is not evaluable, BH values
are withheld. Selection of top TFs is not accounted for.

Limits
This is an exploratory adaptation, NOT an established SpaceExpress significance
test. Block independence, adequate spline approximation, and a well-identified
nonflat shared shape are assumptions. Vary block size and spline flexibility
before biological interpretation. The test conditions on inferred weights and
provisional coordinates, without propagating their uncertainty or separating
cell-composition effects. One section per condition cannot establish a
population soldier/forager effect. A large p-value is not proof of equivalence.

Validation
Six unit/integration tests cover positive-affine invariance, shifted/stretched
copies, changed patterns, flat/few-block guards, original offset-only behavior,
BH, node mapping, unique figure names and end-to-end output.
In 40 synthetic null pairs with known block-correlated noise and fourfold
rescaling, 3/40 had p<0.05; all 40 strong pattern alternatives were detected.
See curve_shape_affine_synthetic_validation.json. This small simulation is a
diagnostic, NOT proof of calibration for real SVGRN data.
The older curve_shape_synthetic_validation.json describes V1 only.

References (general bootstrap principles, not validation of this pipeline):
https://russell-davidson.research.mcgill.ca/articles/wild8-euro.pdf
https://journals.sagepub.com/doi/full/10.1177/1536867X19830877
https://stat.ethz.ch/R-manual/R-devel/library/mgcv/html/factor.smooth.html
