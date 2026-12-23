Curve-shape pilot for f2 versus s18

Run from the existing code\svgrn folder on Windows:

    & "D:\Abhay\svgrn-env\Scripts\python.exe" -u .\test_curve_shapes.py

Default input: D:\AHSVGRN\figures\THREE_combined_figures
Default alignment: results\spaceexpress_f2_s18\shared_alignment
Default output: D:\AHSVGRN\figures\curve_shape_pilot
Requires only numpy, scipy, pandas, matplotlib (already used for the figures).
If your completed combined figures are elsewhere, pass --figures-root "D:\...".
The script reads combined_cell_weights.csv, not E_curve_values.csv.

Scope

Two highest-mean-weight TFs per TG for 5-HT2alpha and Dop3: four edges,
each tested along the four shared dimensions. 16 primary tests. The test
uses all eligible per-cell weights, averaged over source_d by the previous
plotting workflow. It does not fit new SVGRN networks or change those outputs.
No anatomical label requirement; results remain conditional on the provisional alignment.

Primary null

Forager and soldier share a fixed cubic regression spline, with separate
condition intercepts. Alternative: separate splines. The basis uses 15 cubic
B-splines on shared knots and least squares (an unpenalized finite-basis GAM).
This is a new inference fit, not the pyGAM smoothing fit displayed in E.
Its basis should be checked and, later, varied before final biological interpretation.

Subtracting a constant from either curve cannot change the statistic. Amplitude
changes ARE counted in this primary test. Scale-normalized curve distance is
also reported, descriptively only: it ignores offsets and positive rescaling.
No claim is made that the normalized-distance column has a significance test.
Nearly flat curves are flagged, rather than normalizing unstable tiny signals.

Statistic and resampling

Mean squared difference of uniformly centered fitted curves on a common
coordinate grid. Bins with fewer than ten observations in either section are
excluded from the statistic and curve display. At least half the evaluation
grid must have adequate common coverage. The spline is fitted using supported
cells within the overlapping coordinate range.

A restricted wild spatial-block bootstrap generates observations from the
shared-shape null fit, with one random sign per original-spatial-coordinate
block and HC2 leverage-adjusted residuals. Linear least-squares operations
permit fast aggregation of residual scores by block, equivalent to refitting
these fixed-basis splines for each bootstrap sample.

499 bootstrap repetitions, seed 42. Primary block width: 20 times the section's
median nearest-neighbor distance among eligible cells. Sensitivity: 10 times.
Each section uses its own width. At least 20 occupied blocks per section, with
no block containing more than 25% of its cells, are required to report p-values.
These thresholds do not prove independence between neighboring blocks. Try
larger widths if residual spatial dependence extends beyond the chosen blocks.

Outputs

shape_test_summary.csv: centered shape RMS, exploratory p_spatial_bootstrap,
block diagnostics, q_BH_pilot_primary, and descriptive normalized shape distance.
BH correction is across the 16 primary pilot tests only; sensitivity-size tests
are not included as extra primary hypotheses. If a primary test is not evaluable,
primary BH values are withheld. Selection of top TFs is not accounted for by BH.

block_size_sensitivity.csv: comparison between block sizes, a diagnostic only.
TG\TF\shape_comparison.png/pdf: four dimensions, with baseline-adjusted curves
on the left and scale-normalized descriptive curves on the right.
TG\TF\shape_test_curves.csv and shape_tests.csv: plotted values and results.
TG\TF\dimension_*_blocks_*_null.npz: bootstrap statistics, preserving auditability.
method.json: settings, input hashes, assumptions and references.
completion.json appears only after the pilot finishes.

Interpretation

Smaller p-values suggest a departure from shared shape under this spatial-block
model for the two sections. A large p-value is not proof that shapes are identical.
No population-level soldier/forager claim is supported by one section per condition.
The four source_d versions are not biological replicates. The test conditions on
inferred weights and coordinates and does not propagate fitting/alignment error.
It assumes dependence is sufficiently contained by blocks, and does not separate
cell-composition effects from regulatory-pattern changes.

Validation

Unit/integration checks cover vertical-shift invariance, changed patterns,
scale-normalized distance, near-flat curves, insufficient blocks, node mapping,
BH correction, and end-to-end figure output. In 40 additional synthetic null
pairs with known block-correlated noise, 2/40 were flagged at p<0.05; all 40
large changed-pattern examples were flagged. These limited synthetic diagnostics
are not proof of calibration for real SVGRN weights. The detailed values are in
curve_shape_synthetic_validation.json.

References

https://stat.ethz.ch/R-manual/R-devel/library/mgcv/html/factor.smooth.html
https://journals.sagepub.com/doi/full/10.1177/1536867X19830877
