Curve-shape validation audit

Run in the existing code\svgrn folder:

    & "D:\Abhay\svgrn-env\Scripts\python.exe" -u .\validate_curve_shapes.py

Requires the matching test_curve_shapes.py (V2); both scripts are in
windows_curve_shape_validation.zip. Uses existing numpy/scipy/pandas/matplotlib.
This is CPU work; it does not train SVGRN or require the GPU.

Default input:
D:\AHSVGRN\figures\THREE_combined_figures
results\spaceexpress_f2_s18\shared_alignment

NEW output:
D:\AHSVGRN\figures\curve_shape_validation

The same two highest-ranked TFs per target (5-HT2alpha and Dop3), four
relationships total, are audited across dimensions 1–4. source_d remains
combined by the existing per-location arithmetic mean. Only the established
local-support masks and common coordinate ranges enter each comparison.
The code verifies input hashes and node/coordinate correspondence.

What it does

1. Fit each section's separate cubic regression spline along a shared
   dimension; examine the remaining residuals in original 2D spatial coordinates.
   Also show restricted shared-shape residuals, which may contain actual
   between-section shape differences. Estimate the noise covariance from the
   unrestricted residuals, not from those potentially contaminated residuals.

2. Build empirical semivariograms from unique unordered pairs: local neighbor
   pairs and random distant pairs. Show all directions, horizontal pairs and
   vertical pairs. These pairs overlap; pair counts are NOT independent sample
   sizes and do not provide confidence intervals for the covariance parameters.

3. Fit a stationary isotropic exponential covariance plus independent nugget:
   C(h) = spatial_variance * exp(-h / scale), for distinct locations.
   Fix total variance at the unrestricted residual sample variance; estimate
   nugget fraction and scale by fitting the empirical semivariogram equally
   across sufficiently populated distance bins. The practical range is
   -log(0.05)*scale, where the SPATIAL component falls to 5% of its initial value.
   This range and the tested block widths use original spatial-coordinate units.

4. Generate new Gaussian spatial errors on each section's actual layout,
   independently between sections. Impose the fitted positive-affine common
   curve as the TRUE simulation mean. Thus any raw test p<0.05 is a false
   positive under this particular simulation model.

5. Repeat with twice the fitted spatial covariance scale as a prespecified
   longer-range stress case. Total variance and nugget fraction are unchanged.
   Neither case reproduces all possible forms of real dependence.

6. For each case, generate 100 independent null data sets and apply the SAME
   offset-and-positive-scale-invariant test with 499 internal bootstrap draws
   and block multipliers 20, 30 and 40. Total: 16 curve cases x 2 noise-range
   scenarios x 100 null draws x 3 widths = 9,600 simulated hypothesis tests.
   This is a diagnostic of per-test raw-p calibration, NOT BH/FDR calibration.
   The 499-draw inner bootstrap is cheaper than the previous 4,999-draw result
   run; its minimum p is 0.002 and finite-bootstrap randomness is included.

Simulation details

Gaussian fields are sampled by FFT circulant embedding on a grid. Material
negative covariance eigenvalues cause increased padding; they are never
silently truncated. There is a four-million-grid-point cap. Failure to find
a positive embedding within the cap records unavailable simulations and does
not certify or silently replace their covariance. Actual cell locations are
snapped to their nearest grid point. Grid spacing is <=median cell spacing
and <=fitted scale/5; maximum snapping error is recorded. This is a declared
approximation at cell locations. Test measurements of known variances and
covariances verify the generator's implementation.

An independent 12-field ensemble compares simulated semivariograms against
the assumed model. This check is also noisy; it is saved for review.

What to inspect / send back

- residual_dependence_summary.csv: fitted scales, practical ranges, variogram
  mismatch, unresolved ranges, quadrant variance ratios, block widths, fitted
  correlations at a block-width distance and range/width ratios.
- calibration_summary.csv: false-positive counts/rates, 95% exact binomial
  intervals, number of attempted/valid/failed simulations, inflation flags.
- completion.json: scope completed, missing cases and simulation failures.

Each TG\TF\dimension_N folder contains clearly named PNGs:
TF__to__TG__dim_N__residual_dependence.png
TF__to__TG__dim_N__false_positive_rates.png

The first plot shows spatial residuals and semivariograms. Green dotted lines
mark tested block widths. The second plot shows false-positive rates with
95% binomial intervals, separately for fitted-range and doubled-range noise.
figure_manifest.csv indexes all PNGs. Underlying empirical/simulated
variograms, covariance model JSONs, FFT diagnostics and null_simulations.csv
are retained. Every PNG basename identifies its TF, TG, dimension and purpose.

Interpretation

A lower 95% binomial confidence limit ABOVE 5% flags likely inflation under
that simulated model. Intervals containing 5% are INCONCLUSIVE; they do not
prove calibration. With only 100 simulations, intervals can be broad. Flags
are descriptive diagnostics, not an additional multiple-testing procedure.
Poor covariance fits (relative RMSE >0.25), strong horizontal/vertical
differences, quadrant variance differences or unresolved ranges must be
reviewed before treating the fitted simulation as realistic. The RMSE cutoff
is a heuristic flag, not an established adequacy test. A width larger than a
practical range does not guarantee independence across neighboring blocks.

This audit does NOT establish population soldier/forager significance, account
for uncertainty in SVGRN training or alignment, reproduce cross-section error
dependence, validate top-TF selection, or calibrate joint BH false discoveries.
It conditions on one fitted covariance estimate per section and dimension;
parameter uncertainty, anisotropy, nonstationarity and non-Gaussian errors can
matter. It is never automatically labeled scientifically validated.
Do not select whichever block size produces the desired result.

Resume and progress

The command prints the TF, TG, dimension, covariance scenario and null draw
number, updating every ten simulations. Each completed draw is checkpointed
atomically. Repeat exactly the same command after interruption to resume.
Changing inputs, scripts or settings requires a NEW output directory. Rebuilt
diagnostic images may be regenerated on resume; completed tests are reused.
calibration_summary.partial.csv appears as cases finish. completion.json is
written only when the audit ends and explicitly reports any unavailable cases.
Estimated noise models that cannot be fitted are recorded in case_failures.csv.

Validation already performed locally

Ten unit/integration checks passed across the two scripts, including known FFT
covariance, analytic exponential-variogram recovery, dependence-pair integrity,
inflation reporting, memory-cap failure reporting, input matching, unique figure
names, end-to-end output and exact resume without duplicated simulation rows.
Actual f2/s18 validation must run on Windows, where the weights reside.

References for general methods, not a validation of this particular pipeline:
https://epubs.siam.org/doi/10.1137/17M1149730
https://onlinelibrary.wiley.com/doi/full/10.3982/QE1626
