# Shared f2 / s18 coordinates and TF–TG weight comparisons

This update reuses the completed SVGRN fits and graph PKLs. It does not refit
SVGRN or run SpaceExpress differential-expression statistics. Copy the entire
contents of `windows_shared_alignment_update.zip` into the existing `code\svgrn`
folder, replacing matching code files. It contains no raw data or fitted results.

## 1. Start later on Windows

Open PowerShell and enter:

```powershell
cd "D:\AHSVGRN\data\project_comparebee-abhay-svgrn-analysis (1)\project_comparebee-abhay-svgrn-analysis\code\svgrn"
.\run_alignment_windows.cmd
```

The CMD launcher sets its working directory, reuses
`D:\Abhay\svgrn-env\Scripts\python.exe`, requires CUDA, and puts temporary files
on D:. Run one instance. There is one shared model for both sections, not eight
independent GPU fits. All 16,492 f2 and 16,220 s18 locations are retained.

Existing numeric packages should suffice. If an import is missing, install only
these numeric dependencies into the existing environment (this does not install
or replace PyTorch):

```powershell
& "D:\Abhay\svgrn-env\Scripts\python.exe" -m pip install -r .\requirements_alignment.txt
```

Both graph status files must already say `shortest_paths_ready`. This command
uses the existing f2 bridge as recorded. It does not rebuild either graph.

## 2. What runs and where it saves

Default directory: `results\spaceexpress_f2_s18\shared_alignment`.

1. Verify graph identities and shortest-path PKL checksums. Build reusable uint16
   distance maps on D: (about 0.51 GiB f2 and 0.49 GiB s18). PKLs are read as
   streams; no dense Python dictionary of all distances is loaded.
2. Read all cells from each section's source_d=02 expression partition. This is
   one expression reference per tissue, not a claim that the other versions are
   independent tissues. Preserve node/cell identities even when row orders differ.
3. Select a shared gene set and scale expression. Genes are inspected in blocks
   of 64, avoiding a dense all-gene pooled matrix. Inputs must be the existing
   nonnegative imputed expression. The Windows launcher uses `--hvg-input linear`: HVG
   dispersion moments are computed directly on supplied values, without an inverse-log
   exponential. No extra normalization/log transform is applied. For genuinely
   log-transformed inputs, override with `--hvg-input log`. A different layer can
   be selected with `--layer NAME`.
4. Train a shared SpaceExpress-style expression encoder: genes → 32 hidden units
   with BatchNorm/ReLU → 4 intrinsic coordinates. All cells are encoded every
   epoch. Each section contributes up to 65,536 uniformly sampled distinct cell
   pairs per epoch, not a subset of target cells. Maximum 10,000 epochs, early
   stopping after 100 epochs without improved fixed diagnostic-pair loss.
5. Export coordinates, matching/support diagnostics, and review plots. Training
   may finish earlier; the log prints actual seconds per epoch. No fixed runtime
   estimate is promised before a run on the Windows GPU.

Compared with upstream, the sampled L1 graph-distance KK loss is calculated only
for selected pairs. Tests verify loss and gradients against the upstream dense
formula. The training loss is mean-normalized, and early stopping uses a fixed
pair set. This is an adaptation, not a claim of identical upstream trajectories.

Files:

- `training.log`, `progress.json`: progress and timing.
- `last_checkpoint.pt`: model, optimizer, RNG states, and best model, saved every
  ten epochs and at completion. Repeat the identical command to resume; at most
  nine unsaved epochs are repeated. Original SVGRN fits are never restarted.
- `f2_coordinates.csv`, `s18_coordinates.csv`: original x/y, four shared intrinsic
  dimensions, a joint-PCA 2D display, and geometric support flag.
- `alignment_QC.png`, `embedding_overlay.png`: diagnostic maps.
- `correspondence.csv`: each candidate s18→f2 neighbor, distance, and weight.
- `anatomical_regions_template.csv`: section/node/original-coordinate rows with
  a blank region column. Fill using your mentor's annotations if available.
- `alignment_status.json`, `run_manifest.json`, `expression_preparation.json`:
  parameters, provenance, checksums, counts, and review status.

The intrinsic coordinates are four-dimensional, not registered anatomical x/y.
The joint-PCA plot is only a display of that embedding. Colors/overlap do not
by themselves establish correct anatomical correspondence. The two sections
must depict comparable anatomy; this cannot be guaranteed from their names.

Progress from another PowerShell window (first cd to code\svgrn):

```powershell
Get-Content .\results\spaceexpress_f2_s18\shared_alignment\progress.json
```

## 3. Review before differences

Inspect the original-coordinate QC, embedding overlay, local-support maps, and
correspondence table. Check that identifiable anatomical regions correspond,
including the f2 23-cell bridged component. If they do not, stop here and revise
alignment inputs/landmarks; increasing the support radius to force overlap is
not a fix. An unaligned embedding can still have low graph loss.

For stronger restriction, fill `anatomical_regions_template.csv` with consistent
region names for BOTH sections and save a separate copy. Nonblank matching
region names will be required for every interpolated neighbor when `--regions`
is supplied. Without labels, the comparison relies on your explicit review.
No script automatically declares the anatomy validated.

## 4. First weight comparison after review

```powershell
& "D:\Abhay\svgrn-env\Scripts\python.exe" -u .\compare_aligned_edge_weights.py --reviewed-alignment --pdf --output-dir "D:\AHSVGRN\figures\aligned_f2_vs_s18"
```

Default edge: **LOC410326 → LOC100577138**. Add `--tf NAME --tg NAME` for
another pair. To restrict to anatomical labels, append
`--regions "D:\PATH\reviewed_regions.csv"`.

For many edges, supply `--edges "D:\PATH\edges.csv"`, with unique `TF,TG`
columns. The existing `results\f2_by_source_d\spatial_comparison\all_edges_by_source_d.csv`
contains all modeled pairs and can be used after reviewing the initial example.
Making all 15,141 figures takes longer than the first example. This is optional;
no need to train a new embedding for each pair.

Matching uses all FOUR intrinsic dimensions. A cross-section neighbor must lie
within both sections' local kth-neighbor radii (default k=8), and its f2 endpoint
must have reverse support. Inverse-distance-squared weights are normalized
among accepted neighbors; exact coordinate matches take precedence. No accepted
neighbor means no comparison at that location. This is a conservative local
support diagnostic, not a formal anatomical overlap estimate or one-to-one cell
matching. The support factor is recorded and defaults to 1.0.

Each source_d version (02, 022, 038, 043) is compared separately through the same
mapping. Existing full plotting caches are validated/reused where available;
otherwise saved NPZs are read and validated. No invalid cells are silently skipped.
Original per-cell weights are retained unchanged.

Output per TG folder:

- One 12-panel figure per edge: four source_d rows × interpolated f2 weight,
  s18 weight, and **s18 minus f2**. All panels use s18 original spatial locations
  restricted to supported tissue. Weight panels share a full-range color scale;
  differences share a symmetric zero-centered scale.
- A CSV containing every supported comparison value and contributing-neighbor
  count; full neighbor IDs/weights are in `correspondence.csv` (region filtering,
  if used, is additionally saved by the comparison script).
- Checksummed completion metadata for resuming figure generation.
- `difference_summary.csv`: descriptive ranges, means, and fraction s18 higher.

Positive difference means higher inferred s18 weight. These are raw model-score
comparisons: separately trained model offsets can contribute. Four imputation
versions are not independent biological replicates. No significance, activation,
or repression claim follows from the sign. Keep interpretation exploratory.

## Validation performed before publication

Synthetic CPU tests cover dense-vs-sampled KK loss/gradient equality, HVG selection
against Scanpy 1.11.1, unsupported-tissue exclusion, exact matches, row-permuted
cell identities, signed subtraction, checkpoint resume, and completed-run reuse.
The actual f2/s18 expression and Windows CUDA execution are not available to the
Mac test runner, so this update is prepared/tested code, not a completed alignment.

Coordinate CSV checks use round-trip decimal parsing and an eight-float64-epsilon
tolerance. Cell IDs and node order must still match; real displacements and
nonfinite coordinates are rejected. The tolerance accommodates CSV serialization,
not anatomical movement. No graph or fitted weights are changed by this fix.

The launcher defaults to direct-value (`linear`) HVG selection for these imputed
partitions. This is an explicit adaptation of gene selection to the supplied
scale, not an automatic claim that the matrix contains raw counts. Both
sections use the same choice. Actual input minima/maxima and HVG method are
saved in expression_preparation.json. Only an unstarted run containing its
manifest/log may update settings in place; the previous manifest is retained.
Any run with expression arrays, distance caches, or model artifacts must use
a new output directory when changing settings.
