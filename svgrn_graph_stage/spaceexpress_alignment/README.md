# SpaceExpress graph preparation for f2 and s18

This module isolates the graph/shortest-path preparation needed for comparing already fitted SVGRN weights. It does not run SpaceExpress differential expression or refit SVGRN.

## What was verified in upstream

Reference source: https://github.com/YeojinKim220/SpaceExpress

Pinned commit: `2d1100e373384dd8236233983edbce166a70139b` (MIT license, included here).

`src/SpaceExpress/utils.py:shortest_path` constructs an undirected, unweighted spatial k-nearest-neighbor graph, then saves a stream of pickle records shaped `{node_index: [[distances_to_all_nodes]]}`. These PKL files are generated from coordinates. They are not anatomical labels, shared coordinates, pretrained models, or gene/TF weights.

`src/SpaceExpress/spaceexpress.py:train_SpaceExpress_multi` learns a shared expression-to-intrinsic-coordinate encoder from the two sections and their shortest paths. The shared embedding adapter is now available in `run_spaceexpress_alignment.py`; see `RUN_SHARED_ALIGNMENT.md` for the Windows launcher, checkpoints, review, and weight-comparison commands. The downstream `spaceexpress_dse.py` statistical tests are separate and can be omitted. Independent embeddings or min-max scaling of x/y do not establish anatomical correspondence.

## First executable milestone

Place `prepare_spaceexpress_graphs.py` and this entire `spaceexpress_alignment` folder together in the existing Windows code/svgrn directory. The script reads the completed section partitions and their manifests; no PKL download is required.

```powershell
& "D:\Abhay\svgrn-env\Scripts\python.exe" -u .\prepare_spaceexpress_graphs.py --graphs-only
```

This fast first check writes `results/spaceexpress_f2_s18/f2` and `.../s18`, each containing:

- `knn_graph.npz`: sparse undirected binary graph.
- `nodes.csv`: node IDs and original x/y, once per spatial location.
- `cell_mapping.csv`: maps all four source_d versions' IDs and saved result indices to graph node IDs.
- `graph_components.csv`: component labels for checking tissue gaps.
- `graph_status.json`: graph parameters, source identity fingerprint and memory estimates.

Reference source_d defaults to `02`. The other three groups must have exactly the same unique spatial locations, although their row order can differ. Only then is one graph reused across versions. This avoids treating the four imputation versions as four independent copies of the tissue. The reference choice fixes node order, not an expression-averaging rule for the later embedding.

After the graph check, generate the shortest-path PKLs with the same command without `--graphs-only`:

```powershell
& "D:\Abhay\svgrn-env\Scripts\python.exe" -u .\prepare_spaceexpress_graphs.py
```

This adds `shortest_paths.pkl` under each section. It uses CPU only. `--chunk 32` limits distance working memory to 32 rows at a time instead of materializing a dense n-by-n matrix; the output still contains all n-by-n distances, so disk use and compute remain quadratic. A 16,492-cell dense float64 matrix would be about 2.03 GiB per section. Graph construction stays sparse and does not import igraph, Scanpy, PyTorch, rpy2, or R. Existing NumPy, SciPy, sklearn, pandas, and anndata are sufficient.

Default k selection tests 4 through 20 (bounded for tiny examples), taking the first connected graph. If none connects, the script flags `disconnected_graph_needs_review` and does not generate infinite-distance PKLs or silently bridge tissue gaps. Inspect the component CSV before changing `--k`. Artificially linking separate anatomical structures would change the interpretation of the intrinsic distances.

Completed PKLs are checksum-verified on rerun. Changing input coordinates, cell mapping, reference group or k requires a new output directory. Work goes through a partial file before publishing. Original SVGRN inputs/results are never changed.

## Shared-coordinate workflow

1. Review the real f2/s18 graph connectivity reports.
2. Run `run_alignment_windows.cmd` to fit the shared encoder using sampled graph-distance terms. Numerical tests verify its pair loss and gradients against the dense upstream formula. No SVGRN fits are repeated.
3. Verify anatomical correspondence with the available region labels/landmarks. Shared embedding coordinates alone are not proof of correct tissue alignment.
4. Define local support and restrict comparison to regions supported by both sections; do not extrapolate into missing tissue. Weight interpolation/matching must be explicit and saved.
5. Transfer each source_d's existing TF-TG weights through the same coordinate mapping and calculate soldier minus forager. Keep the four paired source_d comparisons separate; these are not four independent biological replicates.

No soldier-minus-forager map is produced by this first graph stage: `shared_coordinates_ready` remains false until a validated common coordinate mapping exists. Raw weight offsets across separately trained section models also require checking before biological interpretation of their difference. The initial edge for an end-to-end check is LOC410326 to LOC100577138.

Explicit two-component fallback (after reviewing the diagnostic plot):

    python prepare_spaceexpress_graphs.py --connect-components

This retains every location and connects the nearest pair between two components,
matching the upstream fallback for this case. The edge is one unweighted hop;
its physical gap is recorded in `bridge_edges.csv` and `graph_status.json`.
The original graph is retained as `knn_graph_before_bridge.npz`. This is a
modeling assumption, not evidence of anatomical continuity. Connected sections
reuse their verified shortest-path PKL. Repeat the flag on subsequent resumes.
