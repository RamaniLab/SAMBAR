# Processing Revio samples

Scripts for taking PacBio Revio CCS reads from a sequencing run to single-molecule methylation and accessibility calls, BrdU-based identification of replicated molecules, and HMM calls at several transition rates. Step 0 (`Step0_train_invitro_methylation_model.ipynb`, see its own README) trains the models that Steps 2, 3 and 7 use. The trained models used in the paper are deposited on FigShare (https://doi.org/10.6084/m9.figshare.31244806), so you can run Steps 1 to 7 without re-training.

| Step | Script | What it does |
|---|---|---|
| 1 | `Step1_runSAMOSA-ChAAT-preprocessing-forRevio.sh` | Demultiplexes the Revio CCS BAM (lima) and aligns each sample to the reference (pbmm2) |
| 2 | `Step2_callMethylation_NN-HMM_perSample_updatedJuly2026-forRevio.py` | Predicts methylation at every A/T with the trained SVD, NN and mixture models, then calls accessibility with the HMM |
| 3 | `Step3_getResiduals_forBrdUclustering-forRevio.py` | Extracts IPDs for all four bases on both strands and computes residuals with the per-base, per-strand models |
| 4 | `Step4_BrdUclustering_origin-forRevio.py` | Clusters molecules by their residuals across the origin region to find BrdU-labeled molecules |
| 5 | `Step5_BrdUclustering_metadata_origin-forRevio.py` | You assign clusters to BrdU yes/no and strand; writes per-read tables |
| 6 | `Step6_getResiduals_perCluster-forRevio.py` | Groups residuals by cluster for each sample |
| 7 | `Step7_variedt_forIDLI-forRevio.py` | Re-runs the HMM from Step 2 on all molecules at several transition rates (t), for IDLI |

## Before you start

**Placeholders.** Every path and name you need to change is at the top of each script (Step 7: the `DEFAULT_...` lines, or pass the paths on the command line). They are the same across scripts:

| Placeholder | Replace with |
|---|---|
| `/path/to/results/` | Folder that holds your run folder |
| `YOUR_RUN_NAME` | Name of your run folder (the "cell") |
| `/path/to/reference.fa` | Reference FASTA with one sequence |
| `YOUR_CLUSTERING_NAME` | Any name for the clustering output folder; it must be the same in Steps 4 to 6 |
| `sample_1` ... `sample_4` | Your sample names, exactly as they appear in the BAM file names |
| `YOUR_EXPERIMENT_NAME` | Free text, Step 3 |

Steps 5 and 6 find files by checking that the run name appears in the folder path, so keep `YOUR_RUN_NAME` in every path (as in the defaults).

**Sample lists.** The sample names are typed in three places that must agree: `target_samples` (Step 2), the list inside `process_bam_to_resid` (Step 3) and `samples` (Step 4). Step 6 has an optional `SAMPLES_TO_PROCESS` (`None` runs everything, or give a list such as `['sample_1']`). Step 7 runs every sample it finds unless you pass `--samples`.

**BAM file names.** Steps 2 to 5 expect aligned BAMs named `<prefix>.<sample>--<sample>_aligned.bam`, with the sample name between `--` and `_aligned.bam`. Step 1 adds the `_aligned` suffix to lima's names when it aligns, so its output already matches.

**Models.** Download the models from FigShare and set `trainedModel` (Step 2), `outputModels` (Step 3) or `DEFAULT_MODEL_DIR` (Step 7) to that folder. The model file names are typed into the scripts. If your files are named differently, for example because you trained your own with Step 0, edit the names:

- Step 2 and Step 7 use the methylation models trained on the control amplicon: the SVD (`...methylation_svdmodel.p`) and NN (`...methylation_NNmodel.keras`), the filtered mixture model (`smmfd_methyl_NNtrained_filtered_revio_*.npy`, `.csv`, `.pickle`), and the site and probability arrays (`bases_methylation_filtered_revio_*.npy`, `methylpreds_filtered_revio_*.npy`, `methylation_probs_filtered_revio_*.npy`). Step 7 only loads the last two.
- Step 3 loads one SVD and one NN model for each base and strand: `{A,T,C,G}_{forward,reverse}_svdmodel_revio_082025.p` and `..._NNmodel_revio_082025.keras`.

**Environments.**

- Step 1 needs an environment with `lima` and `pbmm2` (the script activates one named `samosachaat`; change the name to yours).
- Steps 2, 3 and 7 use the `HMMv2` environment from `environment.yml` (see the Step 0 README). TensorFlow warnings are fine.
- Steps 4 to 6 also import `scanpy` (Step 4 uses its Leiden clustering, which needs the Leiden dependencies) and `pysam`. `scanpy` is not in `environment.yml`; install it in the environment you use for these steps.

## Folder layout

```
<results>/<run>/
    ccs_split/                              lima output, one BAM per sample
        ccs_align/                          aligned BAMs (Step 1)
    trained_models/                         models (FigShare or Step 0)
    output/
        forHMM_nolengthfilter_zmwdict/      binarized methylation calls (Step 2)
        HMMv2_nolengthfilter_zmwdict/       HMM accessibility calls (Step 2)
        <sample>_HMM_nofilter_heatmap.png   heatmaps (Step 2)
        all_ipds/, all_resids/              IPDs and residuals (Step 3)
        <clustering name>/                  clustering, BrdU calls, per-cluster residuals (Steps 4-6)
        fullsample_HMM_variedt/             HMM calls at each t for all molecules (Step 7)
```

## Running

**Step 1: demultiplex and align.** Set `base_dir`, `cell_name`, `ccs_bam` (the full path to the CCS BAM from the Revio, which must keep the kinetics tags `fi` and `ri`), the reference file and the barcode FASTA location. The barcode FASTA must be named `<cell_name>.barcodes.fasta`. Revio reads already come off the instrument as CCS, so the script only runs `lima` and `pbmm2`.

**Step 2: methylation and accessibility calls.** Set `refFile`, `trainedModel`, `db6` (the aligned BAM folder), `outdir` and `target_samples`. Reads with fewer than 10 subreads are dropped. For each sample it saves the binarized methylation calls (`forHMM_nolengthfilter_zmwdict/<sample>_binarized.pickle`), the HMM output per molecule (`HMMv2_nolengthfilter_zmwdict/<sample>_nofilter_HMM.pickle`) and a heatmap of the first 5000 molecules.

**Step 3: residuals.** Set the paths at the top (`alignedCCS`, `outputIPD`, `outputResid`, `outputModels`) and the sample list inside `process_bam_to_resid`. It saves `all_ipds/<sample>_all_ipds.pkl` and `all_resids/<sample>_all_resids.pkl` (residuals for A, T, C and G on both strands).

**Step 4: cluster molecules.** Set the region settings for your reference near the bottom of the script: `slice_start_pos` and `slice_end_pos` (the part of the reference used for clustering, 1-based) and `bam_filter_start_pos` and `bam_filter_end_pos` (a read must cover this span to be used). The values in the script are for our reference; change them for yours. Molecules with more than `max_nan_count` missing positions are dropped. All samples are clustered together (PCA, nearest-neighbour graph, Leiden clustering); the Leiden resolution and number of neighbours are set in the `cluster_mats` call. It saves one plot of the mean residual along the region for each cluster (forward As followed by reverse Ts), a plot of cluster proportions, and `<clustering name>.pkl` with the cluster of every molecule.

**Step 5: assign BrdU clusters.** Look at the Step 4 cluster plots and fill in `brdu_clusters_yes`, `brdu_clusters_maybe`, `watson_yes` (signal on the reverse Ts) and `crick_yes` (signal on the forward As). The cluster numbers in the script are from our run, so replace them. The script stops if they are empty. It writes `BrdU_status_<clustering name>.csv` (cluster, BrdU status and strand for each molecule) and, for each sample, `metadata_all_<sample>_<run>.csv` with alignment details for every read (read name, CIGAR, start, end, length, edit distance) plus cluster, BrdU status and strand.

**Step 6: residuals per cluster.** Set the input and output folders. For each sample it writes `<sample>_residuals_per_cluster.pkl` to `resids_for_rollingmeans/`: a dictionary keyed by cluster number (0 to 9) holding the forward-A and reverse-T residuals of the molecules in that cluster. `rolling_output_dir` is set in the script but not used by it.

**Step 7: HMM at several transition rates.** Re-runs only the HMM step from Step 2, changing only the transition rate `t`, on every molecule in each `<sample>_binarized.pickle` that Step 2 wrote (no downsampling and no BrdU filtering). Set `DEFAULT_BASE_DIR` (the `output/` folder), `DEFAULT_MODEL_DIR` and `DEFAULT_REF` at the top, or give `--base_dir`, `--model_dir` and `--ref` on the command line. For each sample and each value in `--t_values` (thousandths; default `31 51 71 101`, since the `t = 1/1000` calls are the Step 2 output) it saves `fullsample_HMM_variedt/<sample>_HMMres_t<t>.pickle`, a dictionary of HMM calls along the reference for each molecule. Useful options:

- `--samples sample_1 sample_2` runs only those samples (default: all).
- `--overwrite` recomputes files that already exist (default: skip them).
- `--validate 200` first recomputes `t = 1/1000` for the first 200 molecules of each sample and checks they match Step 2's HMM file, and stops if they don't. It loads that whole file, so try it on a small sample first.

```
python Step7_variedt_forIDLI-forRevio.py --samples sample_1 --validate 200
```
