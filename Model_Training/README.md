# Amplicon methylation and accessibility models (PacBio)

`Step0_train_invitro_methylation_model.ipynb` trains the models that predict methylation at each A/T position of an amplicon (SVD encoding + neural network + per-site Student's t mixture) and call accessibility on single molecules (HMM). It finishes with test heatmaps of HMM calls on 500 reads from each control and, optionally, from one extra sample (for example chromatin).

Written for CCS 6.9.99 (Sequel II), or custom CCS for Revio (request from PacBio). It works with any PacBio sequencing chemistry, but controls should be re-sequenced and the models re-trained after major chemistry updates. Adapted from notebooks originally written by Camille Moore.

Once trained, the models are used in [Step 2](https://github.com/RamaniLab/SAMBAR/blob/main/main_processing/Step2_callMethylation_NN-HMM.py) of the SAMBAR pipeline to process samples.

## Requirements

Create the environment the notebook was developed and tested in (Python 3.9, TensorFlow 2.10, NumPy 1.23):

```
conda env create -f environment.yml
conda activate HMMv2
```

It lists only what the notebook needs, pinned to the versions it was developed with. Importing TensorFlow prints warnings; these are fine.

Keep NumPy below 2.0: `smm` 0.1.5 uses `np.infty`, which NumPy 2 removed.

With TensorFlow 2.10, `model.save('....keras')` writes a SavedModel folder named `methylation_NNmodel.keras`, not a single file. Newer Keras versions write one file.

## Inputs

- A reference FASTA containing one sequence.
- Aligned CCS BAM files with `fi`, `ri`, `np` and `zm` tags ([how to make them: Step 1](https://github.com/RamaniLab/SAMBAR/blob/main/main_processing/Step1_runSAMOSA-ChAAT-preprocessing.sh)): one methylated (positive) control and one unmethylated (negative) control.

## Running

1. Edit the settings cell (Section 1.1): paths, control names, options and `TRAINING_TAG`. Use a new tag (for example the date) for each training: models, residuals and graphs go in subfolders with that name, so earlier trainings are never overwritten. Keep the same tag to resume. A slow step stops with an error, before it starts, if its output already exists.
2. Run Sections 1 to 3. `APPLY_QC_FILTER` is on by default and drops reads that align poorly (under 81% of the reference covered, or under 85% of read bases aligned); set it to `False` to keep all reads. Fitting the mixture models (Section 3.4) uses all available CPU cores and has taken about 6 hours for around 3000 sites.
3. To resume over several days, use the `LOAD_MODELS_FROM`, `LOAD_RESIDUALS_FROM` and `LOAD_SMM_FROM` settings. Each is `None` (run the step), `'auto'` (load from this run's output folders if the files are there, otherwise run it) or a folder to load from. For example, set all three to `'auto'` and re-run the notebook to pick up where an earlier session stopped.
4. Choose informative sites (Section 4). The limits are at the top of that cell: `MIN_MEAN_DIFF`, `MIN_DFRAC`, `MAX_NEG_FRAC` and `MIN_POS_FRAC` (set the last two to `None` to switch them off). With `EXCLUDE_GATC = True` (the default), A/T positions in GATC sites are never used. The cell prints the percentage of sites dropped and why, and plots where along the reference they are. The defaults usually drop 5 to 10% of sites. After changing a limit, re-run that cell and then Sections 5 and 6.
5. Check `graphs/<tag>/HMM_test_heatmaps.png` (Section 6): the methylated control should be all accessible and the unmethylated control all inaccessible. The number of reads plotted is `N_TEST_READS`. To add a third panel, set `optional_bamPath` in the settings cell to the full path of a BAM (it can be in any folder).

Load the mixture model table only together with the residuals (and models) it was fit on: they must come from the same SVD and NN. The notebook stops with an error if the optional sample would need models that weren't loaded.

## Outputs

`<tag>` is your `TRAINING_TAG`.

| Location | Contents |
|---|---|
| `<results>/<run>/trained_models/<tag>/` | SVD, NN and mixture models (full and filtered) |
| `<results>/<run>/graphs/<tag>/` | QC plots, thresholding and dropped-site plots, test heatmaps |
| `<aligned CCS>/NNresid/<tag>/` | Control residuals |
