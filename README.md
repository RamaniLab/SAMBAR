# SAMBAR

**S**trand **A**ware **M**ethylation & **B**rdU **A**ssay for **R**eplication

Scripts, notebooks, and methods for the SAMBAR study from the Ramani and Mattiroli labs.

## Repository contents

| Folder | Contents |
|---|---|
| `Model_Training/` | Step 0: notebook, environment file and README for training the methylation and accessibility models from control samples ([README](Model_Training/README.md)) |
| `main_processing/` | Initial sample processing and replication assignment for PacBio Sequel II data |
| `revio_processing/` | Steps 1 to 7 for PacBio Revio data: demultiplexing and alignment, methylation and accessibility calls, replication assignment, and IDLI input file generation ([README](revio_processing/README_Steps1-7.md)) |
| `downstream_analyses/` | Additional analyses covering both sequencing iterations |

The trained models are on FigShare, so you can run the processing steps without re-training.

## Data availability

- **Sequencing data:** deposited on GEO under accession [GSE318516](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE318516)
- **Additional files** (models, metadata): FigShare, DOI [10.6084/m9.figshare.31244806](https://doi.org/10.6084/m9.figshare.31244806)
