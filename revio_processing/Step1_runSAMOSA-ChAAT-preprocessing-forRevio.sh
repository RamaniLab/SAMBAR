#!/bin/bash
##need an environment that has lima and pbmm2 in it

# Revio reads come off the machine already in CCS format, so this script only demultiplexes (lima) and aligns (pbmm2).
# All you should need to change each time is the cell name, the path to your CCS bam and the reference file
# Double check to make sure your barcodes are in a fasta named "cell_name.barcodes.fasta"

# Define the base directory (no trailing /)
base_dir="/path/to/results"

# Define your cell name
cell_name="YOUR_RUN_NAME"

# Define the full path to the CCS bam from the Revio (must retain the kinetics tags, fi/ri)
ccs_bam="/path/to/revio_ccs.bam"

# Reference file - assuming you only have one amplicon in the cell, otherwise use loop at bottom of script
reference_file="reference.fa"

# Define the subdirectories relative to the base directory
subdirectories=(
    "$cell_name/"
    "$cell_name/ccs_split/"
    "$cell_name/ccs_split/ccs_align/"
)

# Loop through the subdirectories
for subdir in "${subdirectories[@]}"; do
    full_path="$base_dir/$subdir"
    
    if [ ! -d "$full_path" ]; then
        echo "Directory $full_path does not exist. Creating it..."
        mkdir -p "$full_path"
        echo "Directory $full_path created."
    else
        echo "Directory $full_path already exists."
    fi
done

echo "Activating Conda environment..."
conda activate samosachaat
#need an environment that has lima and pbmm2 in it
echo "Conda environment activated."

#run lima to demux
echo "Running lima command..."
lima --same --split-bam-named -j ${NSLOTS:-1} --log-level INFO "$ccs_bam"  "/path/to/barcodes/$cell_name.barcodes.fasta" "$base_dir/$cell_name/ccs_split/ccs.bam"

# Define input and output directories for alignment
input_dir="$base_dir/$cell_name/ccs_split/"
output_subdir="ccs_align"

# Iterate through the BAM files in the input directory and align each one to the reference fasta
for f in "$input_dir"/*.bam; do 
    # Define output directory and file path
    output_dir="$(dirname "$f")/$output_subdir"
    output_file="$output_dir/$(basename "${f%.bam}")_aligned.bam" #name ends in _aligned.bam, which Steps 2-5 look for
    
    # Define reference file path
    reference_file_path="/path/to/references/$reference_file"

    echo "Aligning file $f..."

    # Run pbmm2 align command
    pbmm2 align --preset CCS --sort -j ${NSLOTS:-1} --bam-index BAI --log-level INFO \
    "$f" \
    "$reference_file_path" \
    "$output_file"
done


