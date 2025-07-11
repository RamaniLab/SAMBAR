#!/bin/bash
##need an environment that has lima and pbmm2 in it

# All you should need to change each time for standard SAMOSA-ChAAT is the run name, cell number, cell name and the reference file
# Double check to make sure your barcodes are in a fasta named "cell_name.barcodes.fasta"

# Define the base directory (no trailing /)
base_dir="/wynton/group/goodarzilab/ramanilab/results/pacbio"

# Define the raw data directory
raw_dir="/wynton/group/goodarzilab/ramanilab/data/pacbio"

# Define run name
run_name="r64182_20250606_215846"

# Define cell number
cell_num="2_B05" #standard options 1_B03 2_B05 3_B07 4_B09

# Define your raw data prefix (the part before .subreads.bam)
raw_prefix="m64182_250608_105954"

# Define your cell name
cell_name="250606_HR_Mattiroli_Batch6_rpt2"

# Reference file - assuming you only have one amplicon in the cell, otherwise use loop at bottom of script
reference_file="pARS1_10kb_plasmid_linear.fa"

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

#first run ccs 
echo "Running ccs command..."
~/software/ccs_50x_mean_log --hifi-kinetics -j ${NSLOTS:-1} --log-level INFO "$raw_dir/$run_name/$cell_num/$raw_prefix.subreads.bam" "$base_dir/$cell_name/$cell_name.ccs.bam"

#next run lima to demux
echo "Running lima command..."
lima --same --split-bam-named -j ${NSLOTS:-1} --log-level INFO "$base_dir/$cell_name/$cell_name.ccs.bam"  "/wynton/home/ramani/hrichter/pipeline/barcodes/$cell_name.barcodes.fasta" "$base_dir/$cell_name/ccs_split/ccs.bam"

# Define input and output directories for alignment
input_dir="$base_dir/$cell_name/ccs_split/"
output_subdir="ccs_align"

# Iterate through the BAM files in the input directory and align each one to the reference fasta
for f in "$input_dir"/*.bam; do 
    # Define output directory and file path
    output_dir="$(dirname "$f")/$output_subdir"
    output_file="$output_dir/$(basename "$f")"
    
    # Define reference file path
    reference_file_path="/wynton/home/ramani/hrichter/pipeline/sampleReferences/$reference_file"

    echo "Aligning file $f..."

    # Run pbmm2 align command
    pbmm2 align --preset CCS --sort -j ${NSLOTS:-1} --bam-index BAI --log-level INFO \
    "$f" \
    "$reference_file_path" \
    "$output_file"
done


