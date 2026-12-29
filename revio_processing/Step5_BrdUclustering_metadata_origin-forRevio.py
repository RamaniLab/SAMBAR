import os  
import glob  
import pickle  
import numpy as np  
import scanpy as sc  
import pandas as pd
import pysam


class AllResiduals:
    def __init__(self):
        self.zmws = None
        self.A_forward_resid = None
        self.A_reverse_resid = None
        self.T_forward_resid = None
        self.T_reverse_resid = None
        self.C_forward_resid = None
        self.C_reverse_resid = None
        self.G_forward_resid = None
        self.G_reverse_resid = None


def dict_to_dataframe(zmw_dict, brdu_clusters_yes, brdu_clusters_maybe, watson_yes, crick_yes):
    data = {
        'sample_cell_zmw': [],
        'cluster': [],
        'brdu': [],  # New column for brdu
        'strand': [],  # New column for which strand has brdu
    }

    for cluster_number, zmw_list in zmw_dict.items():
        for zmw in zmw_list:
            data['sample_cell_zmw'].append(zmw)
            data['cluster'].append(cluster_number)
            
            # Set brdu to "yes", "maybe", or "no" based on the cluster number
            if cluster_number in brdu_clusters_yes:
                data['brdu'].append("yes")
            elif cluster_number in brdu_clusters_maybe:
                data['brdu'].append("maybe")
            else:
                data['brdu'].append("no")
                
            # Determine the strand based on the cluster number
            if cluster_number in watson_yes:
                data['strand'].append("watson")
            elif cluster_number in crick_yes:
                data['strand'].append("crick")
            else:
                data['strand'].append("no_brdu")

    df = pd.DataFrame(data)
    return df

# Function to find the appropriate BAM file given the directories, sample, and cell
def find_bam_file(directories, sample, cell):
    for dir_path in directories:
        if cell in dir_path:
            # Search for a BAM file in the directory that contains the 'sample' string
            for file_name in os.listdir(dir_path):
                if file_name.endswith(f'--{sample}_aligned.bam'):
                    return os.path.join(dir_path, file_name)
    return None

# Function to process BAM files and output metadata per "sample--cell" combination
def storealignmenttags_percluster(directories, zmw_cluster_df, output_metadata_path):
    # Extract "sample--cell" and "zmw" from "sample_cell_zmw" column
    zmw_cluster_df[['sample_cell', 'zmw']] = zmw_cluster_df['sample_cell_zmw'].str.rsplit('--', n=1, expand=True)
    
    # Group by the "sample--cell" combo
    sample_cell_groups = zmw_cluster_df.groupby('sample_cell')
    
    # Iterate over each "sample--cell" group
    for sample_cell, group_df in sample_cell_groups:
        sample, cell = sample_cell.split('--')
        
        # Find the appropriate BAM file for the given sample and cell
        bam_path = find_bam_file(directories, sample, cell)
        if bam_path is None:
            print(f"No BAM file found for sample {sample} in cell {cell}. Skipping.")
            continue
        
        zmw_ids = []
        read_names = []
        cigars = []
        read_starts = []
        read_ends = []
        ccs_lengths = []
        edit_distances = []
        cluster_numbers = []
        sample_names = []
        brdu_statuses = []
        strands = []
        brdu_counter = 0

        # Convert the ZMW column to an INTEGER set for fast lookup
        group_df['zmw'] = group_df['zmw'].astype(int)
        zmw_set = set(group_df['zmw'])

        with pysam.AlignmentFile(bam_path, "rb") as bam:
            for read in bam:
                if read.is_unmapped:
                    continue

                # Get the zmw (hole) number
                zmw_id = read.get_tag("zm")

                # Get the read name (unique per read)
                read_name = read.query_name
                read_names.append(read_name)

                # Get the alignment details (cigar string)
                cigar_string = read.cigarstring
                cigars.append(cigar_string)

                # Get the read start position
                read_start = read.reference_start
                read_starts.append(read_start)

                # Get the read end position
                read_end = read.reference_end
                read_ends.append(read_end)

                # Get the CCS length (qe - qs)
                ccs_length = read_end - read_start
                ccs_lengths.append(ccs_length)

                # Get the edit distance (using the 'NM' tag)
                edit_distance = read.get_tag("NM")
                edit_distances.append(edit_distance)
                
                # Check if the zmw_id is in the current group
                if zmw_id in zmw_set:
                    #print("zmw found")
                    row = group_df[group_df['zmw'] == zmw_id].iloc[0]
                    cluster_number = row['cluster']
                    sample_name = sample
                    brdu_status = row['brdu']
                    if brdu_status == 'yes': 
                        brdu_counter += 1
                    strand = row['strand']
                else:
                    # If zmw_id is not found, assign None
                    cluster_number = None
                    sample_name = None
                    brdu_status = None
                    strand = None
                
                # Append zmw_id along with other details
                zmw_ids.append(zmw_id)
                cluster_numbers.append(cluster_number)
                sample_names.append(sample_name)
                brdu_statuses.append(brdu_status)
                strands.append(strand)

        # Create a DataFrame for the current "sample--cell"
        data = {
            "ZMW_ID": zmw_ids,
            "Read_Name": read_names,
            "CIGAR": cigars,
            "Read_Start": read_starts,
            "Read_End": read_ends,
            "CCS_Length": ccs_lengths,
            "Edit_Distance": edit_distances,
            "Cluster_Number": cluster_numbers,
            "Sample_Name": sample_names,
            "BrdU_Status": brdu_statuses,
            "Strand": strands
        }

        df = pd.DataFrame(data)
        #print(df)
        print('BrdU total: ', sample, brdu_counter)
        
        # Use the sample name as the base_name for the output file
        output_file = f"{output_metadata_path}metadata_all_{sample}_{cell}.csv"
        df.to_csv(output_file, index=False)

#load clustering results pickle

output_dir = '/path/to/results/YOUR_RUN_NAME/output/YOUR_CLUSTERING_NAME/'
clustering_results_file = 'YOUR_CLUSTERING_NAME.pkl'

# Load the clustering results from the pickle file
with open(output_dir + clustering_results_file, 'rb') as f:
    clustering_results = pickle.load(f)

#print(clustering_results['clusters'])

# Print the first 10 keys
#first_10_keys = list(clustering_results['cluster_zmw'].items())[:10]
#print(first_10_keys)

# FILL IN from the Step4 cluster plots, e.g. brdu_clusters_yes = ['1', '2']
brdu_clusters_yes = ['2','5','6','7']
brdu_clusters_maybe = []
watson_yes = ['6','2']  # signal on reverse Ts
crick_yes = ['7','5']   # signal on forward As

if not (brdu_clusters_yes and watson_yes and crick_yes):
    raise SystemExit("Fill in the BrdU cluster numbers from the Step4 plots first.")

# Call the function
df = dict_to_dataframe(clustering_results['cluster_zmw'], brdu_clusters_yes, brdu_clusters_maybe, watson_yes, crick_yes)
print(df)

# Extract the sample name before '--' from the 'cluster_zmw' column
df['sample_name'] = df['sample_cell_zmw'].str.split('--').str[0]
df['cell'] = df['sample_cell_zmw'].str.split('--').str[1]
df['zmw'] = df['sample_cell_zmw'].str.split('--').str[2]

# Optionally, save the DataFrame to a CSV file
df.to_csv(output_dir + "BrdU_status_YOUR_CLUSTERING_NAME.csv", index=False)

bam_directories = [
    "/path/to/results/YOUR_RUN_NAME/ccs_split/ccs_align/"
]

brdu_cluster_df_fin = output_dir + "BrdU_status_YOUR_CLUSTERING_NAME.csv"

zmw_cluster_df = pd.read_csv(brdu_cluster_df_fin)

storealignmenttags_percluster(bam_directories, zmw_cluster_df, output_dir)