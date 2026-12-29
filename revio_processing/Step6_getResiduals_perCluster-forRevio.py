import os
import pickle
import numpy as np
import pandas as pd
import time
from tqdm import tqdm
import glob     
import scanpy as sc  
import pandas as pd
import pysam

###a little space for some global variables

input_dir = '/path/to/results/YOUR_RUN_NAME/output/YOUR_CLUSTERING_NAME/'
full_clustering_results_file = 'BrdU_status_YOUR_CLUSTERING_NAME.csv'

#set to a list of sample names (e.g. ['sample_1']) to process only those; None processes all samples
SAMPLES_TO_PROCESS = None

#use the full results file as the main data frame for processing
df = pd.read_csv(input_dir + full_clustering_results_file)

df['sample'] = df['sample_cell_zmw'].str.split('--', expand=True)[0]
df['cell'] = df['sample_cell_zmw'].str.split('--', expand=True)[1]
df['zmw'] = df['sample_cell_zmw'].str.split('--', expand=True)[2]

#use this subset to find all sample-cell combos for processing
unique_combos_df = df[['sample', 'cell']].drop_duplicates()

resid_dirs = [
    "/path/to/results/YOUR_RUN_NAME/output/all_resids/"
]

resid_output_dir = '/path/to/results/YOUR_RUN_NAME/output/YOUR_CLUSTERING_NAME/resids_for_rollingmeans/'

rolling_output_dir = '/path/to/results/YOUR_RUN_NAME/output/YOUR_CLUSTERING_NAME/rollingmeans/'


####don't put them anywhere else!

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

def extract_zmw(sample_cell_zmw):
    return sample_cell_zmw.split('--')[-1]

def find_residuals_file(directories, sample, cell):
    for dir_path in directories:
        if cell in dir_path:
            for file_name in os.listdir(dir_path):
                if file_name.endswith('.pkl') and sample in file_name:
                    return os.path.join(dir_path, file_name)
    return None

def load_residuals(file_path):
    with open(file_path, 'rb') as f:
        return pickle.load(f)


def process_residuals_across_samples(directories, unique_combos_df, df, output_dir):
    """
    Process residuals for multiple samples, grouping data by clusters and saving one dictionary per sample.

    Parameters:
    - directories: List of directories containing residuals files
    - unique_combos_df: DataFrame containing unique sample-cell combinations
    - df: Full DataFrame with sample-cell-zmw-cluster mappings
    - output_dir: Directory to save the output dictionaries
    """

    os.makedirs(output_dir, exist_ok=True)

    # Ensure 'sample_cell_zmw' is a string
    df['sample_cell_zmw'] = df['sample_cell_zmw'].astype(str)
    df['sample_cell'] = df['sample_cell_zmw'].apply(lambda x: '--'.join(x.split('--')[:2]))  # Extract sample--cell
    
    # Convert cluster column to int
    df['cluster'] = df['cluster'].astype(int)

    # Get unique sample names
    unique_samples = unique_combos_df['sample'].unique()

    for sample in tqdm(unique_samples, desc="Processing Samples"):
        if SAMPLES_TO_PROCESS is None or sample in SAMPLES_TO_PROCESS:
            sample_start_time = time.time()
            
            # Get all cells corresponding to this sample
            sample_cells = unique_combos_df[unique_combos_df['sample'] == sample]['cell'].unique()
    
            # Initialize a dictionary to store residuals per cluster for this sample
            cluster_data = {cluster: {'A_forward_resid': [], 'T_reverse_resid': []} for cluster in range(0, 10)}
    
            for cell in sample_cells:
                residuals_file = find_residuals_file(directories, sample, cell)
                if not residuals_file:
                    print(f"❌ No residuals file found for {sample} in cell {cell}, skipping...")
                    continue
            
                residuals_data = load_residuals(residuals_file)
            
                # Subset df for the given sample and cell
                subset_df = df[(df['sample'] == sample) & (df['cell'] == cell)]
            
                # Convert zmw to strings for consistency
                # Using .loc to avoid SettingWithCopyWarning, especially important if subset_df
                # is a slice of df.
                subset_df.loc[:, 'zmw'] = subset_df['zmw'].astype(str)
            
                # Create a lookup dictionary for zmw to cluster mapping
                zmw_to_cluster = dict(zip(subset_df["zmw"], subset_df["cluster"]))
            
                # Track how many ZMWs are found within the desired range
                found_count = 0
                # --- NEW: Track ZMWs outside the desired range ---
                outside_range_count = 0
                # --- END NEW ---
            
                # Iterate over residuals and assign to clusters
                for idx, zmw in enumerate(residuals_data.zmws):
                    zmw_str = str(zmw)  # Ensure consistency
                    if zmw_str in zmw_to_cluster:
                        cluster_value = zmw_to_cluster[zmw_str]
            
                        # Only process if the cluster_value is within the desired range (0 to 9)
                        if 0 <= cluster_value < 10:
                            found_count += 1
            
                            # Append residuals to appropriate cluster
                            cluster_data[cluster_value]['A_forward_resid'].append(residuals_data.A_forward_resid[idx])
                            cluster_data[cluster_value]['T_reverse_resid'].append(residuals_data.T_reverse_resid[idx])
                        else:
                            # --- NEW: Increment count for ZMWs outside the range ---
                            outside_range_count += 1
                            # --- END NEW ---
            
                print(f"✅ {found_count} ZMWs found for sample {sample}, cell {cell}")
                # --- NEW: Print count for ZMWs outside the range ---
                if outside_range_count > 0:
                    print(f"⚠️ {outside_range_count} ZMWs for sample {sample}, cell {cell} were outside the 0-9 cluster range and skipped.")
                # --- END NEW ---
            
            # cluster_data now holds residuals only for clusters 0-9
    
            # Save output dictionary for this sample
            output_file = f"{output_dir}{sample}_residuals_per_cluster.pkl"
            with open(output_file, 'wb') as f:
                pickle.dump(cluster_data, f)
            print(f"📁 Saved residuals for {sample} in {output_file} ({time.time() - sample_start_time:.2f}s)")

        else:
            print(f"Skipping sample: {sample}")

    print("🎉 All samples processed successfully!")


process_residuals_across_samples(resid_dirs, unique_combos_df, df, resid_output_dir)

