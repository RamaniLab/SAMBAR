import os
import glob
import pickle
import numpy as np
import matplotlib.pyplot as plt
import scanpy as sc
import pysam # Import pysam

# Define the most important class for this work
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

# Define file paths and directories
resultsDB = '/path/to/results/'
outputClustering = resultsDB + 'YOUR_RUN_NAME/output/YOUR_CLUSTERING_NAME/'
os.makedirs(outputClustering, exist_ok=True)

# Define the cells
cells = ['YOUR_RUN_NAME']
samples = ['sample_1', 'sample_2', 'sample_3', 'sample_4']

# Base directory for results
resids_dir_structs = []
bam_dir_structs = [] 

for cell in cells:
    if cell == 'OTHER_RUN_NAME':
        resid_path = resultsDB + 'OTHER_RUN_NAME/ccs_split/ccs_align/allNNresids/'
        bam_path = resultsDB + cell + '/ccs_split/ccs_align/' 
    else:
        resid_path = resultsDB + cell + '/output/all_resids/'
        bam_path = resultsDB + cell + '/ccs_split/ccs_align/'
    resids_dir_structs.append(resid_path)
    bam_dir_structs.append(bam_path) 

print(resids_dir_structs)
print(bam_dir_structs)

# Function to replace NaN values with 0
def replace_nan_with_zero(values):
    return np.nan_to_num(values, nan=0.0)

# Function for clustering a matrix
def cluster_mats(matrix, zmws, res=0.6, neighbors=15, min_cluster_percentage=0.05):
    mat = sc.AnnData(X=replace_nan_with_zero(matrix))
    sc.tl.pca(mat)
    sc.pp.neighbors(mat, metric='correlation', n_neighbors=neighbors)
    sc.tl.leiden(mat, resolution=res)

    clusters_raw = np.array(mat.obs['leiden'])
    total_data_points = len(clusters_raw)

    # 1. Calculate cluster sizes and percentages
    unique_clusters, counts = np.unique(clusters_raw, return_counts=True)
    cluster_sizes = dict(zip(unique_clusters, counts))
    cluster_percentages = {cluster: (count / total_data_points) * 100 for cluster, count in cluster_sizes.items()}

    # 2. Identify clusters to keep
    clusters_to_keep = [cluster for cluster, percentage in cluster_percentages.items() if percentage >= min_cluster_percentage]

    # 3. Create a mapping for new cluster IDs (optional but good practice for contiguous IDs)
    # This ensures that if you remove cluster '3', you don't have a gap in your cluster IDs
    # and the next cluster might become '3' or whatever the next available ID is.
    # We will re-assign based on the order of the remaining clusters
    old_to_new_cluster_id = {}
    new_cluster_counter = 0
    for old_id in sorted(clusters_to_keep, key=lambda x: int(x)): # Sort numerically to maintain some order
        old_to_new_cluster_id[old_id] = str(new_cluster_counter)
        new_cluster_counter += 1

    # 4. Filter and reassign clusters
    filtered_clusters = np.array(['-1'] * total_data_points, dtype=object) # Use '-1' or 'unassigned' for filtered out data
    valid_indices = []

    for i, cluster_id in enumerate(clusters_raw):
        if cluster_id in clusters_to_keep:
            filtered_clusters[i] = old_to_new_cluster_id[cluster_id]
            valid_indices.append(i)

    # 5. Prepare output (clusters and cluster_zmw) based on filtered data
    cluster_zmw = {}
    for i in valid_indices:
        cluster = filtered_clusters[i]
        zmw = zmws[i]
        if cluster not in cluster_zmw:
            cluster_zmw[cluster] = []
        cluster_zmw[cluster].append(zmw)

    # Optional: You might want to update mat.obs['leiden'] if you use mat later
    # mat.obs['leiden'] = pd.Categorical(filtered_clusters) # Needs pandas
    # Or simply return the numpy array
    return filtered_clusters, cluster_zmw

# Function to plot the means of each cluster and the proportions of each cluster
def plot_cluster_means_and_proportions(matrix, clusters, sample_name):
    unique_clusters, counts = np.unique(clusters, return_counts=True)
    proportions = counts / len(clusters) * 100

    for i in unique_clusters:
        subtst = matrix[clusters == i]
        if subtst.shape[0] == 0:
            print(f"Skipping cluster {i} — no data.")
            continue
        plt.figure(figsize=(8, 8))
        plt.plot(range(len(matrix[0])), np.nanmean(subtst, axis=0))
        plt.title(f'Cluster {i} ' + sample_name)
        plt.xlabel('Position (Forward As:Reverse Ts)')
        plt.ylabel('Mean Residual')
        plt.ylim(-1, 2)
        plt.savefig(outputClustering + sample_name + f"_cluster{i}" + ".png", bbox_inches='tight')
        plt.close()

    # Plot proportions
    plt.figure(figsize=(8, 8))
    plt.bar(unique_clusters, proportions)
    plt.xlabel('Cluster')
    plt.ylabel('Proportion (%)')
    plt.title('Proportion of Each Cluster')
    plt.savefig(outputClustering + sample_name + "_cluster_proportions.png", bbox_inches='tight')
    plt.close()

def concatenate_residuals_with_filter(data, bam_file_path, slice_start_base, slice_end_base, bam_filter_start_base, bam_filter_end_base, apply_nan_filter=False, max_nan_count=10):
    """
    Filters ZMWs based on read span in BAM (using separate start/end), then slices residuals,
    then applies NaN filter on the sliced region, and finally filters all-zero rows.
    
    Parameters:
    - data: an object with A_forward_resid and T_reverse_resid attributes
    - bam_file_path: Path to the aligned BAM file
    - slice_start_base: The 1-based genomic coordinate for the start of the region to slice residuals.
    - slice_end_base: The 1-based genomic coordinate for the end of the region to slice residuals.
    - bam_filter_start_base: The 1-based genomic coordinate for the start of the region a read must *cover* in BAM.
    - bam_filter_end_base: The 1-based genomic coordinate for the end of the region a read must *cover* in BAM.
    - apply_nan_filter: if True, rows with more than `max_nan_count` NaNs across sliced region are filtered out
    - max_nan_count: maximum number of NaNs allowed to keep a row
    
    Returns:
    - filtered_tot: sliced and filtered residual matrix
    - final_mask: boolean array of which rows were retained after all filters (relative to original_zmws size)
    - retained_zmws: list of ZMWs that passed all filters
    
    Raises:
    - FileNotFoundError: If the specified BAM file does not exist.
    - Exception: If no ZMWs remain after BAM filtering or NaN filtering.
    """
    full_A = data.A_forward_resid
    full_T = data.T_reverse_resid
    original_zmws = np.array(data.zmws) # Get original ZMWs from the residual data

    # Initialize a mask that will be updated with each filter
    current_mask = np.ones(full_A.shape[0], dtype=bool)

    # 1. Filter based on read start and end from BAM file
    zmws_in_bam_range = set()
    try:
        with pysam.AlignmentFile(bam_file_path, "rb") as bamfile:
            for read in bamfile:
                try:
                    zmw_id = read.get_tag("zm")
                    read_start = read.reference_start # 0-based
                    read_end = read.reference_end     # 0-based exclusive
                    #read_query = read.get_tag("qe") #decided not to use
                    
                    # Check if read covers the desired BAM filter region (1-based comparison)
                    if (read_start + 1) <= bam_filter_start_base and read_end >= bam_filter_end_base:
                        zmws_in_bam_range.add(zmw_id)
                except KeyError:
                    # Handle cases where 'zm' tag might be missing
                    continue
    except FileNotFoundError:
        raise FileNotFoundError(
            f"ERROR: BAM file not found at expected path: {bam_file_path}. "
            "Please ensure all required BAM files exist and paths are correct."
        )
    
    # Create a boolean mask based on the BAM filter
    bam_filter_mask = np.array([zmw in zmws_in_bam_range for zmw in original_zmws])
    current_mask = current_mask & bam_filter_mask
    
    # Apply the current mask to residuals and ZMWs
    A_filtered_by_bam = full_A[current_mask]
    T_filtered_by_bam = full_T[current_mask]
    zmws_filtered_by_bam = original_zmws[current_mask]

    # Raise error if no ZMWs passed the BAM filter
    if A_filtered_by_bam.shape[0] == 0:
        raise Exception(
            f"ERROR: No ZMWs remaining after BAM read span filtering "
            f"(requiring span {bam_filter_start_base}-{bam_filter_end_base}) "
            f"for file: {bam_file_path.replace('_all_resids.pkl', '')}. "
            "Consider adjusting 'bam_filter_start_pos'/'bam_filter_end_pos' or checking input data."
        )


    # 2. Slice the residuals using slice_start_base and slice_end_base
    slice_start_idx = (slice_start_base - 1) if slice_start_base is not None else 0
    slice_end_idx = slice_end_base if slice_end_base is not None else full_A.shape[1]

    A_sliced = A_filtered_by_bam[:, slice_start_idx:slice_end_idx]
    T_sliced = T_filtered_by_bam[:, slice_start_idx:slice_end_idx]

    # 3. Apply NaN filter on sliced region
    nan_filter_mask = np.ones(A_sliced.shape[0], dtype=bool) # Mask for current step
    if apply_nan_filter:
        sliced_concat = np.hstack((A_sliced, T_sliced))
        nan_counts = np.isnan(sliced_concat).sum(axis=1)
        nan_filter_mask = (nan_counts <= max_nan_count)
    
    A_filtered_by_nan = A_sliced[nan_filter_mask]
    T_filtered_by_nan = T_sliced[nan_filter_mask]
    zmws_filtered_by_nan = zmws_filtered_by_bam[nan_filter_mask]

    # Raise error if no ZMWs remain after NaN filtering
    if A_filtered_by_nan.shape[0] == 0:
        raise Exception(
            f"ERROR: No ZMWs remaining after NaN filtering (max_nan_count={max_nan_count}) "
            f"on sliced region ({slice_start_base}-{slice_end_base}) "
            f"for file: {bam_file_path.replace('_all_resids.pkl', '')}. "
            f"This occurred after filtering for BAM read span "
            f"({bam_filter_start_base}-{bam_filter_end_base}). "
            "Consider adjusting 'max_nan_count' or checking input data."
        )

    # 4. Concatenate and filter out all-zero rows
    concat_matrix = np.hstack((A_filtered_by_nan, T_filtered_by_nan))
    concat_matrix_nan_to_zero = np.nan_to_num(concat_matrix, nan=0.0) # Apply NaN to zero here

    nonzero_rows_mask = ~(np.all(concat_matrix_nan_to_zero == 0, axis=1))
    
    final_filtered_matrix = concat_matrix_nan_to_zero[nonzero_rows_mask]
    final_retained_zmws = zmws_filtered_by_nan[nonzero_rows_mask]

    # Reconstruct the final_mask relative to the original `full_A` size
    final_mask = np.zeros(full_A.shape[0], dtype=bool)
    
    # Get the indices of original_zmws that passed the BAM filter
    indices_passed_bam = np.where(bam_filter_mask)[0]
    
    # Get the indices (relative to indices_passed_bam) that passed the NaN filter
    indices_passed_nan_relative_to_bam = np.where(nan_filter_mask)[0]
    
    # Get the indices (relative to indices_passed_nan_relative_to_bam) that passed the nonzero filter
    indices_passed_nonzero_relative_to_nan = np.where(nonzero_rows_mask)[0]

    # Map back to original indices
    if len(indices_passed_bam) > 0 and \
       len(indices_passed_nan_relative_to_bam) > 0 and \
       len(indices_passed_nonzero_relative_to_nan) > 0:
        
        # Original indices that passed BAM filter
        temp_indices_1 = indices_passed_bam
        
        # Original indices that passed BAM and NaN filter
        temp_indices_2 = temp_indices_1[indices_passed_nan_relative_to_bam]
        
        # Original indices that passed all filters
        final_original_indices = temp_indices_2[indices_passed_nonzero_relative_to_nan]
        
        final_mask[final_original_indices] = True
    
    print(f"Total retained: {np.sum(final_mask)} / {len(final_mask)} rows")

    return final_filtered_matrix, final_mask, final_retained_zmws

# Define slice indices (for residual matrix)
slice_start_pos = 2307
slice_end_pos = 2897

# Define BAM filter indices (for read span)
bam_filter_start_pos = 8410 
bam_filter_end_pos = 10410

max_nan_count = 10
apply_nan_filter = True

# List to store concatenated residuals and corresponding unique ZMW identifiers
combined_matrix = []
combined_zmws = []

for idx, resid_path in enumerate(resids_dir_structs):
    pickle_files = glob.glob(os.path.join(resid_path, '*.pkl'))
    current_bam_dir = bam_dir_structs[idx] # Get the corresponding BAM directory

    for pickle_file in pickle_files:
        base_name = os.path.basename(pickle_file)

        if base_name.replace('_all_resids.pkl', '') not in samples:
            print("skipping: " + base_name)
            continue
            
        extracted_name = base_name.split('_all_resids.pkl')[0]
        # BAMs are named <run prefix>.<sample>--<sample>_aligned.bam
        matches = glob.glob(os.path.join(current_bam_dir, f"*--{extracted_name}_aligned.bam"))
        if len(matches) != 1:
            raise FileNotFoundError(f"Expected one BAM for {extracted_name} in {current_bam_dir}, found {matches}")
        current_bam_file = matches[0]

        key = f"{extracted_name}--{cells[idx]}"

        # Load data
        with open(pickle_file, 'rb') as f:
            current_resid_data = pickle.load(f)

        print(f"Loaded {pickle_file}")
        print(f"Attempting to use BAM: {current_bam_file}")

        # Filter and concatenate with distinct slice and BAM filter coordinates
        filtered_tot, mask, retained_zmws_from_filters = concatenate_residuals_with_filter(
            current_resid_data,
            current_bam_file, # Pass the BAM file path
            slice_start_base=slice_start_pos,    # Used for slicing residuals
            slice_end_base=slice_end_pos,      # Used for slicing residuals
            bam_filter_start_base=bam_filter_start_pos, # Used for BAM read span check
            bam_filter_end_base=bam_filter_end_pos,   # Used for BAM read span check
            apply_nan_filter=apply_nan_filter,
            max_nan_count=max_nan_count
        )
        
        # Only proceed if there are any reads left after filtering
        if filtered_tot.shape[0] > 0:
            print(f"Filtered and sliced {pickle_file}")

            # Get filtered ZMWs (now directly from the function's return)
            unique_zmws = [f"{key}--{zmw}" for zmw in retained_zmws_from_filters]

            # Store for clustering
            combined_matrix.append(filtered_tot)
            combined_zmws.extend(unique_zmws)

        # Release memory
        del current_resid_data
        print(f"Processed and released memory for {pickle_file}")

# Combine all filtered matrices
if len(combined_matrix) > 0:
    combined_matrix = np.vstack(combined_matrix)
else:
    print("No data left after filtering. Exiting.")
    exit() # Exit if no data remains

print(f"Ready to cluster")

# Perform clustering
clusters, cluster_zmw = cluster_mats(combined_matrix, combined_zmws, res=0.2, neighbors=10)

print(f"Clustering complete")

# Store the clustering results
all_clustering_results = {
    'clusters': clusters,
    'cluster_zmw': cluster_zmw
}

# Generate plots
plot_cluster_means_and_proportions(combined_matrix, clusters, sample_name="YOUR_CLUSTERING_NAME")

# Save the results
output_file_path = os.path.join(outputClustering, "YOUR_CLUSTERING_NAME.pkl")
with open(output_file_path, 'wb') as f:
    pickle.dump(all_clustering_results, f)

print(f"Clustering results saved to {output_file_path}")