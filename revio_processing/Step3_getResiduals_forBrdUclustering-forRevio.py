import os
import re
import pickle
import numpy as np
import tensorflow as tf
from tqdm import tqdm
from Bio import SeqIO
from pysam import AlignmentFile
from scipy.sparse import csr_matrix, coo_matrix
from sklearn.decomposition import TruncatedSVD
from tensorflow import keras

resultsDB = '/path/to/results/' #location of results folder

cellName = 'YOUR_RUN_NAME' #change for the cell you're working on
experimentName = 'YOUR_EXPERIMENT_NAME' #change for your experiment - used for figure titles

# load in reference sequence
refFile = '/path/to/reference.fa' #change to full path of your reference fasta

for ir, record in enumerate(SeqIO.parse(refFile, 'fasta')):
    if ir > 0:
        raise InputError('Reference fasta has multiple entries')
    else: 
        print('Reference fasta loaded of length ' + str(len(record)) + 'bp')
    refseq = record.seq

#all these locations are subdirectories of cell-specific results folder
alignedCCS = '/path/to/results/YOUR_RUN_NAME/ccs_split/ccs_align/' #change to match names of ccs folder(s) from raw processing
 
outputIPD = '/path/to/results/YOUR_RUN_NAME/output/all_ipds/'
outputResid = '/path/to/results/YOUR_RUN_NAME/output/all_resids/'
outputGraphs = '/path/to/results/YOUR_RUN_NAME/output/graphs/'

#where the per base keras/svd models are saved
outputModels = "/path/to/results/YOUR_RUN_NAME/trained_models/"

# List of directories to check and create if not exists
directories = [alignedCCS, outputGraphs, outputIPD, outputResid]

# Loop through each directory in the list
for directory in directories:
    # Check if the directory exists
    if not os.path.exists(directory):
        # If it doesn't exist, create the directory
        os.makedirs(directory)
        print(f"Directory '{directory}' created.")
    else:
        print(f"Directory '{directory}' already exists.")

class AllIPDs:
    def __init__(self):
        self.zmws = None
        self.aipd_forward_all = None
        self.aipd_reverse_all = None
        self.tipd_forward_all = None
        self.tipd_reverse_all = None
        self.cipd_forward_all = None
        self.cipd_reverse_all = None
        self.gipd_forward_all = None
        self.gipd_reverse_all = None
    
    def set_variable(self, name, value):
        if hasattr(self, name):
            setattr(self, name, value)
        else:
            raise AttributeError(f"'IPD' object has no attribute '{name}'")
    
    def validate(self):
        empty_variables = []
        all_assigned = True
        for attr, value in vars(self).items():
            if value is None:
                empty_variables.append(attr)
                all_assigned = False

        if empty_variables:
            print("The following variables are empty:", ", ".join(empty_variables))
        elif all_assigned:
            print("All variables have been assigned")
        else:
            print("Some variables are empty")
    
    def print_lengths_and_nans(self):
        for attr, value in vars(self).items():
            if value is not None:
                if isinstance(value, dict):
                    keys_count = len(value.keys())
                    nan_count = sum(1 for x in value[list(value.keys())[0]] if isinstance(x, float) and np.isnan(x))
                    print(f"The shape of {attr} is ({keys_count}, {len(value[list(value.keys())[0]])}) with {nan_count} NaN values in the first entry")
                else:
                    length = len(value)
                    nan_count = sum(1 for x in value if isinstance(x, float) and np.isnan(x))
                    print(f"The length of {attr} is {length} with {nan_count} NaN values")
            else:
                print(f"The data for {attr} is None, so shape and NaN count cannot be determined")

usepercentiles = range(10,41)
baserc = {'A':'T', 'C':'G', 'G':'C', 'T':'A'}
p = re.compile(r'\d+[=XDI]')

# uncompress ipd and pw tags to frames
def _makeFramepoints():
    B = 2
    T = 2**6

    framepoints = []
    next = 0
    for i in range(256//T):
        grain = B**i
        nextOnes = next + grain * np.arange(0, T)
        next = nextOnes[-1] + grain
        framepoints = framepoints + list(nextOnes)
    return np.array(framepoints, dtype=np.uint16)

_framepoints = _makeFramepoints()
_framepoints_log = _framepoints.copy()

#make the ipds which are in 50lnIPD + 1 into lnIPD

_framepoints_log = (_framepoints - 1)/50 #very important to do this to reduce the domain of the values. NN does better with smaller domain. 


def codeToFrames(code):
    return _framepoints_log[code]

def getSubset(bam_in_name, begin=0, finish=-1):

    bam_in = AlignmentFile(bam_in_name, threads=32)

    subset = []
    for c, read in enumerate(bam_in):
        if c>= finish and finish > 0:
            bam_in.close()
            return subset
        if c<begin:
            continue
        subset.append(read)
    bam_in.close()
    return subset
    
def ipdExtractor(reads, refFile, outlist):
    
    for ir, record in enumerate(SeqIO.parse(refFile, 'fasta')):
        if ir > 0:
            raise InputError('Reference fasta has multiple entries')
        refseq = record.seq
        len_seq = len(record)

   
    goodReads = 0
    reversezmw = []
    
    for c, read in enumerate(reads):
        allipds = np.empty((2, len_seq)) #one row for mean forward subread ipds, one for rev 
        allipds.fill(np.nan)

        try:
            tags = {"fi":read.get_tag("fi"), "np":read.get_tag("np"),
                "ri":read.get_tag("ri"),
                "zmw":read.get_tag("zm"),
                "readlength":len(read.seq)  }
               
        except KeyError:
            print('key error')
            continue
        except ValueError:
            print('value error')
            continue

        mincov = 10  #minimum number of subreads
        if not tags["np"] >= mincov:
            continue

        else:
            if read.is_reverse:
                saveFI = codeToFrames(tags['fi'])
                tags["fi"] = codeToFrames(tags['ri'])
                tags["ri"] = np.flip(saveFI)

            else:
                tags["fi"] = codeToFrames(tags['fi'])
                tags["ri"] = np.flip(codeToFrames(tags['ri']))

            if len(tags["ri"]) < 1 or len(tags["fi"]) < 1: #make sure that this read has ri and fi infomation
                continue
            
            tags["fi"][tags["fi"] < 1] = 1
            tags["ri"][tags["ri"] < 1] = 1

            tags["fi"][tags["fi"] > 7] = 7
            tags["ri"][tags["ri"] > 7] = 7
            
            ref_pos = read.get_reference_positions(full_length=True)
            
            # Quality control step for aligning reads to reference - uncomment for regular processing!
            #if len(read.get_reference_positions()) / len_seq < 0.5 or len(read.seq) < 0.95 * len_seq:
            #    continue

            goodReads += 1
            
            for x, pos in enumerate(ref_pos):
                if pos is not None: #meaning that this base aligned to the reference at a certain position, not an insert
                     allipds[0][pos] = tags["fi"][x]
                     allipds[1][pos] = tags["ri"][x]

            #i want one dictionary per zmw

            outlist.append({'fmean':allipds[0].astype(np.float32), 'rmean':allipds[1].astype(np.float32),
                                              'nsubr':tags["np"], 'zmw':tags["zmw"] } )

    
    print('good alignments out of 10000:', goodReads)
    return(outlist, refseq) #a list with one dictionary per read

def get_raw_ipds_perbase(ipds, refseq):
    # Create a boolean mask for the positions of 'A' in the reference sequence
    a_mask = np.array([b == 'A' for b in refseq])
    t_mask = np.array([b == 'T' for b in refseq])
    c_mask = np.array([b == 'C' for b in refseq])
    g_mask = np.array([b == 'G' for b in refseq])
    
    # Number of 'A' bases in the reference sequence
    n_a_bases = np.sum(a_mask)
    n_t_bases = np.sum(t_mask)
    n_c_bases = np.sum(c_mask)
    n_g_bases = np.sum(g_mask)
    
    # Initialize arrays to hold the IPD values for forward and reverse strands
    forward_aipd = np.full((len(ipds), n_a_bases), np.nan, dtype=np.float32)
    reverse_aipd = np.full((len(ipds), n_a_bases), np.nan, dtype=np.float32)

    forward_tipd = np.full((len(ipds), n_t_bases), np.nan, dtype=np.float32)
    reverse_tipd = np.full((len(ipds), n_t_bases), np.nan, dtype=np.float32)
    
    forward_cipd = np.full((len(ipds), n_c_bases), np.nan, dtype=np.float32)
    reverse_cipd = np.full((len(ipds), n_c_bases), np.nan, dtype=np.float32)
    
    forward_gipd = np.full((len(ipds), n_g_bases), np.nan, dtype=np.float32)
    reverse_gipd = np.full((len(ipds), n_g_bases), np.nan, dtype=np.float32)

    zmws = []
    
    for i, ipd in enumerate(ipds):
        zmws.append(ipd['zmw'])
       
        # Extract the IPD values at 'A' positions for both strands
        forward_aipd[i, :] = ipd['fmean'][a_mask]
        reverse_aipd[i, :] = ipd['rmean'][a_mask]

        forward_tipd[i, :] = ipd['fmean'][t_mask]
        reverse_tipd[i, :] = ipd['rmean'][t_mask]

        forward_cipd[i, :] = ipd['fmean'][c_mask]
        reverse_cipd[i, :] = ipd['rmean'][c_mask]

        forward_gipd[i, :] = ipd['fmean'][g_mask]
        reverse_gipd[i, :] = ipd['rmean'][g_mask]
    
    return zmws, forward_aipd, reverse_aipd, forward_tipd, reverse_tipd, forward_cipd, reverse_cipd, forward_gipd, reverse_gipd

def ipdInspector(fin, refFile):
    batch_size = 5000  # number of reads to process at a time so it doesn't seg fault
    bam_in = AlignmentFile(fin, threads=32)
    total_reads = bam_in.count(until_eof=True)
    print('total reads: ', total_reads)
    bam_in.close()

    #if total_reads > 50000:
    #    total_reads = 50000
    
    outlist = []
    starting_read = 0
    batches = list(range(starting_read, total_reads, batch_size))
    batches.append(total_reads)
    
    for n, batch in enumerate(tqdm(batches)):
        if batch == batches[-1]:
            break
        reads = getSubset(fin, batch, batches[n+1])  # list of reads to get tags for
        outlist, refseq = ipdExtractor(reads, refFile, outlist)
    
    # Call getaipds function to get IPD data
    zmws, forward_aipd, reverse_aipd, \
    forward_tipd, reverse_tipd, \
    forward_cipd, reverse_cipd, \
    forward_gipd, reverse_gipd = get_raw_ipds_perbase(outlist, refseq)
    
    # Create an instance of AllIPDs
    all_ipds = AllIPDs()
    
    # Assign values to attributes of AllIPDs
    all_ipds.zmws = zmws
    all_ipds.aipd_forward_all = forward_aipd
    all_ipds.aipd_reverse_all = reverse_aipd
    all_ipds.tipd_forward_all = forward_tipd
    all_ipds.tipd_reverse_all = reverse_tipd
    all_ipds.cipd_forward_all = forward_cipd
    all_ipds.cipd_reverse_all = reverse_cipd
    all_ipds.gipd_forward_all = forward_gipd
    all_ipds.gipd_reverse_all = reverse_gipd
    
    return all_ipds

#defs and functions for getting resids when you already have trained svd and keras models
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

def latentifyMakeNNinput(precalculated_ipds, svdmodel=None):
    # Convert precalculated_ipds to numpy array
    ipd = np.array(precalculated_ipds)
    
    # Subtract mean from each column (axis=0) to center the data
    ipd_centered = ipd - np.nanmean(ipd, axis=0)
    
    # Find indices where values are not NaN
    indices = np.nonzero(~np.isnan(ipd_centered))
    
    # Create sparse matrix
    sparsem = csr_matrix(coo_matrix((ipd_centered[indices], indices), shape=ipd.shape))
    
    # Perform Truncated SVD transformation
    if svdmodel is None:
        svdmodel = TruncatedSVD(n_components=40, n_iter=20, random_state=33)
        svdmodel.fit(sparsem)
    
    #transform ipds using svdmodel
    standardized_features = svdmodel.transform(sparsem)
    
    # Normalize transformed variables
    standardized_features_normalized = (standardized_features - standardized_features.mean(axis=0)) / standardized_features.std(axis=0)
    
    return svdmodel, standardized_features_normalized

def get_residuals(ipds, standardized_features_normalized, model=None):
    if model is None:  # Just for training
        pcv_input = keras.layers.Input(shape=standardized_features_normalized.shape[1:])
        lay1 = keras.layers.Dense(600, activation="relu", kernel_initializer='he_uniform')(pcv_input)
        drop1 = keras.layers.Dropout(0.5)(lay1)
        lay2 = keras.layers.Dense(600, activation="relu", kernel_initializer='he_uniform')(drop1)
        drop2 = keras.layers.Dropout(0.5)(lay2)
        lay3 = keras.layers.Dense(600, activation="relu", kernel_initializer='he_uniform')(drop2)
        drop3 = keras.layers.Dropout(0.5)(lay3)
        lay4 = keras.layers.Dense(600, activation="relu", kernel_initializer='he_uniform')(drop3)
        drop4 = keras.layers.Dropout(0.5)(lay4)
        outputs = keras.layers.Dense(ipds.shape[1])(drop4)
        model = keras.models.Model(inputs=[pcv_input], outputs=[outputs])
        model.compile(loss="mean_squared_error", optimizer="Adam")
        
        mol = np.nonzero(np.sum(np.isnan(ipds), axis=1) == 0)[0]  # Positions where all molecules have a measured IPD
        
        history = model.fit([standardized_features_normalized[mol, :]], ipds[mol, :],
                            epochs=100, batch_size=128, shuffle=True, verbose=0)

    pred = model.predict(standardized_features_normalized, batch_size=512)  # Regardless of training
    resid = ipds - pred  # Residuals
    
    return model, resid

def save_all_residuals(all_residuals, sampleName, outputNNresids):
    if not os.path.exists(outputNNresids):
        os.makedirs(outputNNresids)
    
    with open(os.path.join(outputNNresids, sampleName + '_all_resids.pkl'), 'wb') as f:
        pickle.dump(all_residuals, f)

def calculate_all_residuals_aftertraining(all_ipds):
    bases = ['A', 'T', 'C', 'G']
    strands = ['forward', 'reverse']
    all_residuals = AllResiduals()
    
    # Set ZMW once for all residuals
    all_residuals.zmws = all_ipds.zmws

    for base in tqdm(bases, desc='Base'):
        for strand in tqdm(strands, desc='Strand'):
            ipd_attr = base.lower() + 'ipd_' + strand + '_all'
            ipd = getattr(all_ipds, ipd_attr)

            #load the base specific svd and NNmodels
            #NOTE: these per-base models are the ones deposited on FigShare (https://doi.org/10.6084/m9.figshare.31244806); file names below must match the downloaded files
            #load svd model
            with open(outputModels + base + '_' + strand + '_svdmodel_revio_082025.p', 'rb') as fp:
                svdmodel = pickle.load(fp)
            #print('Number of svd components:', svdmodel.n_components) #should be 40!

            #load NNmodel 
            NNmodel = tf.keras.models.load_model(outputModels + base + '_' + strand + '_NNmodel_revio_082025.keras')
            #NNmodel.summary() #just to make sure you loaded it in, final dense layer should be number of that base on template
            
            #Apply the svdmodel for each base and strand
            svdmodel, standardized_features_normalized = latentifyMakeNNinput(ipd, svdmodel)
            
            # Apply the NNmodel for each base and strand
            NNmodel, resid = get_residuals(ipd, standardized_features_normalized, NNmodel)
            
            # Store results in AllResiduals object
            setattr(all_residuals, base + '_' + strand + '_resid', resid)
    
    return all_residuals

#function for running IPD inspector over all .bam in a directory and outputting the objects as pickles, 
#then also calculating resids and saving those as pickles
def process_bam_to_resid(alignedCCS, refFile, outputIPD, outputResid):
    # Iterate over all files in the directory
    for filename in os.listdir(alignedCCS):
        if filename.endswith(".bam"):
            # Extract the part of the filename between "--" and ".bam"
            if "--" in filename:
                extracted_name = filename.split("--")[1].replace("_aligned.bam", "")
            else:
                print(f"Skipping {filename}, no '--' found.")
                continue

            if extracted_name not in ['sample_1', 'sample_2', 'sample_3', 'sample_4']:
                continue
            
            # Run ipdInspector for the BAM file
            all_ipds_output = ipdInspector(alignedCCS + filename, refFile)
            
            # Validate the instance
            all_ipds_output.validate()
            
            # Print shapes, lengths, and NaN counts
            all_ipds_output.print_lengths_and_nans()
            
            # Define the output file name with the "_all_ipds.pkl" postfix
            output_filename = os.path.join(outputIPD, f"{extracted_name}_all_ipds.pkl")

            print("Saving IPDs for: " + extracted_name)
            
            # Save the instance to a pickle file
            with open(output_filename, 'wb') as f:
                pickle.dump(all_ipds_output, f)

             # Calculate residuals after training for the current instance
            all_residuals = calculate_all_residuals_aftertraining(all_ipds_output)

            print("Saving resids for: " + extracted_name)
            
            # Save the residuals to the specified output directory
            save_all_residuals(all_residuals, extracted_name, outputResid)

# Example usage:
if __name__ == "__main__":
    
    # Run the process for all .bam files
    process_bam_to_resid(alignedCCS, refFile, outputIPD, outputResid)