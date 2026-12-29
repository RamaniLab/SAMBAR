#run using the HMMv2 conda environment - never need to change this section
#gives tensorflow warning, this is fine!
from __future__ import print_function, division
import re
import glob
from pysam import AlignmentFile
from multiprocessing import Pool, cpu_count

import numpy as np
from numba import njit
import matplotlib.pyplot as plt
import pandas as pd
import matplotlib
from tqdm import tqdm
import pickle
import os
from Bio import Seq, SeqIO, SeqUtils
import socket

from sklearn.decomposition import TruncatedSVD
from scipy.sparse import coo_matrix
from scipy.sparse import csr_matrix

from tensorflow import keras
from tensorflow.keras import backend as K
import tensorflow as tf
tf.get_logger().setLevel('ERROR')

import smm
from scipy.stats import t
import warnings
from sklearn.exceptions import ConvergenceWarning

matplotlib.rcParams['font.sans-serif'] = "Arial"
# Then, "ALWAYS use sans-serif fonts"
matplotlib.rcParams['font.family'] = "sans-serif"

resultsDB = '/path/to/results/' 
trainedModel = "/path/to/results/YOUR_RUN_NAME/trained_models/"

# load in reference sequence
refFile = '/path/to/reference.fa' #change to full path of your reference fasta

for ir, record in enumerate(SeqIO.parse(refFile, 'fasta')):
    if ir > 0:
        raise InputError('Reference fasta has multiple entries')
    else: 
        print('Reference fasta loaded of length ' + str(len(record)) + 'bp')
    refseq = record.seq

refis = {n: np.array([b is n for b in refseq]) for n in ['A','C','G','T']}
abaseInd = np.nonzero(np.logical_or(refis['A'], refis['T']))[0]

# NOTE: the trained model files loaded below (svd, NN, smm) are the ones deposited on FigShare (https://doi.org/10.6084/m9.figshare.31244806).
# Download them and point trainedModel at that folder; the file names below must match the downloaded files.
#load svd model
with open(trainedModel + '250819_methylation_svdmodel.p', 'rb') as fp:
    svdmodel = pickle.load(fp)
print('Number of svd components:', svdmodel.n_components) #should be 40!

#load NNmodel 
NNmodel = tf.keras.models.load_model(trainedModel + '250819_methylation_NNmodel.keras')
NNmodel.summary() #just to make sure you loaded it in, final dense layer should be number of A/Ts on template

#load in final trained smm (adjust file name as needed)
concdat = np.load(trainedModel + 'smmfd_methyl_NNtrained_filtered_revio_20250820.npy')

smmfd = pd.read_csv(trainedModel + 'smmfd_methyl_NNtrained_filtered_revio_20250820.csv')

with open(trainedModel + 'smmfd_methyl_NNtrained_filtered_revio_20250820.pickle', 'rb') as fin:
        smmFitd = pickle.load(fin, encoding="latin1") 

#set empty variables 
residuals = []
sampleOr = []

#load in saved good/bad bases, methpreds, and methprobs from filtered model (maybe only need goodbase and mprobs?)
with open(trainedModel + 'bases_methylation_filtered_revio_20250820.npy', 'rb') as f:
    goodbase = np.load(f)
    badbase = np.load(f)

with open(trainedModel + 'methylpreds_filtered_revio_20250820.npy', 'rb') as f:
    posmethpred = np.load(f)
    negmethpred = np.load(f)

with open(trainedModel + 'methylation_probs_filtered_revio_250820.npy', 'rb') as f:
    posmprob = np.load(f)
    negmprob = np.load(f)

print('goodbase shape: ' + str(np.shape(goodbase)))
print('badbase shape: ' + str(np.shape(badbase)))
print('posmethpred shape: ' + str(np.shape(posmethpred)))
print('negmethpred shape: ' + str(np.shape(negmethpred)))
print('posmprob shape: ' + str(np.shape(posmethpred)))
print('negmprob: ' + str(np.shape(negmethpred)))

usepercentiles = range(10,41)
baserc = {'A':'T', 'C':'G', 'G':'C', 'T':'A'}
p = re.compile(r'\d+[=XDI]')
refis = {n: np.array([b is n for b in refseq]) for n in ['A','C','G','T']}
abaseInd = np.nonzero(np.logical_or(refis['A'], refis['T']))[0]

bins_neg = negmethpred[:1000]

# get the indices of adenines where methylation was predicted
goodInd = np.sum(np.isnan(bins_neg), axis=0) < bins_neg.shape[0]
goodBase = abaseInd[goodInd]
goodIndInd = np.nonzero(goodInd)[0]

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
                "readlength":len(read.seq)  }# , #"bx":read.get_tag("bx")
               
        
        except KeyError:
            print('key error')
            continue
        except ValueError:
            print('value error')
            continue

        mincov = 10 #normal usage - minimum number of subreads
        if not tags["np"] >= mincov:
            continue

        else:
            #print('length fi: ', len(tags["fi"]), 'length read: ', len(read.seq) ) 
            #print('bx: ', tags["bx"])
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
            #tags["fi"] = np.log10(tags["fi"])
            #tags["ri"] = np.log10(tags["ri"])
            
            ref_pos = read.get_reference_positions(full_length=True)
            
            #quality control step for aligning reads to reference - not using for replication data
            #if len(read.get_reference_positions())/len_seq  < 0.81 or len(read.get_reference_positions())/len(read.seq) < 0.85: 
            #   continue
            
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

# Makes NN formated input data for amplicon molecules
#the NN takes the SVD decomposed encoding of the amplicons based on non-A ipds in normalized pc variables, the A ipds, and the A indices

def latentifyMakeNNinput(ipds, refseq, svdmodel=None):

    refis = {n: np.array([b is n for b in refseq]) for n in ['A','C','G','T']}
    
    notaFor = np.logical_or.reduce([refis['A'],refis['C'],refis['G']]) #all bases that were not A on template
    notaRev = np.logical_or.reduce([refis['T'],refis['C'],refis['G']]) #all bases that were not A on template
    nfor = np.sum(notaFor)
    nrev = np.sum(notaRev)
   

    notaipd = np.full((len(ipds), (nfor + nrev)), np.nan, dtype=np.float32)
    

    for i in range(len(ipds)):
        notaipd[i, 0:nfor] = ipds[i]['fmean'][notaFor] #mean is interchangable with ipd, mean of subreads
        #notaFor is a truth array and it indexes fmean to pull all the ipds out that are true
        
        notaipd[i, nfor:(nfor+nrev)] = ipds[i]['rmean'][notaRev] #plot histogram of ipds at these bases for template_A=refis['T'] 
        
        
    notaipd = notaipd - np.nanmean(notaipd, axis=0) #each ipd has the molecule's mean ipd subtracted from it
    indices = np.nonzero(~np.isnan(notaipd)) #returns indices of ipds that are nonzero and not nan
    
    print('indices', indices)
    #make an empty sparse coordinate matrix
    
    sparsem = coo_matrix( (notaipd[indices], indices), shape=notaipd.shape) 
    
    sparsem = csr_matrix(sparsem)
    
    if svdmodel is None: #training: fit the model to the sparse matrix before transforming the matrix with the 40 variables
        svdmodel = TruncatedSVD(n_components=40, n_iter=20, random_state=33) #works on sparse data with missing measurements
        svdmodel.fit(sparsem)
        pcvars = svdmodel.transform(sparsem)
    else:
        pcvars = svdmodel.transform(sparsem) #keep variables consistent now that model is trained
        
    stpcvars = pcvars - pcvars.mean(axis=0) 
    stpcvars = stpcvars / stpcvars.std(axis=0)   #normalized variables
    
    onlyATref = [b for b in refseq if b == 'A' or b == 'T']
    refisonly = {n: np.array([b is n for b in onlyATref]) for n in ['A','T']}

    aipd = np.full((len(ipds), len(onlyATref)), np.nan, dtype=np.float32) #just the adenines, adenine ipds. No longer linked to sequence index
    for i in range(len(ipds)):
        aipd[i, refisonly['T']] = ipds[i]['fmean'][refis['T']]
        aipd[i, refisonly['A']] = ipds[i]['rmean'][refis['A']]
    
    abaseInd = np.nonzero(np.logical_or(refis['A'], refis['T']))[0]
        
    return svdmodel, aipd, stpcvars, abaseInd

def getaipds(ipds, refseq):

    refis = {n: np.array([b is n for b in refseq]) for n in ['A','C','G','T']}
    
    notaFor = np.logical_or.reduce([refis['A'],refis['C'],refis['G']]) #all bases that were not A on template
    notaRev = np.logical_or.reduce([refis['T'],refis['C'],refis['G']]) #all bases that were not A on template
    nfor = np.sum(notaFor)
    nrev = np.sum(notaRev)

    notaipd = np.full((len(ipds), (nfor + nrev)), np.nan, dtype=np.float32)  

    for i in range(len(ipds)):
        notaipd[i, 0:nfor] = ipds[i]['fmean'][notaFor] #mean is interchangable with ipd, mean of subreads
        #notaFor is a truth array and it indexes fmean to pull all the ipds out that are true
        
        notaipd[i, nfor:(nfor+nrev)] = ipds[i]['rmean'][notaRev] #plot histogram of ipds at these bases for template_A=refis['T'] 
        
        
    notaipd = notaipd - np.nanmean(notaipd, axis=0) #each ipd has the molecule's mean ipd subtracted from it
    indices = np.nonzero(~np.isnan(notaipd)) #returns indices of ipds that are nonzero and not nan
    
    onlyATref = [b for b in refseq if b == 'A' or b == 'T']
    refisonly = {n: np.array([b is n for b in onlyATref]) for n in ['A','T']}

    aipd = np.full((len(ipds), len(onlyATref)), np.nan, dtype=np.float32) #just the adenines, adenine ipds. No longer linked to sequence index
    for i in range(len(ipds)):
        aipd[i, refisonly['T']] = ipds[i]['fmean'][refis['T']]
        aipd[i, refisonly['A']] = ipds[i]['rmean'][refis['A']]
    
    abaseInd = np.nonzero(np.logical_or(refis['A'], refis['T']))[0]
        
    print(aipd)
    return aipd, abaseInd

def HMMv2_invitro(methPred, goodIndInd, neg, pos, zmws, length=len(refseq), t= 1/1000):
    '''
    Function to generate binarized accessibilty calls for multiple molecules using methylation probabilities inferred by NN
    '''
    
    ## Precompute "d", an array for looking up the state transition probabilities 
    ## stayprob=999/1000
    d=np.zeros((2,length)) ## Assume a maximum molecule length of 35kb
    d[0,:]=(1 - t) ** np.arange(length)
    d[1,:]=1 - d[0,:]
    d = np.log(d)
    
    ## Define dict
    binarized_molecules = {}

    for i, zmw_id in enumerate(tqdm(zmws, desc="Running HMM")):
        seqlen = length
        
        ## Set up the binarized array using ZMW keys
        binarized_molecules[zmw_id]=np.full(
                                shape=seqlen,
                                fill_value=np.nan,
                                dtype=float)
        seq = methPred[i]
        
        ## Set up the traceback matrix and 
        ## traceback pointer matrix together, outside of the numba function.
        tb=np.zeros((len(methPred[0]),2),dtype=float)
        tb_ptr=np.zeros((len(methPred[0]),2),dtype=int)
        
        ## run the numba function
        _viterbi_v2(
                    goodIndInd,
                    seq,
                    pos,
                    neg,
                    binarized_molecules[zmw_id],
                    tb,
                    tb_ptr,
                    d
                   )
        
    return binarized_molecules

#main function for running rest of samples 
def main_read_parser(fin, svdmodel, NNmodel, sample):
    batch_size = 10000 #number of reads to process at a time so it doesn't seg fault
    bam_in = AlignmentFile(fin, threads=32)
    total_reads = bam_in.count(until_eof=True)
    print('total reads: ', total_reads)
    bam_in.close()
    
    outlist = []
    starting_read = 0
    batches = list(range(starting_read, total_reads, batch_size))
    batches.append(total_reads)
    for n, batch in enumerate(tqdm(batches)):
        if batch == batches[-1]:
            break
        reads = getSubset(fin, batch, batches[n+1]) #list of reads to get tags for
        
        outlist, refseq = ipdExtractor(reads, refFile, outlist)
        
    #now call latentifyMakeNNinput with pre-trained svdmodel to generate reduced rep. of molecules
    
    if not outlist: return [], []
    
    svdmodel, aipd, stpcvars, abaseInd = latentifyMakeNNinput(outlist, refseq, svdmodel)
         
    #now use pre-trained NN to generate residuals 
        
    NNmodel, residuals = getResidualsFinal(aipd, stpcvars, NNmodel)
    
    #with cutoffs from mixture model, binarize methyl calls 
    
    methpreds = binarizer(residuals)
    
    zmws = [read['zmw'] for read in outlist]
    return methpreds, zmws

@njit
def _viterbi_v2(pos,
                sequence,
                P_M_Ac,
                P_M_InAc,
                path,
                tb,
                tb_ptr,
                d
               ):
    
    '''
    Internal numba function for computing viterbi decoding from methylation probabilites.
    '''

    ## Get the length of the sequence 
    seqlen=sequence.shape[0]

    ## Initialize intermediate arrays
    InAc_vals=np.zeros(2)
    Ac_vals=np.zeros(2)
    
    
    ## set up initial values
    c=sequence[0] ## get first entry
    ## calculate em for Ac / InAc 
    log_05=np.log(0.5)
    tb[0,0]=log_05+np.log(1-c+(2*c-1)*P_M_InAc[0])
    tb[0,1]=log_05+np.log(1-c+(2*c-1)*P_M_Ac[0])

    for i in range(1,seqlen):
        dist = pos[i]-pos[i-1]
        dist_stay =  d[0,dist]#np.log(stayprob**dist)
        dist_leave= d[1,dist]#np.log(1-(stayprob**dist)) #dist_leave=np.log(1-np.exp(dist_stay))

        c=sequence[i] ## 
        l1=1-c
        l2=2*c-1
        
        em_ac=np.log(l1+l2*P_M_Ac[i])  ## P_M|AC
        em_inac=np.log(l1+l2*P_M_InAc[i]) ## P(M|InAc)

        # ## inac_vs_ac model
        InAc_vals[0]=tb[i-1,0]+dist_stay + em_inac ## stay inac, emit inac
        InAc_vals[1]=tb[i-1,1]+dist_leave+em_inac ## switch from Ac, emit inac
        Ac_vals[0]=tb[i-1,0]+dist_leave + em_ac ## switch from Inac , emit Ac
        Ac_vals[1]=tb[i-1,1]+dist_stay + em_ac ## stay Ac, emit ac


        ## explicitly define choosing inacessible vs acessible states 
        if InAc_vals[0]>InAc_vals[1]:
            tb_ptr[i,0]=0
            tb[i,0]=InAc_vals[0]
        else:
            tb_ptr[i,0]=1
            tb[i,0]=InAc_vals[1]

        if Ac_vals[0]>Ac_vals[1]:
            tb_ptr[i,1]=0
            tb[i,1]=Ac_vals[0]
        else:
            tb_ptr[i,1]=1
            tb[i,1]=Ac_vals[1]


    ## Traceback, and simultaenously interpolate to create the binarized vector w/ 
    ## changepoint probabilties i.e [1,0.5,0,0,0,0.2,0.4,0.6,0.8,1....] 
    ## Choose traceback start based on final output (either accessible / inacessible)
    k = 0 if tb[-1,0] > tb[-1,1] else 1
    
    ## iterate positions backwards, stepsize = 1 --> o
    for o in range(seqlen-1,-1,-1):
        ## Get the current position of an adenine w/ information 
        curpos = pos[o]
        ## Get the position of the "next" adenine w/ information (decrementing position)
        nextpos = pos[o-1]

        ## Record the traceback choice 
        path[curpos]=k
        
        ## Use the current value of "k" to select the next value of k 
        k =tb_ptr[o,k]

        ## simulatenously interpolate the rest of the entries in the array 
        ## Set up the problem as linear interpolation between two points
        ## The current position with the current value of k, and the next position w/ the next value of k
        
        
        ## Look foraward to the next position
        dist = curpos-nextpos
        ## Get difference in values of k (i.e 1-1=0, 0-1=-1, etc.)
        k_dist = path[curpos]-k 
        ## Estimate the slope as change in k, vs change in distance. 
        slope=(k_dist)/(dist)
        
        ## iterate over those enteries and fill in the array
        ## this range statement can only decrement so it wont fill if pos[o-1] goes to the back of the vector
        for z in range(curpos-1,nextpos,-1): 
            path[z]= slope*(z-nextpos)+k


def heatmapper(hmmRes, sampleName):
    # Extract the part of the sample name before '--'
    base_name = sampleName.split('--')[0]

    cmapbin = matplotlib.colors.LinearSegmentedColormap.from_list('custom cmap', ['#8ae0e3','#722685'], 3) #['midnightblue', 'coral']
    bounds = np.array([-0.5, .5, 1.5])
    norm = matplotlib.colors.BoundaryNorm(bounds, cmapbin.N)
    
    plt.figure(figsize=(6,6))
    plt.title(base_name)
    plt.imshow(hmmRes, aspect='auto', interpolation='none', cmap=cmapbin, norm=norm)
    plt.ylabel('Molecules')
    plt.xlabel('Position along molecule')

    # Save the heatmap with the new base name and extension
    plt.savefig(os.path.join(outdir, f"{base_name}_HMM_nofilter_heatmap.png"), dpi=300, bbox_inches='tight', format='png')


def getResidualsFinal(aipd, pcvars, model, suffix=''): 

    pred = model.predict(pcvars, batch_size=512) #regardless 
    resid = aipd - pred #residuals
    
    return model, resid

def binarizer(residuals):
    resid = residuals
    methbin = np.full(resid.shape, np.nan, dtype=np.float32)
    
    for b in range(methbin.shape[1]):
        if b in goodbase:
            hasmeasure = ~np.isnan(resid[:,b])
            methbin[hasmeasure,b] = resid[hasmeasure,b] > smmfd['threshold'][b]

    return(methbin)

# =====================================================================
# 🎛️ TARGET SAMPLE FILTER CONFIGURATION
# =====================================================================
# Add any substring identifiers here (e.g., ['sample_1', 'sample_2'])
# Leaving it empty will process ALL .bam files found.
target_samples = ['sample_1', 'sample_2', 'sample_3', 'sample_4']

# define where aligned ccs lives per sequencing cell
db6 = '/path/to/results/YOUR_RUN_NAME/ccs_split/ccs_align/'
outdir = '/path/to/results/YOUR_RUN_NAME/output/'
dbs = [db6]

arrays = {}

# Process the files
for db in dbs: 
    for filename in tqdm(os.listdir(db), desc="Processing files"):
        f = os.path.join(db, filename)
        
        # Ensure it's a BAM file
        if not (os.path.isfile(f) and f.endswith('.bam')):
            continue

        # Extract base name identifier (e.g., "ccs.sample_1--sample_1_aligned.bam" -> "sample_1")
        base_name = filename.split('--')[-1].replace("_aligned.bam", "")
        
        # 🔍 Check if the file matches your target sample criteria
        if target_samples:
            # Check if any of your specified keywords are inside the filename
            matches_target = base_name in target_samples
            if not matches_target:
                continue # Skip this file completely if it doesn't match

        print(f"\n🚀 Target Matched! Processing: {base_name} ({filename})")
        
        # Parse metrics and extract ZMW ids linked to rows
        binarized_arr, zmws_list = main_read_parser(f, svdmodel, NNmodel, filename)

        if len(zmws_list) == 0:
            continue

        # Create standard mapping dictionary for forHMM
        forHMM_dict = {zmw: binarized_arr[idx] for idx, zmw in enumerate(zmws_list)}

        # Ensure the 'forHMM' directory exists for the current database
        forHMM_output_dir = os.path.join(outdir, 'forHMM_nolengthfilter_zmwdict/')
        if not os.path.exists(forHMM_output_dir):
            os.makedirs(forHMM_output_dir)
        
        # Save the binarized dictionary as a pickle
        with open(forHMM_output_dir + base_name + '_binarized.pickle', 'wb') as f_out:
            pickle.dump(forHMM_dict, f_out)
        print("Saved forHMM file: " + str(forHMM_output_dir + base_name + '_binarized.pickle'))
        
        # Now process with the new HMM
        bins_samp = binarized_arr
        binarized_molecules = HMMv2_invitro(
            np.nan_to_num(bins_samp[:, goodInd]), 
            goodBase, negmprob, posmprob, 
            zmws=zmws_list, length=len(refseq), t=1/1000
        )

        mols = np.vstack(list(binarized_molecules.values()))
        if type(mols) == list: 
            continue 

        heatmapper(mols[:5000], base_name)
        arrays[filename] = binarized_molecules

        # Ensure the 'HMMv2' directory exists for the current database
        HMM_output_dir = os.path.join(outdir, 'HMMv2_nolengthfilter_zmwdict/')
        if not os.path.exists(HMM_output_dir):
            os.makedirs(HMM_output_dir)

        # Save HMM output dictionary as a pickle structure
        output_filename = f"{base_name}_nofilter_HMM.pickle"
        with open(os.path.join(HMM_output_dir, output_filename), 'wb') as f_out:
            pickle.dump(binarized_molecules, f_out)
        print("Saved HMMv2 output file: " + os.path.join(HMM_output_dir, output_filename))