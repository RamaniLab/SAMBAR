#!/usr/bin/env python3
"""
Step7: run ONLY the HMM step at several transition rates (t) on ALL molecules.

Reads the per-sample methylation-prediction files that Step 2 already wrote
(<base_dir>/forHMM_nolengthfilter_zmwdict/<sample>_binarized.pickle) and re-runs the
same HMMv2 / Viterbi code used for the t = 1/1000 calls, changing only t.

No downsampling, no BrdU filtering, no sample filtering: every molecule in every
*_binarized.pickle is processed, in the same key order as the t = 1 HMM files in
HMMv2_nolengthfilter_zmwdict/.

Output (one pickle per sample per t; {zmw: float64 array of length refLen}):
    <base_dir>/fullsample_HMM_variedt/<sample>_HMMres_t<t>.pickle
e.g. sample_1_HMMres_t31.pickle, ..._t51, ..._t71, ..._t101

Input may be either
  * a dict {zmw: row}  (Revio Step 2 output), or
  * a 2D numpy array   (older amplicon pipeline; molecules are then keyed 0..n-1,
                        exactly as the old HMMv2_invitro keyed them).

Usage (ideally as a batch job):
    python Step7_variedt_forIDLI-forRevio.py
    python Step7_variedt_forIDLI-forRevio.py --samples sample_1 --validate 200
    python Step7_variedt_forIDLI-forRevio.py --t_values 31 51 71 101 --overwrite
"""

import os
import sys
import glob
import pickle
import argparse
import numpy as np
from numba import njit
from tqdm import tqdm
from Bio import SeqIO

# ----------------------------------------------------------------------
# Defaults (same paths as Step 2, Revio model)
# ----------------------------------------------------------------------
DEFAULT_BASE_DIR = '/path/to/results/YOUR_RUN_NAME/output/'
#NOTE: these are the trained model files deposited on FigShare (https://doi.org/10.6084/m9.figshare.31244806); file names below must match the downloaded files
DEFAULT_MODEL_DIR = '/path/to/results/YOUR_RUN_NAME/trained_models/'
DEFAULT_REF = '/path/to/reference.fa'
DEFAULT_METHPRED = 'methylpreds_filtered_revio_20250820.npy'
DEFAULT_MPROB = 'methylation_probs_filtered_revio_250820.npy'


# ----------------------------------------------------------------------
# Viterbi: copied verbatim from Step 2 (identical in the older amplicon script)
# ----------------------------------------------------------------------
@njit
def _viterbi_v2(pos, sequence, P_M_Ac, P_M_InAc, path, tb, tb_ptr, d):
    seqlen = sequence.shape[0]

    InAc_vals = np.zeros(2)
    Ac_vals = np.zeros(2)

    c = sequence[0]
    log_05 = np.log(0.5)
    tb[0, 0] = log_05 + np.log(1 - c + (2 * c - 1) * P_M_InAc[0])
    tb[0, 1] = log_05 + np.log(1 - c + (2 * c - 1) * P_M_Ac[0])

    for i in range(1, seqlen):
        dist = pos[i] - pos[i - 1]
        dist_stay = d[0, dist]
        dist_leave = d[1, dist]

        c = sequence[i]
        l1 = 1 - c
        l2 = 2 * c - 1

        em_ac = np.log(l1 + l2 * P_M_Ac[i])
        em_inac = np.log(l1 + l2 * P_M_InAc[i])

        InAc_vals[0] = tb[i - 1, 0] + dist_stay + em_inac
        InAc_vals[1] = tb[i - 1, 1] + dist_leave + em_inac
        Ac_vals[0] = tb[i - 1, 0] + dist_leave + em_ac
        Ac_vals[1] = tb[i - 1, 1] + dist_stay + em_ac

        if InAc_vals[0] > InAc_vals[1]:
            tb_ptr[i, 0] = 0
            tb[i, 0] = InAc_vals[0]
        else:
            tb_ptr[i, 0] = 1
            tb[i, 0] = InAc_vals[1]

        if Ac_vals[0] > Ac_vals[1]:
            tb_ptr[i, 1] = 0
            tb[i, 1] = Ac_vals[0]
        else:
            tb_ptr[i, 1] = 1
            tb[i, 1] = Ac_vals[1]

    k = 0 if tb[-1, 0] > tb[-1, 1] else 1

    for o in range(seqlen - 1, -1, -1):
        curpos = pos[o]
        nextpos = pos[o - 1]

        path[curpos] = k
        k = tb_ptr[o, k]

        dist = curpos - nextpos
        k_dist = path[curpos] - k
        slope = (k_dist) / (dist)

        for z in range(curpos - 1, nextpos, -1):
            path[z] = slope * (z - nextpos) + k


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def make_transition_table(length, t):
    """Log stay/leave probabilities as a function of distance between adenines."""
    d = np.zeros((2, length))
    d[0, :] = (1 - t) ** np.arange(length)
    d[1, :] = 1 - d[0, :]
    d = np.clip(d, 1e-300, 1.0)  # guards against log(0); no effect at realistic A-A distances
    return np.log(d)


def run_hmm(meth, zmws, good_ind, good_base, pos_prob, neg_prob, ref_len, t, desc):
    """
    Same computation as HMMv2_invitro in Step 2, one molecule at a time.
    meth      : dict {zmw: 1D array over all A/T positions}
    good_ind  : boolean mask over A/T positions with usable predictions
    good_base : reference coordinates of those positions
    pos_prob  : P(methylated | accessible)   (posmprob)
    neg_prob  : P(methylated | inaccessible) (negmprob)
    Returns {zmw: float64 array of length ref_len}, same key order as `zmws`.
    """
    d = make_transition_table(ref_len, t)
    n_good = int(good_ind.sum())
    tb = np.zeros((n_good, 2), dtype=float)
    tb_ptr = np.zeros((n_good, 2), dtype=int)

    out = {}
    for zmw in tqdm(zmws, desc=desc, leave=False):
        seq = np.nan_to_num(meth[zmw][good_ind])
        path = np.full(ref_len, np.nan, dtype=float)
        _viterbi_v2(good_base, seq, pos_prob, neg_prob, path, tb, tb_ptr, d)
        out[zmw] = path
    return out


def load_reference(ref_file):
    records = list(SeqIO.parse(ref_file, 'fasta'))
    if len(records) != 1:
        raise ValueError(f'Reference fasta must have exactly one entry, found {len(records)}')
    seq = np.array(list(str(records[0].seq).upper()))
    ab_ind = np.nonzero((seq == 'A') | (seq == 'T'))[0]
    return len(seq), ab_ind


def load_model_arrays(model_dir, methpred_file, mprob_file, ab_ind):
    # np.load on an open handle reads the arrays back in the order they were saved
    with open(os.path.join(model_dir, methpred_file), 'rb') as f:
        _posmethpred = np.load(f)
        negmethpred = np.load(f)
    with open(os.path.join(model_dir, mprob_file), 'rb') as f:
        posmprob = np.load(f)
        negmprob = np.load(f)

    bins_neg = negmethpred[:1000]
    good_ind = np.sum(np.isnan(bins_neg), axis=0) < bins_neg.shape[0]
    good_base = ab_ind[good_ind]

    if not (len(good_ind) == len(ab_ind) and len(good_base) == len(posmprob) == len(negmprob)):
        raise ValueError(
            f'Shape mismatch: A/T sites={len(ab_ind)}, goodInd={len(good_ind)}, '
            f'goodBase={len(good_base)}, posmprob={len(posmprob)}, negmprob={len(negmprob)}')
    return good_ind, good_base, posmprob, negmprob


def as_dict(obj):
    """Revio input is already {zmw: row}; older amplicon input is a 2D array -> key by row index."""
    if isinstance(obj, dict):
        return obj
    arr = np.asarray(obj)
    if arr.ndim != 2:
        raise ValueError(f'Unexpected input of shape {arr.shape}; expected a dict or a 2D array')
    return {i: arr[i] for i in range(arr.shape[0])}


def validate_against_t1(sample, meth, args, good_ind, good_base, posmprob, negmprob, ref_len):
    """Re-run t=1/1000 on the first N molecules and compare with the existing HMMv2 t=1 pickle."""
    # Step 2 (Revio) saves <sample>_nofilter_HMM.pickle; the amplicon zmw-dict script saves
    # <sample>_nofilter_zmwdict_HMM.pkl. Accept either.
    candidates = [os.path.join(args.base_dir, args.t1_subdir, f'{sample}_nofilter_HMM.pickle'),
                  os.path.join(args.base_dir, args.t1_subdir, f'{sample}_nofilter_zmwdict_HMM.pkl')]
    existing = [p for p in candidates if os.path.exists(p)]
    if not existing:
        print(f'  [validate] no existing t=1 file found (looked for {candidates}); skipping validation')
        return True
    old_path = existing[0]
    with open(old_path, 'rb') as f:
        old = pickle.load(f)

    same_keys = list(old.keys()) == list(meth.keys())
    print(f'  [validate] molecule count/order identical to existing t=1 file: {same_keys} '
          f'({len(meth):,} vs {len(old):,})')

    zmws = [z for z in list(meth.keys())[:args.validate] if z in old]
    new = run_hmm(meth, zmws, good_ind, good_base, posmprob, negmprob, ref_len, 1 / 1000, 'validate t=1')
    n_ok = sum(np.allclose(new[z], old[z], equal_nan=True) for z in zmws)
    print(f'  [validate] t=1 recomputed == existing t=1 for {n_ok}/{len(zmws)} molecules')
    del old
    return same_keys and n_ok == len(zmws)


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description='Run the HMM step at several t values on full samples.')
    ap.add_argument('--base_dir', default=DEFAULT_BASE_DIR)
    ap.add_argument('--forhmm_subdir', default='forHMM_nolengthfilter_zmwdict',
                    help='folder (inside base_dir) holding <sample>_binarized.pickle')
    ap.add_argument('--t1_subdir', default='HMMv2_nolengthfilter_zmwdict',
                    help='folder (inside base_dir) holding the existing t=1 HMM pickles (validation only)')
    ap.add_argument('--out_name', default='fullsample_HMM_variedt')
    ap.add_argument('--t_values', type=int, nargs='+', default=[31, 51, 71, 101],
                    help='t in thousandths, e.g. 31 means t = 31/1000')
    ap.add_argument('--samples', nargs='*', default=None,
                    help='optional subset of sample names (e.g. sample_1); default = all')
    ap.add_argument('--model_dir', default=DEFAULT_MODEL_DIR)
    ap.add_argument('--methpred_file', default=DEFAULT_METHPRED)
    ap.add_argument('--mprob_file', default=DEFAULT_MPROB)
    ap.add_argument('--ref', default=DEFAULT_REF)
    ap.add_argument('--overwrite', action='store_true', help='recompute outputs that already exist')
    ap.add_argument('--validate', type=int, default=0,
                    help='if >0: recompute t=1 for the first N molecules of each sample and compare '
                         'with the existing t=1 pickle (loads that pickle, so use on a small sample first)')
    args = ap.parse_args()

    in_dir = os.path.join(args.base_dir, args.forhmm_subdir)
    out_dir = os.path.join(args.base_dir, args.out_name)
    os.makedirs(out_dir, exist_ok=True)

    ref_len, ab_ind = load_reference(args.ref)
    print(f'Reference length: {ref_len} bp; A/T sites: {len(ab_ind)}')
    good_ind, good_base, posmprob, negmprob = load_model_arrays(
        args.model_dir, args.methpred_file, args.mprob_file, ab_ind)
    print(f'Usable adenine positions: {len(good_base)}')

    files = sorted(glob.glob(os.path.join(in_dir, '*_binarized.pickle')))
    if args.samples:
        wanted = set(args.samples)
        files = [f for f in files if os.path.basename(f).replace('_binarized.pickle', '') in wanted]
    if not files:
        sys.exit(f'No *_binarized.pickle files found in {in_dir} (samples filter: {args.samples})')
    print(f'Found {len(files)} sample file(s) in {in_dir}')

    for fpath in files:
        sample = os.path.basename(fpath).replace('_binarized.pickle', '')
        todo = []
        for t in args.t_values:
            out_path = os.path.join(out_dir, f'{sample}_HMMres_t{t}.pickle')
            if os.path.exists(out_path) and not args.overwrite:
                print(f'[{sample}] t={t}: exists, skipping')
            else:
                todo.append((t, out_path))
        if not todo and not args.validate:
            continue

        print(f'\n[{sample}] loading {fpath}')
        with open(fpath, 'rb') as f:
            meth = as_dict(pickle.load(f))
        zmws = list(meth.keys())
        first = next(iter(meth.values()))
        if len(first) != len(good_ind):
            raise ValueError(f'[{sample}] row length {len(first)} != number of A/T sites {len(good_ind)}')
        print(f'[{sample}] {len(zmws):,} molecules')

        if args.validate > 0:
            if not validate_against_t1(sample, meth, args, good_ind, good_base, posmprob, negmprob, ref_len):
                sys.exit(f'[{sample}] VALIDATION FAILED: t=1 does not reproduce the existing t=1 file. Stopping.')

        for t, out_path in todo:
            res = run_hmm(meth, zmws, good_ind, good_base, posmprob, negmprob, ref_len,
                          t / 1000, f'{sample} t={t}')
            assert len(res) == len(zmws)
            tmp_path = out_path + '.tmp'
            with open(tmp_path, 'wb') as fout:
                pickle.dump(res, fout, protocol=4)
            os.replace(tmp_path, out_path)  # a partially written file is never mistaken for a finished one
            print(f'[{sample}] saved {out_path}')
            del res

        del meth

    print('\nDone.')


if __name__ == '__main__':
    main()
