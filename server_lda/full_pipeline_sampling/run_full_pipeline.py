"""Grouped LDA bootstrap and independent-Poisson control for number-simplex geometry."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from scipy.spatial.distance import pdist
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent
SUBJECTS = ['YFM','YFS','YFT','YGE']
MODES = ['reference','bootstrap','null','null_bootstrap']
CLASSES = np.arange(1,10)
SEED = 42
VERSION = 'grouped_v1'


def class_group_counts(y, groups):
    return np.array([len(np.unique(groups[y == k])) for k in CLASSES])


def make_folds(y, groups, k):
    # A fixed fold count within each observed/permutation comparison.
    if class_group_counts(y, groups).min() < 2 or np.bincount(y, minlength=10)[1:].min() < k:
        return None
    for seed in range(42,50):
        cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
        folds = list(cv.split(np.zeros(len(y)), y, groups))
        if all(len(te) and np.array_equal(np.unique(y[tr]), CLASSES)
               and not np.intersect1d(groups[tr],groups[te]).size for tr,te in folds):
            return folds
    return None


def observed_folds(y, groups):
    for k in range(min(10,int(class_group_counts(y,groups).min())),1,-1):
        folds = make_folds(y,groups,k)
        if folds is not None:
            return k, folds
    return None, None


def permute_trials(y, buckets, rng):
    # Permute entire ordered label vectors among source trials of equal size.
    # Performed before bootstrap indexing, so duplicates inherit the same labels.
    yp = y.copy()
    for rows in buckets.values():
        for dest, src in zip(rows, rng.permutation(len(rows))):
            yp[dest] = y[rows[src]]
    return yp


def prepare_permutations(y0, groups0, idx, k, n_perm, rng):
    buckets = {}
    for t in np.unique(groups0):
        rows = np.flatnonzero(groups0 == t)
        buckets.setdefault(len(rows), []).append(rows)
    g = groups0[idx]
    permutations = []
    attempts = 0
    while len(permutations) < n_perm and attempts < 100*n_perm:
        attempts += 1
        yp = permute_trials(y0,buckets,rng)[idx]
        folds = make_folds(yp,g,k)
        if folds is not None:
            permutations.append((yp,folds))
    return permutations, attempts


def keep_features(X,y):
    within = np.zeros(X.shape[1])
    for k in CLASSES:
        a = X[y == k]
        within += len(a)*a.var(axis=0)
    return within > 0


def accuracy(X,y,gamma,folds):
    pred = np.full(len(y),-1,dtype=int)
    for tr,te in folds:
        keep = keep_features(X[tr],y[tr])
        if not keep.any():
            pred[te] = 1  # same fallback as original lda_core
            continue
        model = LinearDiscriminantAnalysis(solver='lsqr',shrinkage=gamma,priors=np.ones(9)/9)
        model.fit(X[tr][:,keep],y[tr])
        pred[te] = model.predict(X[te][:,keep])
    assert np.all(pred > 0)
    return float(np.mean(pred == y))


def components(X,y,gamma,max_components):
    keep = keep_features(X,y)
    if not keep.any():
        return np.empty((len(y),0))
    X = X[:,keep]
    if X.shape[1] == 1:
        return X.copy()
    model = LinearDiscriminantAnalysis(solver='lsqr',shrinkage=gamma,priors=np.ones(9)/9).fit(X,y)
    means = model.means_ - model.means_.mean(axis=0)
    sb = means.T @ means / len(CLASSES)
    vals,vecs = eigh(sb,model.covariance_)
    order = np.argsort(vals)[::-1]
    vals,vecs = vals[order],vecs[:,order]
    q = min(max_components,X.shape[1],8,int(np.count_nonzero(vals > max(vals[0],0)*1e-10)))
    return X @ vecs[:,:q]


def geometry(points):
    z = points - points.mean(axis=0)
    G = z @ z.T
    e = np.maximum(np.linalg.eigvalsh(G)[::-1],0)
    e = e[e > np.finfo(float).eps*max(G.shape)*e[0]]
    rank = len(e)
    p = e/e.sum() if rank else e
    d = pdist(points)
    mean = float(d.mean())
    v = np.diff(points,axis=0)
    den = np.linalg.norm(v[:-1],axis=1)*np.linalg.norm(v[1:],axis=1)
    good = den > 0
    angles = np.degrees(np.arccos(np.clip(np.sum(v[:-1]*v[1:],axis=1)[good]/den[good],-1,1)))
    return {'Affine rank':rank,'Effective rank':float(np.exp(-np.sum(p*np.log(p)))) if rank else 0.,
            'Participation ratio':float(1/np.sum(p*p)) if rank else 0.,
            'Mean pairwise distance':mean,'Distance CV':float(d.std()/mean) if mean else None,
            'Mean transition angle':float(angles.mean()) if len(angles) else None,
            'Normalized distance':mean/np.sqrt(points.shape[1])}


def init_worker(X_by_bin, y, folds, perms, gammas, threshold, max_components):
    global STATE
    STATE = X_by_bin,y,folds,perms,gammas,threshold,max_components


def analyze_neuron(neuron):
    X_by_bin,y,folds,perms,gammas,threshold,max_components = STATE
    best = -1.
    for b,X_all in X_by_bin.items():
        X = X_all[:,neuron,:]
        for gamma in gammas:
            score = accuracy(X,y,gamma,folds)
            if score > best:
                best,best_bin,best_gamma = score,b,gamma
    X = X_by_bin[best_bin][:,neuron,:]
    null = np.array([accuracy(X,yp,best_gamma,fp) for yp,fp in perms])
    pv = float((1+np.count_nonzero(null >= best))/(len(null)+1))
    Z = components(X,y,best_gamma,max_components) if pv <= threshold else np.empty((len(y),0))
    row = {'neuron':neuron,'best_bin_ms':int(best_bin),'best_gamma':float(best_gamma),
           'observed_accuracy':best,'p_value':pv,'selected':bool(pv <= threshold)}
    return neuron,row,Z


def run_one(data,subject,mode,iteration,workers):
    X0,y0,g0 = data['X_base'],data['y'].astype(int),data['trial_ids'].astype(int)
    base = int(data['base_bin_ms'].item())
    bins = data['bin_sizes'].astype(int)
    gammas = data['shrinkages'].astype(float)
    threshold = float(data['p_threshold'].item())
    max_components = int(data['max_components'].item())
    n_perm = int(data['n_permutations'].item())
    # Separate RNG streams for resampling, permutations and simulated counts.
    streams = np.random.SeedSequence([SEED,SUBJECTS.index(subject),MODES.index(mode),iteration]).spawn(3)
    rb,rp,rn = [np.random.default_rng(s) for s in streams]
    start = time.perf_counter()
    out = {'subject':subject,'mode':mode,'iteration':iteration,'version':VERSION,'n_permutations':n_perm}
    def finish(status):
        out.update(status=status,seconds=time.perf_counter()-start)
        return out
    if mode in ('null','null_bootstrap'):
        # Estimate pooled neuron-by-time-bin expected counts on original data.
        X0 = rn.poisson(X0.mean(axis=0),size=X0.shape)
    unique = np.unique(g0)
    if mode in ('bootstrap','null_bootstrap'):
        trial_rows = {t:np.flatnonzero(g0==t) for t in unique}
        sampled = rb.choice(unique,size=len(unique),replace=True)
        idx = np.concatenate([trial_rows[t] for t in sampled])
    else:
        idx = np.arange(len(y0))
    y,g = y0[idx],g0[idx]
    counts = np.bincount(y,minlength=10)[1:]
    group_counts = class_group_counts(y,g)
    out.update(presentations=len(y),unique_trials=len(np.unique(g)),class_counts=counts.tolist(),class_group_counts=group_counts.tolist())
    if np.any(counts==0):
        return finish('missing_class')
    k,folds = observed_folds(y,g)
    if folds is None:
        return finish('invalid_grouped_cv')
    out['cv_folds'] = k
    perms,attempts = prepare_permutations(y0,g0,idx,k,n_perm,rp)
    out.update(permutation_attempts=attempts,valid_permutations=len(perms))
    if len(perms)!=n_perm:
        return finish('insufficient_valid_permutations')
    X = X0[idx]
    M,N,B = X.shape
    X_by_bin = {int(b):X.reshape(M,N,B//(int(b)//base),int(b)//base).sum(axis=-1).astype(float) for b in bins}
    args = (X_by_bin,y,folds,perms,gammas,threshold,max_components)
    result = {}
    if workers == 1:
        init_worker(*args)
        for j in range(N):
            j,row,Z = analyze_neuron(j)
            result[j] = row,Z
    else:
        # Linux fork avoids copying all feature matrices to each worker.
        with ProcessPoolExecutor(max_workers=min(workers,N),mp_context=mp.get_context('fork'),initializer=init_worker,initargs=args) as pool:
            fs = [pool.submit(analyze_neuron,j) for j in range(N)]
            for f in as_completed(fs):
                j,row,Z = f.result()
                result[j] = row,Z
                if len(result)%32==0 or len(result)==N:
                    print(f'  neurons: {len(result)}/{N}',flush=True)
    rows = [result[j][0] for j in range(N)]
    blocks = [result[j][1] for j in range(N)]
    Zraw = np.concatenate(blocks,axis=1)
    valid = Zraw.std(axis=0)>1e-12
    D = int(valid.sum())
    offsets = np.cumsum([0]+[a.shape[1] for a in blocks])
    out.update(neurons=N,selected_neurons=sum(r['selected'] for r in rows),
               contributing_neurons=sum(bool(valid[offsets[j]:offsets[j+1]].any()) for j in range(N)),
               feature_dimension=D,neuron_results=rows)
    if D==0:
        return finish('no_features')
    Z = Zraw[:,valid]
    Z = (Z-Z.mean(axis=0))/Z.std(axis=0)
    centroids = np.stack([Z[y==c].mean(axis=0) for c in CLASSES])
    out.update(geometry(centroids))
    return finish('ok')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--subjects',nargs='+',choices=SUBJECTS,default=SUBJECTS)
    p.add_argument('--mode',nargs='+',choices=MODES,default=['bootstrap'])
    p.add_argument('--iterations',type=int,default=1)
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    if args.iterations<1 or args.workers<1:
        p.error('positive iterations/workers required')
    os.umask(0o077)
    outdir=ROOT/f'checkpoints_{VERSION}'
    outdir.mkdir(exist_ok=True)
    for mode in args.mode:
        for subject in args.subjects:
            with np.load(ROOT/f'{subject}_full_pipeline_input.npz',allow_pickle=False) as f:
                data={k:f[k] for k in f.files}
            for i in range(1 if mode=='reference' else args.iterations):
                path=outdir/f'{mode}_{subject}_{i:04d}.json'
                if path.exists():
                    print(f'SKIP {mode} {subject} {i}',flush=True)
                    continue
                print(f'START {mode} {subject} {i}',flush=True)
                row=run_one(data,subject,mode,i,args.workers)
                tmp=path.with_suffix('.tmp')
                tmp.write_text(json.dumps(row,allow_nan=False),encoding='utf-8')
                os.replace(tmp,path)
                print(json.dumps({k:v for k,v in row.items() if k!='neuron_results'}),flush=True)
    # Rebuild compact summary from every saved checkpoint, including failures.
    import pandas as pd
    rows=[]
    for path in sorted(outdir.glob('*.json')):
        row=json.loads(path.read_text(encoding='utf-8'))
        row.pop('neuron_results',None)
        rows.append(row)
    df=pd.DataFrame(rows)
    tmp=ROOT/f'full_pipeline_summary_{VERSION}.tmp'
    df.to_csv(tmp,index=False)
    os.replace(tmp,ROOT/f'full_pipeline_summary_{VERSION}.csv')
    print('ANALYSIS COMPLETE',flush=True)
    print(df[['mode','subject','iteration','status','seconds']].to_string(index=False),flush=True)

if __name__=='__main__':
    main()
