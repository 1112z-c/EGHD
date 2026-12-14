#!/usr/bin/env python3
"""Independent EGHD research-question experiment. Run inside the repository's EGHD_RQ_Experiments directory."""
import os,sys,argparse,json,csv,ast,subprocess,time
from pathlib import Path
import numpy as np
os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
ROOT=Path(__file__).resolve().parent
BASE=ROOT/'base'
# E2E_V2_HOS working directory is the parent of EGHD_RQ_Experiments.
# The original run_lsot.py resolves ../Salesforce and ../data from there.
os.chdir(ROOT.parent)
sys.path.insert(0,str(BASE))

def load_model(checkpoint, device):
    import torch
    from types import SimpleNamespace
    from run_lsot import build_model
    a=SimpleNamespace(dropout=.1,func_conv_dim=300,func_conv_kernel=3,line_scale=16.,line_margin=.2)
    tok,model=build_model(a)
    weights=torch.load(checkpoint,map_location='cpu',weights_only=False)
    model.load_state_dict(weights,strict=True)
    model.to(device).eval()
    return tok,model

def iter_examples(csvpath,tok,device,batch_size=8,limit=0):
    import torch,pandas as pd
    from types import SimpleNamespace
    from run_lsot import DeepVulMatchCSV
    args=SimpleNamespace(seed=123456,max_num_statements=155,max_tokens_per_statement=20)
    data=DeepVulMatchCSV(tok,args,str(csvpath))
    from torch.utils.data import DataLoader
    n=0
    for batch in DataLoader(data,batch_size=batch_size,shuffle=False,num_workers=0):
        yield tuple(x.to(device) for x in batch), n
        n+=batch[0].size(0)
        if limit and n>=limit: break

import torch,pandas as pd
from sklearn.metrics import precision_recall_fscore_support

def collect(csvpath,ckpt,device,batch_size,limit):
    tok,model=load_model(ckpt,device);positive=[];negative=[];records=[]
    with torch.no_grad():
        for batch,start in iter_examples(csvpath,tok,device,batch_size,limit):
            ids,mask,lab,fl,nst=batch; pred=model(ids,mask)
            emb=pred['line_metric_features'].detach().cpu().numpy();probs=pred['line_probs'].detach().cpu().numpy();yy=lab.cpu().numpy();mm=mask.cpu().numpy()
            for i in range(len(emb)):
                valid=mm[i].astype(bool);e=emb[i,valid];y=yy[i,valid].astype(int);pr=probs[i,valid]
                for j in range(len(e)):
                    records.append([start+i,j,y[j],pr[j]])
                    (positive if y[j] else negative).append(e[j])
    return np.asarray(positive,dtype=np.float32),np.asarray(negative,dtype=np.float32),pd.DataFrame(records,columns=['sample_index','line_index','label','probability'])

def main():
    from sklearn.neighbors import NearestNeighbors
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    a=argparse.ArgumentParser(description='RQ3: nearest opposite-class lines and HOS overlap')
    a.add_argument('--csv',default='../data/processed_test.csv');a.add_argument('--checkpoint',default='./saved_models_E2E_V2_HOS/checkpoint-best/E2E_V2_HOS.bin');a.add_argument('--reference-checkpoint',default='')
    a.add_argument('--output',default='results/RQ3');a.add_argument('--device',default='cuda:0');a.add_argument('--batch-size',type=int,default=8);a.add_argument('--limit',type=int,default=0);a.add_argument('--threshold',type=float,default=.5);a.add_argument('--max-points',type=int,default=15000)
    args=a.parse_args();out=ROOT/args.output;out.mkdir(parents=True,exist_ok=True)
    # Mirror stdout/stderr (including exceptions) to RQ-local run.log.
    import atexit
    class _DualWriter:
        def __init__(self, original, log): self.original=original; self.log=log
        def write(self, msg):
            self.original.write(msg); self.log.write(msg); self.log.flush()
        def flush(self): self.original.flush(); self.log.flush()
        def isatty(self): return self.original.isatty()
    logfile=(outdir if 'outdir' in locals() else out)/'run.log'
    logstream=logfile.open('w',encoding='utf-8',buffering=1)
    original_stdout,original_stderr=sys.stdout,sys.stderr
    sys.stdout=_DualWriter(original_stdout,logstream)
    sys.stderr=_DualWriter(original_stderr,logstream)
    atexit.register(logstream.flush)
    print('RQ started:',time.strftime('%Y-%m-%d %H:%M:%S'),'log=',logfile,flush=True)

    allstats=[]
    for tag,checkpoint in [('EGHD',args.checkpoint)]+([('E2E_V2',args.reference_checkpoint)] if args.reference_checkpoint else []):
        pos,neg,records=collect(args.csv,checkpoint,args.device,args.batch_size,args.limit)
        if not len(pos) or not len(neg): raise RuntimeError('Both line classes are required')
        rng=np.random.default_rng(123456);pos=pos[rng.choice(len(pos),min(args.max_points,len(pos)),replace=False)];neg=neg[rng.choice(len(neg),min(args.max_points,len(neg)),replace=False)]
        nn=NearestNeighbors(n_neighbors=1,metric='cosine').fit(neg);dist,_=nn.kneighbors(pos);sim=1-dist[:,0]
        np.savez_compressed(out/f'{tag}_opposite_neighbors.npz',similarity=sim,positive=pos,negative=neg)
        records.to_csv(out/f'{tag}_line_predictions.csv',index=False)
        y=records.label.to_numpy(); yp=(records.probability.to_numpy()>=args.threshold).astype(int)
        pre,rec,f1,_=precision_recall_fscore_support(y,yp,average='binary',zero_division=0)
        stats={'model':tag,'positive_lines':int((y==1).sum()),'negative_lines':int((y==0).sum()),'line_precision':float(pre),'line_recall':float(rec),'line_f1':float(f1),'mean_max_crossclass_similarity':float(sim.mean()),'p90_max_crossclass_similarity':float(np.quantile(sim,.9))}
        allstats.append(stats)
    pd.DataFrame(allstats).to_csv(out/'RQ3_comparison.csv',index=False)
    print(json.dumps(allstats,indent=2))
if __name__=='__main__':main()
