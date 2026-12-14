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

import torch
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    a=argparse.ArgumentParser(description='RQ2: paired evidence intervention, off-line test diagnostics')
    a.add_argument('--csv',default='../data/processed_test.csv'); a.add_argument('--checkpoint',default='./saved_models_E2E_V2_HOS/checkpoint-best/E2E_V2_HOS.bin')
    a.add_argument('--output',default='results/RQ2'); a.add_argument('--device',default='cuda:0');a.add_argument('--batch-size',type=int,default=8);a.add_argument('--limit',type=int,default=0)
    a.add_argument('--cbi-margin',type=float,default=.5);a.add_argument('--similarity-weight',type=float,default=.5)
    args=a.parse_args(); outdir=ROOT/args.output;outdir.mkdir(parents=True,exist_ok=True)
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

    tok,model=load_model(args.checkpoint,args.device);rows=[]
    with torch.no_grad():
        for batch,start in iter_examples(args.csv,tok,args.device,args.batch_size,args.limit):
            ids,mask,labels,fl,_=batch
            h=model.encode_statements(ids,mask)
            line_logits,_,_=model.line_head(h)
            flogits,_=model.func_head(h,mask)
            mil=model._smooth_mil_probability(line_logits,mask)
            vm,sm,eligible=model._build_hard_pseudo_evidence_masks(h,labels,mask,line_logits,fl,args.similarity_weight)
            if not eligible.any(): continue
            anchor=model._safe_context_anchor(h,labels,mask)
            variants=[h.masked_fill(vm.unsqueeze(-1),0),model._replace_masked_lines(h,vm,anchor),h.masked_fill(sm.unsqueeze(-1),0),model._replace_masked_lines(h,sm,anchor)]
            # match original intervention: disable dropout in function head
            old=model.func_head.training;model.func_head.eval()
            origin=model._vulnerability_margin(model.func_head(h,mask)[0])
            margins=[model._vulnerability_margin(model.func_head(v,mask)[0]) for v in variants]
            model.func_head.train(old)
            dv0=origin-margins[0];dvr=origin-margins[1];ds0=origin-margins[2];dsr=origin-margins[3]
            dv=torch.minimum(dv0,dvr);ds=torch.maximum(ds0,dsr)
            for j in torch.where(eligible)[0].tolist():
                rows.append({'sample_index':start+j,'func_true':int(fl[j]),'dv_zero':float(dv0[j]),'dv_replace':float(dvr[j]),'ds_zero':float(ds0[j]),'ds_replace':float(dsr[j]),'dv':float(dv[j]),'ds':float(ds[j]),'gap':float(dv[j]-ds[j]),'margin_satisfied':int(float(dv[j]-ds[j])>=args.cbi_margin)})
    if not rows: raise RuntimeError('No eligible vulnerable functions with valid negative controls')
    df=pd.DataFrame(rows);df.to_csv(outdir/'intervention_per_function.csv',index=False)
    summary={'eligible_functions':len(df),'dv_mean':float(df.dv.mean()),'ds_mean':float(df.ds.mean()),'gap_mean':float(df.gap.mean()),'margin_satisfied_ratio':float(df.margin_satisfied.mean())}
    (outdir/'summary.json').write_text(json.dumps(summary,indent=2))
    plt.figure(figsize=(6,5));plt.scatter(df.ds,df.dv,s=10,alpha=.45);plt.axline((0,args.cbi_margin),slope=1,color='gray',ls='--');plt.xlabel('Hard-benign effect Δs');plt.ylabel('True-vulnerability effect Δv');plt.title('RQ2: evidence intervention on held-out functions');plt.tight_layout();plt.savefig(outdir/'RQ2_intervention_scatter.pdf');plt.close()
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
