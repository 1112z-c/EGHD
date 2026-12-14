#!/usr/bin/env python3
"""Independent EGHD research-question experiment. Run inside the repository's EGHD_RQ_Experiments directory."""
import os,sys,argparse,json,csv,ast,subprocess,time
from pathlib import Path
import numpy as np
os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
ROOT=Path(__file__).resolve().parent
BASE=ROOT/'base'
sys.path.insert(0,str(BASE))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
 a=argparse.ArgumentParser(description='RQ3 representation overlap distribution from saved NPZ')
 a.add_argument('--npz',required=True);a.add_argument('--comparison-npz',default='');a.add_argument('--output',default='results/RQ3/RQ3_crossclass_similarity.pdf');z=a.parse_args()
 fig,ax=plt.subplots(figsize=(7,5))
 for name,path in [('EGHD',z.npz)]+([('E2E-V2',z.comparison_npz)] if z.comparison_npz else []):
  d=np.load(path);v=d['similarity'];ax.hist(v,bins=50,density=True,histtype='step',linewidth=2,label=f'{name} (n={len(v)})')
 ax.set_xlabel('Nearest opposite-class cosine similarity');ax.set_ylabel('Density');ax.legend();ax.set_title('RQ3: hard cross-class overlap');fig.tight_layout();Path(z.output).parent.mkdir(parents=True,exist_ok=True);fig.savefig(z.output);plt.close(fig)
if __name__=='__main__':main()
