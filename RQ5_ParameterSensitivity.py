#!/usr/bin/env python3
"""Independent EGHD research-question experiment. Run inside the repository's EGHD_RQ_Experiments directory."""
import os,sys,argparse,json,csv,ast,subprocess,time
from pathlib import Path
import numpy as np
os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
ROOT=Path(__file__).resolve().parent
BASE=ROOT/'base'
sys.path.insert(0,str(BASE))

def run_variant(name,overrides,root_output,seed=123456,execute=False,epochs=None):
    import shlex
    sh=(BASE/'train_e2e_cbi.sh').read_text()
    start=sh.index('python run_lsot.py \\') if 'python run_lsot.py \\' in sh else sh.index('python run_lsot.py \
')
    # Parse the python command directly without invoking the parent shell redirect / tee.
    lines=[]
    for ln in sh[start:].splitlines():
        if not lines and not ln.lstrip().startswith('python '):continue
        if lines and not ln.startswith(' ') and not ln.rstrip().endswith('\\'):break
        lines.append(ln.strip().rstrip('\\').strip())
        if '--tsne_perplexity' in ln:break
    cmd=shlex.split(' '.join(lines))
    cmd[0]=sys.executable;cmd[1]=str(BASE/'run_lsot.py')
    def setarg(k,v):
        flag='--'+k.replace('_','-') if False else '--'+k
        if flag in cmd:cmd[cmd.index(flag)+1]=str(v)
        else:cmd.extend([flag,str(v)])
    for k,v in overrides.items():setarg(k,v)
    out=Path(root_output)/name;out.mkdir(parents=True,exist_ok=True)
    setarg('output_dir',out.resolve());setarg('model_name',name+'.bin');setarg('seed',seed)
    if epochs is not None:setarg('epochs',epochs)
    if '--export_train_tsne' in cmd:cmd.remove('--export_train_tsne')
    for x in ['--fun_tsne_pdf','--line_tsne_pdf','--tsne_max_functions_per_class','--tsne_max_lines_per_class','--tsne_perplexity']:
        if x in cmd: ix=cmd.index(x);del cmd[ix:ix+2]
    if '--checkpoint' in cmd:raise RuntimeError('RQ experiments must train from scratch')
    log=out/'train.log'
    (out/'command.txt').write_text(shlex.join(cmd)+'\n',encoding='utf-8')
    if not execute:
        print('PLAN',name,shlex.join(cmd))
        return
    env=os.environ.copy()
    env.update({'PYTHONUNBUFFERED':'1','TOKENIZERS_PARALLELISM':'false'})
    started=time.time()
    status={'experiment':name,'status':'running','command':shlex.join(cmd),
            'start_time':time.strftime('%Y-%m-%d %H:%M:%S')}
    (out/'status.json').write_text(json.dumps(status,indent=2,ensure_ascii=False),encoding='utf-8')
    rc=-1
    try:
        with log.open('w',encoding='utf-8',buffering=1) as fo:
            proc=subprocess.Popen(cmd,cwd=str(ROOT.parent),stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,text=True,bufsize=1,env=env)
            for line in proc.stdout:
                fo.write(line);sys.stdout.write(line);sys.stdout.flush()
            rc=proc.wait()
    finally:
        status.update({'returncode':rc,'status':'success' if rc==0 else 'failed',
                       'duration_seconds':round(time.time()-started,2),
                       'end_time':time.strftime('%Y-%m-%d %H:%M:%S'),
                       'log':str(log.resolve())})
        # Note: returned metrics are in the validation log and checkpoint metadata.
        (out/'status.json').write_text(json.dumps(status,indent=2,ensure_ascii=False),encoding='utf-8')
    if rc:
        raise RuntimeError(f'Variant {name} failed with exit code {rc}; see {log}')

def main():
    a=argparse.ArgumentParser(description='RQ5: one-factor-at-a-time sensitivity (trains from scratch)')
    a.add_argument('--execute',action='store_true');a.add_argument('--parameter',default='overlap_weight');a.add_argument('--epochs',type=int,default=None);a.add_argument('--seed',type=int,default=123456);a.add_argument('--output',default='results/RQ5');a.add_argument('--max-runs',type=int,default=0);a.add_argument('--value',type=float,default=None,help='Run exactly one parameter point; omit to sweep selected parameter')
    z=a.parse_args()
    grid={
      'line_margin':[0,.1,.2,.3],
      'overlap_weight':[0,.01,.03,.05,.1],
      'overlap_margin':[.1,.2,.3,.4,.5],
      'overlap_topk_pairs':[64,128,256,512],
      'cbi_weight':[0,.1,.2,.3],
      'cbi_margin':[.25,.5,1.,2.],
      'hard_similarity_weight':[0,.25,.5,.75,1.],
      'line_scale':[8,16,24,32],
      'necessity_weight':[0,.025,.05,.1],
      'stability_weight':[0,.05,.1,.2],
      'overlap_max_positive_lines':[32,64,128],
      'overlap_max_negative_lines':[128,256,512],
    }
    if z.parameter not in grid:raise SystemExit('Valid parameters: '+', '.join(grid))
    values=grid[z.parameter]
    if z.value is not None:
        candidates=[v for v in values if abs(float(v)-float(z.value))<1e-8]
        if not candidates:
            a.error('Value '+str(z.value)+' not in grid '+str(values))
        values=candidates
    values=values[:z.max_runs] if z.max_runs else values
    for v in values:
       name=f'{z.parameter}_{str(v).replace(".","p")}'
       run_variant(name,{z.parameter:v},ROOT/z.output/z.parameter,z.seed,z.execute,z.epochs)
if __name__=='__main__':main()
