#!/usr/bin/env python3
"""Continue the original ten-split benchmark for digits only, using saved checkpoints."""
import argparse, time, warnings
from pathlib import Path
from argparse import Namespace
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
import benchmark_adaptive_koad as bench

p=argparse.ArgumentParser()
p.add_argument('--outdir',type=Path,required=True)
p.add_argument('--start',type=int,required=True)
p.add_argument('--end',type=int,required=True)
p.add_argument('--epochs',type=int,default=20)
p.add_argument('--rank',type=int,default=4)
p.add_argument('--prototypes',type=int,default=48)
p.add_argument('--batch-size',type=int,default=192)
p.add_argument('--learning-rate',type=float,default=0.012)
p.add_argument('--epsilon',type=float,default=0.05)
p.add_argument('--b-ratio',type=float,default=0.35)
p.add_argument('--linear-C',type=float,default=0.01)
args=p.parse_args()
if args.start < 1 or args.end > 10 or args.start > args.end: raise ValueError('repeat range must be within 1..10')
checkpoint=args.outdir/'adaptive_koad_benchmark_checkpoint.csv'
raw_rows=pd.read_csv(checkpoint).to_dict('records') if checkpoint.exists() else []
# Avoid accidental duplicate split rows.
raw_rows=[r for r in raw_rows if not (r['Dataset']=='Optical Handwritten Digits' and args.start <= int(r['Repeat']) <= args.end)]
ds=load_digits(as_frame=True); X=ds.data.copy(); y=np.asarray(ds.target)
splits=list(StratifiedShuffleSplit(n_splits=10,test_size=0.25,random_state=42).split(X,y))
cfg=Namespace(prototypes=args.prototypes,rank=args.rank,epochs=args.epochs,batch_size=args.batch_size,
              learning_rate=args.learning_rate,epsilon=args.epsilon,b_ratio=args.b_ratio,linear_C=args.linear_C)
with threadpool_limits(limits=1):
 for rep in range(args.start,args.end+1):
  train_idx,test_idx=splits[rep-1]
  Xtr,Xte=X.iloc[train_idx],X.iloc[test_idx]; ytr,yte=y[train_idx],y[test_idx]
  method_seed=42 + rep - 1 + 2*1000
  templates=bench.make_all_models(Xtr,cfg,method_seed)
  for name in bench.METHOD_ORDER:
   model=bench.fresh(templates[name],method_seed)
   with warnings.catch_warnings():
    warnings.simplefilter('ignore',category=ConvergenceWarning)
    warnings.simplefilter('ignore',category=UserWarning)
    warnings.simplefilter('ignore',category=RuntimeWarning)
    t0=time.perf_counter(); model.fit(Xtr,ytr); fit_s=time.perf_counter()-t0
    t1=time.perf_counter(); pred=model.predict(Xte); pred_s=time.perf_counter()-t1
   row={'Dataset':'Optical Handwritten Digits','Repeat':rep,'Method':name,
        'Accuracy':accuracy_score(yte,pred),'Balanced accuracy':balanced_accuracy_score(yte,pred),
        'Macro F1':f1_score(yte,pred,average='macro',zero_division=0),
        'Fit time (s)':fit_s,'Predict time (s)':pred_s,'Total time (s)':fit_s+pred_s}
   if name=='Adaptive KoAD (learned a,b,c functions)':
    cl=model.named_steps['adaptive_koad']; row['Adaptive training accuracy']=cl.training_accuracy_; row['Final training loss']=cl.training_loss_[-1]
   raw_rows.append(row)
  pd.DataFrame(raw_rows).to_csv(checkpoint,index=False)
  print(f'digits split {rep}/10 checkpointed',flush=True)
