"""Optional future experiment. No study data or published result is produced by --self-test.
Usage: python analysis/full_rate.py authorized.npz --out outside_project_folder
Required NPZ with numeric pose (n,300,17,3), label_id (0 N,1 B,2 P), unicode split
('train'/'test'), sample_id. Optional subject_id for overlap audit. No pickle reads.
Inputs are native COCO x,y,confidence channels. No hyperparameter search.
"""
import numpy as np, argparse, json
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix,f1_score,balanced_accuracy_score
from pathlib import Path
from threadpoolctl import threadpool_limits
threadpool_limits(1)
def build(x):
 x=x.astype(np.float32,copy=True)
 if x.ndim!=4 or x.shape[1:]!=(300,17,3) or not np.isfinite(x).all():raise ValueError('Check shape and finite values')
 xy=x[:,:,:,:2];hip=xy[:,:,[11,12]].mean(2);shoulder=xy[:,:,[5,6]].mean(2)
 length=np.linalg.norm(shoulder-hip,axis=2)
 if (length<.001).mean()>.01:raise ValueError('More than 1% degenerate torso frames; inspect input quality')
 xy-=hip[:,:,None,:];xy/=np.maximum(.001,length[:,:,None,None])
 # Frontal projection proxies only; no claim of calibrated joint angles or heel strikes.
 signals=[xy[:,:,5,1]-xy[:,:,6,1],xy[:,:,11,1]-xy[:,:,12,1],
          xy[:,:,[5,6],0].mean(2),xy[:,:,0,0]-xy[:,:,[5,6],0].mean(2),
          xy[:,:,13,1]-xy[:,:,14,1],xy[:,:,15,1]-xy[:,:,16,1],
          xy[:,:,15,0]-xy[:,:,16,0]]
 z=np.stack(signals,axis=2).astype(float)
 return np.c_[x.mean(1).reshape(len(x),51),x.std(1).reshape(len(x),51)],z
def temporal(z):
 # Seven channels, five lags, two measures per lag. Correlation uses centered signals.
 a=z-z.mean(1,keepdims=True);out=[]
 for h in [1,3,5,10,15]:
  l,r=a[:,:-h],a[:,h:]
  out+=[abs(l-r).mean(1),(l*r).sum(1)/np.sqrt((l*l).sum(1)*(r*r).sum(1)+1e-12)]
 return np.hstack(out)
def assess(x,y,tr):
 model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=5000,C=1,class_weight='balanced',random_state=20261224))
 p=model.fit(x[tr],y[tr]).predict(x[~tr]);v=y[~tr]
 return dict(d=x.shape[1],macro_f1=f1_score(v,p,average='macro',labels=[0,1,2]),ba=balanced_accuracy_score(v,p),
             confusion=confusion_matrix(v,p,labels=[0,1,2]).tolist())
def run(pose,y,tr,seed=20261230):
 base,z=build(pose);lags=temporal(z);rng=np.random.default_rng(seed)
 shuffled=z[np.arange(len(z))[:,None],rng.random(z.shape[:2]).argsort(1)]
 return {name:assess(x,y,tr) for name,x in [('pooled_102',base),('lag_only',lags),('pooled_plus_lag',np.c_[base,lags]),('shuffled_control',np.c_[base,temporal(shuffled)])]}
if __name__=='__main__':
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('archive',nargs='?');ap.add_argument('--out',type=Path);ap.add_argument('--self-test',action='store_true');a=ap.parse_args()
 if a.self_test:
  q=np.random.default_rng(42).normal(size=(30,300,17,3));q[:,:,:,2]=.9
  r=run(q,np.arange(30)%3,np.arange(30)<18);assert [v['d'] for v in r.values()]==[102,70,172,172]
  assert all(np.sum(v['confusion'])==12 for v in r.values())
  print('Synthetic functional test passed. No study results.');quit()
 if not a.archive or not a.out:ap.error('Pass NPZ and --out, or --self-test')
 z=np.load(a.archive,allow_pickle=False);x=z['pose'];y=z['label_id'];split=z['split'].astype(str);tr=split=='train'
 assert x.shape[0]==len(np.unique(z['sample_id']))==len(y)==len(split)==1493
 assert set(split)=={'train','test'} and np.array_equal(np.bincount(y[tr]),[596,74,74]) and np.array_equal(np.bincount(y[~tr]),[204,126,419])
 linked='subject_id' in z
 if linked:
  gid=z['subject_id'].astype(str)
  assert len(gid)==len(y) and not any(v.strip().lower() in ('','nan','none','na','null') for v in gid)
  if set(gid[tr])&set(gid[~tr]):raise ValueError('Participant overlap detected. Establish a grouped validation protocol before interpretation.')
 res={'status':'new full-rate analysis; outside the manuscript','participant_disjoint_checked':linked,'models':run(x,y,tr)}
 a.out.mkdir(exist_ok=True,parents=True)
 with (a.out/'full_rate_new.json').open('x') as f:json.dump(res,f,indent=2)
