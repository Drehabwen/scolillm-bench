"""Independent checks from aggregate files only. Never reads a sequence-level input."""
from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1]/'results'
def table(n):return pd.read_csv(R/(n+'.csv'),index_col='id')
def same(a,b):np.testing.assert_allclose(a,b,atol=1e-9,rtol=0,equal_nan=True)
def metrics(m):
 diag=m.diagonal(axis1=-2,axis2=-1)
 return (2*diag/(m.sum(-2)+m.sum(-1))).mean(-1)
def div(a,b):return a/b if b else np.nan
d=table('direct');s=table('systems');a=table('ablation');g=table('sparse');p=table('paired')
assert d.n.sum()==17948 and d.excluded.sum()==28 and len(d)==24
out=table('responses');same(out.ok.sort_index(),d.n.sort_index());assert out.no_text_length.sum()==28
cm={}
for id,r in pd.concat([d,s,a,g]).iterrows():
 m=np.fromstring(r.matrix,dtype=int,sep=' ');k=int(len(m)**.5);m=m.reshape(k,k);cm[id]=m
 same([m.sum(),metrics(m),np.mean(m.diagonal()/m.sum(1)),m.trace()/m.sum()],[r.n,r.f1,r.ba,r.accuracy])
 tn,fp,fn,tp=m[0,0],m[0,1:].sum(),m[1:,0].sum(),m[1:,1:].sum()
 same([tn,fp,fn,tp],[r.TN,r.FP,r.FN,r.TP])
 same([tp/(tp+fn),tn/(tn+fp),div(tp,tp+fp),div(tn,tn+fn),metrics(np.array([[tn,fp],[fn,tp]]))],[r.sens,r.spec,r.ppv,r.npv,r.binary_F1])
print('Verified',len(cm),'matrices, point metrics, coverage and operating points.')
joint=table('joint_counts')
for family,seed in [(p.iloc[:6],20261230),(a,20261231)]:
 rng=np.random.default_rng(seed);ps=[]
 for id,r in family.iterrows():
  pairs=np.fromstring(joint.loc[id,'counts'],dtype=int,sep=' ').reshape(3,3,3)
  m0=pairs.sum(2);m1=pairs.sum(1);same(m0,cm[id]);same(m1,cm['LR'])
  delta=metrics(m0)-metrics(m1);same(delta,r.delta)
  perm=np.tile(m0,(49999,1,1))
  for y,i,j in np.argwhere(pairs):
   if i!=j:
    coins=rng.binomial(pairs[y,i,j],.5,size=49999)
    perm[:,y,i]-=coins;perm[:,y,j]+=coins
  pv=(1+(abs(metrics(perm)-metrics(m0+m1-perm))>=abs(delta)-1e-14).sum())/50000
  same(pv,r.p);ps.append(pv)
 order=np.argsort(ps);adj=0
 for k,i in enumerate(order):
  adj=min(1,max(adj,(len(ps)-k)*ps[i]));same(adj,family.iloc[i].holm)
print('Verified both paired randomization families and Holm corrections.')
z=table('curves')
for id,r in table('discrimination').iterrows():
 c=z.loc[id];same(np.trapezoid(c.tpr,c.fpr),r.auc);same(np.diff(c.recall)@c.precision.to_numpy()[1:],r.ap)
print('Verified all seven AUC and AP pairs from threshold coordinates.')
for id,r in table('prevalence').iterrows():
 pos=(r.pi);neg=1-pos;v=pd.concat([d,s]).loc[id]
 tp=v.sens*pos;tn=v.spec*neg;fp=neg-tn;fn=pos-tp
 same([div(tp,tp+fp),div(tn,tn+fn)],[r.ppv,r.npv])
print('Verified all label-frequency scenarios.')
print('PASS. Exact sequence bootstrap replication and model refits require the authorized archive.')
