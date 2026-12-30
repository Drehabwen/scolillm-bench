"""Local verification and aggregate export. Never saves sample keys, tokens or per-row features."""
from pathlib import Path
import numpy as np, pandas as pd, json, re, sys, hashlib
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score, precision_recall_curve, roc_curve
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from PIL import Image
from threadpoolctl import threadpool_limits
from pypdf import PdfReader
threadpool_limits(limits=1)
H=Path(sys.argv[1]); O=H/'04_results'; S=O/'scores'; A=H/'05_agentic_runs'; B=H/'03_benchmark'; V=H/'01_manuscript_v10'
R=Path(__file__).resolve().parents[1]/'results'; R.mkdir(exist_ok=True)
def read(p):return pd.read_csv(p,dtype={'sample_id':str})
def jsonl(p):return [json.loads(x) for x in p.read_text(encoding='utf-8-sig').splitlines() if x]
def write(name,data):
 pd.DataFrame(data).to_csv(R/(name+'.csv'),index=False,float_format='%.12g')
def check(a,b,tol=1e-10):
 assert np.allclose(a,b,atol=tol,rtol=0,equal_nan=True),(a,b)
def vec(x,l):return pd.Categorical(x,categories=l).codes.astype(int)
def matrix(y,p,k):return np.bincount(k*y+p,minlength=k*k).reshape(k,k)
def mf(c):
 den=c.sum(-2)+c.sum(-1)
 return np.divide(2*c.diagonal(axis1=-2,axis2=-1),den,out=np.zeros_like(den,dtype=float),where=den>0).mean(-1)
def boot(y,p,k,idx):
 z=(y*k+p)[idx]+np.arange(len(idx))[:,None]*k*k
 return mf(np.bincount(z.ravel(),minlength=len(idx)*k*k).reshape(-1,k,k))
def ci(b):return np.quantile(b,[.025,.975])
def ix(n,seed=20261224):return np.random.default_rng(seed).integers(0,n,(2000,n))
def ratio(a,b):return a/b if b else np.nan
def bm(y,p):
 c=matrix(y.astype(int),p.astype(int),2);tn,fp,fn,tp=c.flatten()
 return dict(TP=tp,FP=fp,TN=tn,FN=fn,sens=tp/(tp+fn),spec=tn/(tn+fp),ppv=ratio(tp,tp+fp),npv=ratio(tn,tn+fn),binary_F1=mf(c))
def row(id,y,p,k,idx):
 c=matrix(y,p,k);rec=c.diagonal()/c.sum(1);f=mf(c);check(f,f1_score(y,p,average='macro'))
 b=boot(y,p,k,idx);lo,hi=ci(b)
 d=dict(id=id,n=len(y),accuracy=c.trace()/len(y),f1=f,lo=lo,hi=hi,ba=rec.mean(),matrix=' '.join(map(str,c.flatten())))
 if k==3:d.update(rN=rec[0],rB=rec[1],rP=rec[2])
 d.update(bm(y>0,p>0));return d,b
def nums(f):return '\n'.join(p.extract_text() for p in PdfReader(f).pages)
files=[l.split('  ',1) for l in (H/'SHA256SUMS.txt').read_text(encoding='utf-8-sig').splitlines() if l]
assert all(hashlib.sha256((H/f).read_bytes()).hexdigest()==v for v,f in files)
print('Verified SHA256',len(files),flush=True)
m=read(O/'manifest_v2.csv');z=np.load(O/'features_102.npz')
L=['negative','neutral','positive'];T=['low_risk','suspicious'];X=z['X'];Y=z['label_id'].astype(int)
assert m.sample_id.is_unique and len(m)==1493 and m.subject_id.isna().all() and np.isfinite(X).all()
assert np.array_equal(m.sample_id,z['sample_id']) and np.array_equal(m.split,z['split'])
check(vec(m.label,L),Y);check(m.label_id,Y);check(vec(m.screening_label,T),Y>0)
check(np.select([m.sample_id.astype(int)<=492,m.sample_id.astype(int)<=1292],[2,0],default=1),Y)
te=m.split.eq('test').to_numpy();tr=~te;tm=m[te].set_index('sample_id');y=Y[te];pilot=tm.pilot.to_numpy(bool)
assert not m[tr].pilot.any();check(np.bincount(Y[tr]),[596,74,74]);check(np.bincount(y),[204,126,419]);check(np.bincount(y[pilot]),[27,17,56])
assert len(np.unique(X,axis=0))==len(X)
def fkey(a):return tuple(round(float(v),6) for v in a)
keys=[fkey(a) for a in X];assert len(set(keys))==len(X)
ft={d['sample_id']:d['features'] for d in jsonl(B/'inputs/features/test_features.jsonl')}
for sid,a in zip(tm.index,X[te]):assert tuple(ft[sid].values())==fkey(a)
for scope in ['pilot','test']:
 count=0
 for file in sorted((B/'requests'/scope).glob('*.jsonl')):
  rec=jsonl(file); ids=[r['sample_id'] for r in rec]
  assert sorted(ids)==sorted(tm.index[pilot] if scope=='pilot' else tm.index)
  for r in rec:
   sid=r['sample_id'];vision=r['track']=='vision'
   template=(V/'prompts'/(r['task']+'_'+r['prompt']+('_vision' if vision else '')+'.txt')).read_text()
   expected=template if vision else template.replace('{{INPUT_JSON}}',json.dumps(ft[sid],separators=(',',':')))
   assert r['messages']==[{'role':'system','content':'You are a careful screening evaluation assistant. Follow the requested output format exactly.'},{'role':'user','content':expected}]
   if vision:assert r['image_path']=='benchmark/inputs/vision/'+scope+'/'+sid+'.png'
   else: assert r['image_path'] is None
   count+=1
 print('Request templates verified',scope,count,flush=True)
 assert count==8*(100 if scope=='pilot' else 749)
coverage=[];D=[];M=[];errors=[];aux=[];pred={};boots={};joint=[];scores={};vs=[]
def outside(id,p):
 idx=(~pilot)&(p>=0); v=y[idx];w=p[idx]; k=2 if id.startswith('B') else 3
 if k==2:v=(v>0).astype(int)
 aux.append(dict(id=id,n=len(w),f1=mf(matrix(v,w,k)),**bm(v>0,w>0)))
def compare(tag,actual,reference,keys,tol=1e-10):
 for a,b in keys.items():
  check(actual[a],reference[b],tol)
  vs.append(dict(source=tag,metric=a,computed=actual[a],reported=reference[b],absolute_error=abs(actual[a]-reference[b]),tolerance=tol))
q=read(S/'qwen4max_direct_scores_summary.csv').set_index(['task','track','prompt'])
cl=read(S/'claude_opus56_direct_conditions_summary.csv').set_index('condition')
rng=np.random.default_rng(20261229)
for i,folder in enumerate(['test','relaybases/claude_opus56_direct','openrouter/qwen4max_direct']):
 for f in sorted((O/'llm'/folder).glob('*.csv')):
  c=f.stem.removeprefix('test_');d=read(f).set_index('sample_id')
  assert d.index.is_unique and sorted(d.index)==sorted(tm.index)
  t,a,u=[d[k].unique().item() for k in ['task','track','prompt']];assert c==t+'_'+a+'_'+u
  k=3 if t=='three_class' else 2;labels=L if k==3 else T
  id=('T' if k==3 else 'B')+str(i+1)+str(1+2*(a=='vision')+(u=='structured'))
  v=vec(tm.loc[d.index,'label' if k==3 else 'screening_label'],labels);w=vec(d.label_pred,labels)
  check(vec(d.label_true,labels),v);ok=w>=0;n=ok.sum()
  assert np.array_equal(ok,d.parse_status.eq('ok'))
  for a0 in d.itertuples():
   raw=a0.raw_response
   if pd.isna(raw):
    assert a0.parse_status=='parse_error' and a0.finish_reason=='length';continue
   obj=json.loads(raw[raw.find('{'):raw.rfind('}')+1])
   assert str(obj['label']).strip().lower()==a0.label_pred and 0<=float(obj['confidence'])<=1
   check(float(obj['confidence']),a0.confidence)
  coverage.append(dict(id=id,requested=len(d),ok=n,no_text_length=int(d.raw_response.isna().sum()),unique_inputs=d.index.nunique()))
  idx=rng.integers(0,n,(2000,n)) if i==1 else ix(n)
  r,b=row(id,v[ok],w[ok],k,idx);r.update(model=d.model.unique().item(),condition=c,excluded=len(v)-n)
  ref=[None,None,None]
  if i==0:ref=read(S/'test'/('test_'+c+'.score.csv')).iloc[0]
  elif i==1:ref=cl.loc[c]
  else:ref=q.loc[t,a,u]
  ck={'f1':'macro_f1','ba':'balanced_acc' if i==1 else 'balanced_accuracy','accuracy':'accuracy','n':'n' if i==1 else 'n_scored'}
  if i!=2:ck.update(lo='macro_f1_lo' if i else 'macro_f1_ci_low',hi='macro_f1_hi' if i else 'macro_f1_ci_high')
  if k==3:ck.update(rN='recall_negative',rB='recall_neutral',rP='recall_positive')
  else:ck.update(sens='screening_sensitivity' if i==1 else 'sensitivity',spec='screening_specificity' if i==1 else 'specificity')
  compare(id,r,ref,ck,5.01e-5 if i==0 else 1e-10)
  D.append(r);outside(id,vec(d.loc[tm.index].label_pred,labels))
  if not ok.all():
   for mode in ['N','B','P'][:k]+['correct','wrong']:
    a1=w.copy();a1[~ok]=v[~ok] if mode=='correct' else (v[~ok]+1)%k if mode=='wrong' else 'NBP'.index(mode)
    errors.append(dict(id=id,impute=mode,missing_by_class=' '.join(map(str,np.bincount(v[~ok],minlength=k))),f1=mf(matrix(v,a1,k)),**bm(v>0,a1>0)))
assert len(D)==24;D.sort(key=lambda r:r['id']);write('responses',coverage);write('direct',D);write('invalid_labels',errors)
print('Direct OK',sum(r['n'] for r in D),flush=True)
task=A/'agentic_test_anon'; test=jsonl(task/'test_features.jsonl');tokens=[a['token'] for a in test];train=read(task/'train_features.csv')
assert len(set(tokens))==749 and len(set(train.token))==744 and not set(tokens)&set(train.token)
assert not set(train.columns[3:])^set(ft[tm.index[0]])
assert sorted((fkey(a),c) for a,c in zip(train.iloc[:,3:].values,train.label))==sorted((fkey(a),c) for a,c in zip(X[tr],m[tr].label))
keyidx={fkey(a):j for j,a in enumerate(X[te])};order=np.array([keyidx[tuple(a['features'].values())] for a in test])
check(sorted(order),np.arange(749));inv=np.argsort(order);jj=ix(749,20261228);base=read(S/'agentic_all_systems_summary.csv')
specs=[
 ('LR',None,'logistic'),('SVM',None,'rbf_svm'),('A1','_antigravity_opus55','antigravity_opus55'),
 ('A2','_claude_deepseek','claude_code_deepseek_flash_inductive'),('A3','',''),
 ('A4','_codex_gpt6astra','codex_gpt6astra'),('A5','_claude','claude_code_qwen4max'),('A6','_codex','codex_gpt56luna'),
 ('X1','_claude_deepseek','claude_code_deepseek_flash_transductive'),('X2','_antigravity_gemini4neon','antigravity_gemini4neon'),
 ('X3','_codex_deepseek','codex_deepseek_flash'),('X0','_claude_deepseek','claude_code_deepseek_flash_inductive_argmax_only'),
 ('NEG',None,'majority_negative'),('POS',None,'always_positive')]
saved=np.load(S/'agentic_all_systems_bootstrap.npz')
for j,(id,folder,stem) in enumerate(specs):
 if folder is None:
  d=read(O/'predictions'/(stem+'.csv')).set_index('sample_id')
  assert d.index.is_unique and set(d.index)==set(tm.index);d=d.loc[tm.index];check(vec(d.label_true,L),y)
  p=vec(d.label_pred,L);check(p,d.y_pred)
  if j<2:
   scores[id]=1-d.score_negative.values if id=='LR' else -d.score_negative.values
   scores[id+'P']=d.score_positive.values
 else:
  loc=A/('agentic'+folder+'_test_anon')
  for fn in ['test_features.jsonl','train_features.csv']:assert (loc/fn).read_bytes()==(task/fn).read_bytes()
  fn={'A2':'predictions_inductive','X0':'predictions_inductive_argmax_only','X1':'predictions_transductive'}.get(id,'predictions')
  d=read(loc/'outputs'/(fn+'.csv')).set_index('token')
  assert d.index.is_unique and set(d.index)==set(tokens)
  p=vec(d.loc[tokens].predicted_label,L)[inv]
  if stem:
   s=read(S/(stem+'_full_scored.csv')).set_index('token');assert len(s)==749
   check(vec(s.loc[tokens].label,L),y[order]);check(vec(s.loc[tokens].predicted_label,L),p[order])
  if id=='A3':
   sc=read(loc/'outputs/test_probabilities.csv').set_index('token').loc[tokens]
   ps=sc[['p_negative','p_neutral','p_positive']].values[inv];check(ps.argmax(1),p);scores[id]=1-ps[:,0]
  if id=='A2':
   sc=np.load(loc/'outputs/full_base_probabilities.npz');assert list(sc['tokens'])==tokens
   ps=sc['P_blend'][inv];scaled=ps*[1,1.4,1.5];check(scaled.argmax(1),p);scores['X0']=1-ps[:,0]
   scores[id]=1-scaled[:,0]/scaled.sum(1)
   check(roc_auc_score(y>0,scores[id]),json.loads((S/'claude_deepseek_protocol_metrics.json').read_text())['protocols']['Inductive']['metrics']['auroc_screening'])
 assert (p>=0).all()
 pred[id]=p;outside(id,p)
 r,b=row(id,y[order],p[order],3,jj);M.append(r);boots[id]=b
 if j<11:
  ref=base.iloc[j];r['system']=ref.system
  compare(id,r,ref,dict(f1='macro_f1',lo='macro_f1_lo',hi='macro_f1_hi',ba='balanced_acc',rN='recall_negative',rB='recall_neutral',rP='recall_positive',accuracy='accuracy',binary_F1='screening_macro_f1',sens='screening_sensitivity',spec='screening_specificity'))
  check(b,saved[ref.system+'::macro_f1'])
 if folder is None:
  ref=read(O/'baseline_summary.csv').set_index('model').loc[stem]
  compare(id+'-baseline',r,ref,dict(f1='macro_f1',ba='balanced_accuracy',rN='recall_negative',rB='recall_neutral',rP='recall_positive',accuracy='accuracy'))
  if j<2:
   check(roc_auc_score(y==2,scores[id+'P']),ref.auroc_positive);check(average_precision_score(y==2,scores[id+'P']),ref.auprc_positive)
write('systems',M);write('without_pilot',aux);write('archive_checks',vs)
print('Systems verified',len(vs),flush=True)


def paired(id,control,rng,perm=True):
 p,h=pred[id],pred[control]; ca=matrix(y,p,3);cb=matrix(y,h,3);obs=mf(ca)-mf(cb)
 lo,hi=ci(boots[id]-boots[control]); d=dict(id=id,control=control,delta=obs,lo=lo,hi=hi)
 if perm:
  # Group independent swap coins by (reference class, first call, second call).
  pairs=np.bincount(y*9+p*3+h,minlength=27).reshape(3,3,3)
  joint.append(dict(id=id,control=control,counts=' '.join(map(str,pairs.ravel()))))
  n=49999; a=np.broadcast_to(ca,(n,3,3)).copy()
  for i,k,l in np.argwhere(pairs):
   if k==l:continue
   swaps=rng.binomial(pairs[i,k,l],0.5,size=n)
   a[:,i,k]-=swaps;a[:,i,l]+=swaps
  d['p']=(1+np.sum(abs(mf(a)-mf(ca+cb-a))>=abs(obs)-1e-14))/(1+n)
 return d
def family(ids,control,seed):
 rng=np.random.default_rng(seed);ds=[paired(j,control,rng) for j in ids];p=np.array([d['p'] for d in ds]);idx=p.argsort();adj=np.maximum.accumulate(p[idx]*np.arange(len(ds),0,-1)).clip(0,1)
 for i,a in zip(idx,adj):ds[i]['holm']=a
 return ds
comp=family(['A'+str(i) for i in range(1,7)],'LR',20261230)
comp+=[paired('SVM','LR',None,False),paired('X1','A2',None,False)]
check([comp[-1][a] for a in ['delta','lo','hi']],read(S/'claude_deepseek_paired_differences.csv').set_index('metric').loc['macro_f1',['delta_transductive_minus_inductive','ci95_lo','ci95_hi']].to_numpy(float))
write('paired',comp)
# AUC and AP computed directly and from grouped ranks with the same tie convention.
def auc_ci(v,s):
 ind=ix(len(v),20261230);ixs=np.argsort(-s,kind='stable');end=np.r_[np.where(np.diff(s[ixs]))[0],len(s)-1]
 wt=np.zeros((2000,len(v)),np.int32);np.add.at(wt,(np.arange(len(wt))[:,None],ind),1)
 wt=wt[:,ixs];u=v[ixs]
 tp=(wt*u).cumsum(1)[:,end];fp=(wt*~u).cumsum(1)[:,end];tpr=tp/tp[:,[-1]];fpr=fp/fp[:,[-1]]
 roc=((tpr+np.pad(tpr[:,:-1],((0,0),(1,0))))*.5*np.diff(fpr,axis=1,prepend=0)).sum(1)
 ap=(np.divide(tp,tp+fp,out=np.zeros_like(tpr),where=tp+fp>0)*np.diff(tpr,axis=1,prepend=0)).sum(1)
 return [*ci(roc),*ci(ap)]
curves=[];disc=[]
for id,s in scores.items():
 v=y==2 if id.endswith('P') else y>0
 auc=roc_auc_score(v,s);ap=average_precision_score(v,s)
 lo,hi,al,ah=auc_ci(v,s)
 disc.append(dict(id=id,auc=auc,lo=lo,hi=hi,ap=ap,aplo=al,aphi=ah))
 x,t,_=roc_curve(v,s,drop_intermediate=False);pr,rec,_=precision_recall_curve(v,s)
 check(np.trapezoid(t,x),auc);check(-np.dot(np.diff(rec),pr[:-1]),ap)
 for a,b,c,e in zip(x,t,rec[::-1],pr[::-1]):curves.append(dict(id=id,fpr=a,tpr=b,recall=c,precision=e))
write('curves',curves);write('discrimination',disc)
strict=[];prev=[]
for d in D+M:
 if d['id'].startswith('T'):continue
 a=d['sens'];b=d['spec']
 for pi in [.01,.02,.03,.05,.1,.2,.3,.5,545/749]:
  prev.append(dict(id=d['id'],pi=pi,ppv=ratio(a*pi,a*pi+(1-b)*(1-pi)),npv=ratio(b*(1-pi),b*(1-pi)+(1-a)*pi),TP1000=1000*a*pi,FP1000=1000*(1-b)*(1-pi),FN1000=1000*(1-a)*pi))
for d in D+M:
 if d['id'].startswith('B'):continue
 c=np.fromstring(d['matrix'],sep=' ',dtype=int).reshape(3,3);v,w=np.repeat(np.indices((3,3)).reshape(2,-1),c.ravel(),axis=1)
 strict.append(dict(id=d['id'],**bm(v==2,w==2)))
write('positive_only',strict);write('prevalence',prev)
# Cross-check original LaTeX rows and numeric labels in vector PDFs.
tex=(V/'ScoliLLM-Bench_v10.tex').read_text();su=(V/'Supplement_v10.tex').read_text()
orig=nums(V/'ScoliLLM-Bench_v10.pdf');origsu=nums(V/'Supplement_v10.pdf')
def fmt(x):return f'{x:.4f}'
def extract(s):return re.findall(r'\d\.\d{4}',s)
checks=[]
def assertrow(src,key,r,fields,extras=None):
 values=[fmt(r[f]) for f in fields]
 assert any(extract(l)==values and (extras is None or extras(l)) for l in src.splitlines()),(key,values)
 pdf=origsu if src==su else orig
 assert all(v in pdf for v in values)
 checks.append(dict(location=key,verified_values=len(values),values=' '.join(values)))
for d in D:
 k=d['id'].startswith('T')
 def extra(l):
  vals=list(map(int,re.findall(r'\b\d+\b',l.split('&')[3])))
  return vals==[d['n']] and (not k or list(map(int,re.findall(r'\d+',l.split('&')[-1])))==np.fromstring(d['matrix'],sep=' ',dtype=int).reshape(3,3).sum(0).tolist())
 assertrow(tex,d['id'],d,['f1','lo','hi']+(['ba','rP'] if k else ['sens','spec']),extra)
for d in M[:8]:assertrow(tex,d['id'],d,['f1','ba','rP','binary_F1','sens','spec'])
for d in M[8:11]:assertrow(su,d['id'],d,['accuracy','f1','ba','rB','rP','sens','spec'])
def vischeck(tag,vals):
 checks.append(dict(location=tag,verified_values=len(vals),values=' '.join(map(str,vals))))

counts=[int(x) for line in nums(V/'counts.pdf').splitlines() if re.fullmatch(r'\d+ \d+ \d+',line) for x in line.split()]
assert counts==[int(v) for k in '12' for i in '123' for v in next(d['matrix'] for d in D if d['id']=='T'+i+k).split()]
vischeck('Fig2',counts)
a3=re.findall(r'0\.\d{3}\b',nums(V/'agents.pdf'));assert a3==[f"{d[f]:.3f}" for d in M[:8] for f in ['rN','rB','rP']]
vischeck('Fig3 recalls',a3)
ranges=[fmt(f([d['f1'] for d in ds])) for ds in [D[12:],M[2:8]] for f in (min,max)]
assert extract(nums(V/'overview.pdf'))==ranges;vischeck('Fig1',ranges)
ab=tex.split(r'\begin{abstract}')[1].split(r'\end{abstract}')[0]
abvals=ranges+[fmt(d['f1']) for d in M[:2]]+[fmt(f([d[a] for d in ds])) for a in ['sens','spec'] for ds in [D[:12],M[2:8]] for f in (min,max)]
assert extract(ab)==abvals;vischeck('Abstract',abvals)
assert all(val in su for val in [fmt(M[11]['f1'])]+[fmt(comp[-1][k]) for k in ['delta','lo','hi']])
write('v10_check',checks)
print('Original figures, TeX rows and abstract checked',len(checks),flush=True)
# Feature ablations, matching baseline and claim scope.
def fit(x,v,test,svm=False):
 model=SVC(C=100,gamma=.001,class_weight='balanced') if svm else LogisticRegression(C=1,class_weight='balanced',max_iter=5000,random_state=20261224)
 return make_pipeline(StandardScaler(),model).fit(x,v).predict(test)
for id in ['LR','SVM']:check(fit(X[tr],Y[tr],X[te],id=='SVM'),pred[id])
co=np.arange(102)%3!=2;jointno=np.arange(102)%51//3
iou=m[['frame_iou_mean']].to_numpy()
blocks={'MEAN':X[:,:51],'SD':X[:,51:],'XY':X[:,co],'CONF':X[:,~co],'TRUNK':X[:,co&np.isin(jointno,[5,6,11,12])],'LEG':X[:,co&(jointno>=13)],'IOU':iou,'PLUS':np.c_[X,iou]}
abl=[]
for id,x in blocks.items():
 p=fit(x[tr],Y[tr],x[te]);pred[id]=p
 r,b=row(id,y[order],p[order],3,jj);boots[id]=b;r['dim']=x.shape[1];abl.append(r)
ac=family(list(blocks),'LR',20261231)
write('ablation',[dict(**d,**{k:v for k,v in a.items() if k in ['delta','p','holm']},dlo=a['lo'],dhi=a['hi']) for d,a in zip(abl,ac)])
write('joint_counts',joint)
print('Refits and ablations complete',flush=True)

# Separate, post hoc sparse-sequence experiment. The original 744 training inputs and
# all main predictions above stay fixed. The benchmark pilot is the sole fitting set here.
def frames(sid):
 path=B/'inputs/vision/test'/(sid+'.png')
 with Image.open(path) as f:
  assert f.mode=='L' and f.size==(524,524);a=np.asarray(f)
 return np.array([a[i:i+128,j:j+128]>=128 for i in range(0,524,132) for j in range(0,524,132)])
def descriptors(f):
 # Four horizontal bands. Width proxy = fraction occupied, offset = horizontal centroid.
 xx=np.linspace(-1,1,128);bands=f.reshape(16,4,32,128);mass=bands.sum((2,3))
 return np.c_[mass/4096,(bands*xx).sum((2,3))/mass.clip(min=1)]
def serial(g):
 return np.hstack([abs(g[:,lag:]-g[:,:-lag]).mean(1) for lag in (1,2,4)])
seen=set();g=[]
for sid in tm.index:
 f=frames(sid);seen.add(hashlib.sha256(f.tobytes()).digest());g.append(descriptors(f))
assert len(seen)==749
g=np.stack(g);pooled=np.c_[g.mean(1),g.std(1)]
def sparse(x):return fit(x[pilot],y[pilot],x[~pilot])
yt=y[~pilot];idx=ix(len(yt),20261230);sparse_rows=[];bs={}
for name,x in [('Pool',pooled),('Lags',serial(g)),('Both',np.c_[pooled,serial(g)])]:
 r,b=row(name,yt,sparse(x),3,idx);r['dim']=x.shape[1];sparse_rows.append(r);bs[name]=b
rng=np.random.default_rng(20261230);null=[]
for rep in range(100):
 g0=g[np.arange(len(g))[:,None],rng.random(g.shape[:2]).argsort(1)]
 null.append(mf(matrix(yt,sparse(np.c_[pooled,serial(g0)]),3)))
write('order_control',dict(repeat=np.arange(1,101),f1=null))
print('Shuffled',np.percentile(null,[2.5,50,97.5]),'paired delta CI',ci(bs['Both']-bs['Pool']))
write('sparse',sparse_rows)
p0=sparse_rows[2]['f1']-sparse_rows[0]['f1'];lo,hi=ci(bs['Both']-bs['Pool']);l,med,h=np.percentile(null,[2.5,50,97.5])
write('sparse_comparison',[dict(delta=p0,lo=lo,hi=hi,shuffle025=l,shuffle50=med,shuffle975=h)])
print('Sparse analysis complete.',flush=True)

# Independent recreation of A1 and A5, using input precision and row order in their task files.
# No agent-generated scripts, binary models, or pickles are executed/loaded here.
import warnings
warnings.filterwarnings('ignore',category=FutureWarning)
schema=json.loads((task/'feature_schema.json').read_text());names=schema['feature_names']
trainX=train[names].to_numpy();testX=pd.DataFrame([d['features'] for d in test])[names].to_numpy()
def engineer(F,id):
 x=pd.DataFrame(F,columns=names);cols=[]
 for st in ['mean','sd']:
  if id=='A5':
   for ch in ['x','y']:
    for j in schema['joint_order']:
     if j.startswith('left_'):cols.append(x[f'{st}_{j}_{ch}']-x[f"{st}_{j.replace('left_','right_')}_{ch}"])
  else:
   for j in schema['joint_order']:
    if j.startswith('left_'):
     l=st+'_'+j+'_';rr=l.replace('left_','right_')
     cols.extend([x[l+'y']-x[rr+'y'],x[l+'x']+x[rr+'x'],x[l+'confidence']-x[rr+'confidence']])
 if id=='A1':
  def tilt(j):return np.arctan2(x['mean_left_'+j+'_y']-x['mean_right_'+j+'_y'],x['mean_left_'+j+'_x']-x['mean_right_'+j+'_x'])
  a,b=tilt('shoulder'),tilt('hip');mx=(x.mean_left_shoulder_x+x.mean_right_shoulder_x)/2
  cols.extend([a,b,a-b,mx,x.mean_nose_x-mx])
 return np.column_stack([F,*cols])
rec=[]
for id,folder in [('A1','antigravity_opus55'),('A5','claude')]:
 xx=engineer(trainX,id);tt=engineer(testX,id)
 def modelprob(u,v,c,g,seed):
  lr=make_pipeline(StandardScaler(),SVC(C=c,gamma=g,class_weight='balanced',random_state=seed,probability=True))
  return lr.fit(u,train.label).predict_proba(v)
 if id=='A1':
  ps=modelprob(xx,tt,10,.003,0)*[1,2,2];ps/=ps.sum(1,keepdims=True)
 else:ps=(modelprob(trainX,testX,10,'scale',42)+modelprob(xx,tt,10,'scale',42)+modelprob(xx,tt,100,'scale',42))/3
 ref=read(A/('agentic_'+folder+'_test_anon/outputs/predictions.csv')).set_index('token').loc[tokens]
 nh=(vec(ref.predicted_label,L)==ps.argmax(1)).sum();nc=(ref.confidence.values==ps.max(1).round(4)).sum()
 print('Recreated',id,xx.shape,nh,nc,flush=True)
 aa=dict(id=id,dimension=xx.shape[1],matched_labels=nh,matched_confidence_4dp=nc)
 if nh==nc==749:
  v=(y>0);sc=1-ps[inv,0];lo,hi,al,ah=auc_ci(v,sc)
  aa.update(auc=roc_auc_score(v,sc),lo=lo,hi=hi,ap=average_precision_score(v,sc),aplo=al,aphi=ah)
 rec.append(aa)
write('agent_refits',rec)
