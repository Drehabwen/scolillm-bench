"""Create LaTeX table fragments from aggregate CSVs and recheck their arithmetic."""
from pathlib import Path
import pandas as pd,numpy as np
P=Path(__file__).resolve().parents[1];O=P/'tables';O.mkdir(exist_ok=True)
D,M,U,C,A,S,G,V,Q=[pd.read_csv(P/'results'/(n+'.csv'),index_col='id') for n in 'direct systems without_pilot paired ablation sparse discrimination prevalence positive_only'.split()]
def f(v):return f'{v:.4f}' if np.isfinite(v) else '---'
def ci(r):return f'{r.f1:.4f} ({r.lo:.4f}--{r.hi:.4f})'
def pm(x):return '$%+.4f$'%x
def limits(a,b):return '$%.4f$ to $%.4f$'%(a,b)
def pv(x):return '$<0.001$' if x<.001 else f(x)
def vs(r,fields):return [f(r[k]) for k in fields.split()]
def counts(r):return [int(r[k]) for k in ['TP','FP','TN','FN']]
def tab(name,head,fmt,rows,size='small'):
 x=[r'{\sffamily\%s\renewcommand{\arraystretch}{1.18}\setlength{\tabcolsep}{3pt}'%size,r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}'+fmt+r'@{}}',r'\toprule', ' & '.join(head.split('|'))+r'\\ \midrule']
 for r in rows:
  if type(r)!=str:assert len(r)==len(fmt)
  x.append(' & '.join(map(str,r))+r'\\' if type(r)!=str else r)
 x.extend([r'\bottomrule\end{tabular*}\par}',r'\vspace{2pt}'])
 (O/(name+'.tex')).write_text('\n'.join(x)+'\n')
names=['Logistic regression','RBF-SVM','A1~~~Antigravity + Opus 5.5 High','A2~~~Claude Code + DeepSeek Flash','A3~~~DeepSeek Harness','A4~~~Codex + GPT-6 Astra','A5~~~Claude Code + Qwen4 Max','A6~~~Codex + GPT-5.6 Luna']
for k in ['T','B']:
 rr=[];ss=[]
 for i,model in enumerate(['DeepSeek Flash','Claude Opus 5.6','Qwen4 Max'],1):
  if i>1:rr.append(r'\midrule');ss.append(r'\midrule')
  for j,a in enumerate(['Pose / minimal','Pose / structured','Grid / minimal','Grid / structured'],1):
   id=k+str(i)+str(j);r=D.loc[id];p=[id,model if j==1 else '',a,r.n,ci(r)]
   if k=='T':
    m=np.fromstring(r.matrix,sep=' ',dtype=int).reshape(3,3)
    rr.append(p+[f(r.ba),f(r.rP),' / '.join(map(str,m.sum(0)))])
    ss.append([id]+[' / '.join(map(str,w)) for w in m]+vs(r,'rN rB rP'))
   else:
    rr.append(p+vs(r,'sens spec ppv npv'))
    ss.append([id]+counts(r)+vs(r,'sens spec ppv npv'))
 if k=='T':
  tab('three','ID|Model|Input / prompt|$n$|Macro-F1 (95\\% CI)|BA|P recall|Calls N / B / P','lllrrrrr',rr,'footnotesize')
  tab('matrix','ID|N row|B row|P row|N recall|B recall|P recall','lrrrrrr',ss)
 else:
  tab('binary','ID|Model|Input / prompt|$n$|Macro-F1 (95\\% CI)|Sens.|Spec.|PPV|NPV','lllrrrrrr',rr,'footnotesize')
  tab('directcounts','ID|TP|FP|TN|FN|Sens.|Spec.|PPV|NPV','lrrrrrrrr',ss)
tab('main','System|Macro-F1 (95\\% CI)|BA|Sens.|Spec.|PPV|NPV','lrrrrrr',[[names[i],ci(r)]+vs(r,'ba sens spec ppv npv') for i,(_,r) in enumerate(M.iloc[:8].iterrows())],'footnotesize')
tab('paired','ID|Accuracy|$\\Delta$F1 vs LR|Paired 95\\% CI|Raw $p$|Holm $p$','lrrrrr',[[id,f(M.loc[id].accuracy),pm(r.delta),limits(r.lo,r.hi),pv(r.p),pv(r.holm)] for id,r in C.iloc[:6].iterrows()])
tab('roc','Score|ROC AUC (95\\% CI)|Average precision (95\\% CI)','lrr',[[{'LR':'Logistic regression','SVM':'RBF-SVM','A2':'A2 weighted blend','A3':'A3 mean probability','X0':'A2 without multipliers','LRP':'LR, P only','SVMP':'SVM, P only'}[id],f'{r.auc:.4f} ({r.lo:.4f}--{r.hi:.4f})',f'{r.ap:.4f} ({r.aplo:.4f}--{r.aphi:.4f})'] for id,r in G.loc[['LR','SVM','A2','A3','X0','LRP','SVMP']].iterrows()])
lab=['Means','SDs','Coordinates','Confidence','Shoulders and hips','Knees and ankles','Frame IoU','Full pose + IoU']
tab('gait','Predictors|$d$|Macro-F1 (95\\% CI)|$\\Delta$ vs LR|Paired 95\\% CI|Holm $p$','lrrrrr',[[n,int(r['dim']),ci(r),pm(r.delta),limits(r.dlo,r.dhi),pv(r.holm)] for n,(_,r) in zip(lab,A.iterrows())])
tab('sparse','Input|$d$|Macro-F1 (95\\% CI)|BA|N recall|B recall|P recall','lrrrrrr',[[n,int(r['dim']),ci(r)]+vs(r,'ba rN rB rP') for n,(_,r) in zip(['Pooled','Lag differences','Pooled + lags'],S.iterrows())])
tab('group','ID|TP|FP|TN|FN|Binary macro-F1|Sens.|Spec.|PPV|NPV','lrrrrrrrrr',[[id]+counts(r)+vs(r,'binary_F1 sens spec ppv npv') for id,r in M.iloc[:12].iterrows()])
tab('strict','ID|TP|FP|TN|FN|Sens.|Spec.|PPV|NPV','lrrrrrrrr',[[id]+counts(r)+vs(r,'sens spec ppv npv') for id,r in Q.loc[M.index[:8]].iterrows()])
tab('trans','ID|Accuracy|Macro-F1 (95\\% CI)|BA|B recall|P recall|Sens.|Spec.','lrrrrrrr',[[id,f(r.accuracy),ci(r)]+vs(r,'ba rB rP sens spec') for id,r in M.iloc[8:12].iterrows()])
tab('np','ID|$n$|Macro-F1|Sens.|Spec.|ID|$n$|Macro-F1|Sens.|Spec.','lrrrrlrrrr',[[v for i in (a,b) for v in [i,int(U.loc[i,'n']),f(U.loc[i,'f1']),f(U.loc[i,'sens']),f(U.loc[i,'spec'])]] for a,b in zip(list(D.index[12:])+list(M.index[:4]),list(D.index[:12])+list(M.index[4:8]))])
tab('map','ID|Grouped sens.|Grouped spec.|Grouped PPV|Grouped NPV|Asked sens.|Asked spec.','lrrrrrr',[[i]+vs(r,'sens spec ppv npv')+vs(D.loc['B'+i[1:]],'sens spec') for i,r in D.iloc[12:].iterrows()])
rr=[]
for id in ['LR','SVM','A1','A2','A3','B22']:
 for _,r in V.loc[[id]].iterrows():
  if r.pi in [.01,.05,.10,.20]:
   rr.append([id if r.pi==.01 else '',str(round(r.pi*100))+r'\%',f(r.ppv),f(r.npv)]+[f'{r[k]:.1f}' for k in ['TP1000','FP1000','FN1000']])
 if id!='B22':rr.append(r'\midrule')
tab('prev','ID|Share|PPV|NPV|True flags|False flags|Missed','lrrrrrr',rr)
for t in [D,M,A,S]:
 for id,r in t.iterrows():
  k=2 if id[0]=='B' and id!='Both' else 3
  m=np.fromstring(r.matrix,sep=' ',dtype=int).reshape(k,k)
  assert m.sum()==r.n and np.isclose((2*m.diagonal()/(m.sum(0)+m.sum(1))).mean(),r.f1)
  assert np.array_equal([r.TN,r.FP,r.FN,r.TP],[m[0,0],m[0,1:].sum(),m[1:,0].sum(),m[1:,1:].sum()])
print('Aggregate arithmetic passed.')
