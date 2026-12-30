"""Draw all figures from the aggregate results. No personal data are required."""
from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle,Rectangle,FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D
root=Path(__file__).resolve().parents[1]
out=root/'figures';out.mkdir(exist_ok=True)
def read(n,idx='id'):return pd.read_csv(root/'results'/(n+'.csv'),index_col=idx)
d=read('direct');s=read('systems');ab=read('ablation');sp=read('sparse');pa=read('paired');ds=read('discrimination');cur=read('curves');pr=read('prevalence')
ink='#142F46';slate='#455E71';rule='#CEDCE3';lite='#F0F5F7';teal='#007D76';blue='#285C9F';ochre='#B35819';violet='#795689';mint='#DFEFED'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelcolor':ink,'text.color':ink,'axes.edgecolor':rule,'xtick.color':slate,'ytick.color':slate,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','xtick.labelsize':8.5,'ytick.labelsize':8.5,'axes.linewidth':.8,'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'scoli11','lines.solid_capstyle':'round','savefig.facecolor':'white','axes.unicode_minus':True})
def save(f,n):
 for ext in ['pdf','svg','png']:f.savefig(out/(n+'.'+ext),dpi=600 if ext=='png' else 150)
 plt.close(f)
def label(f,x,y,txt,size=10,c=ink,b=False,**kw):f.text(x,y,txt,va='center',fontsize=size,color=c,weight='bold' if b else 'normal',**kw)
def line(f,x,y,x1,y1,c=rule,w=.8):f.add_artist(Line2D([x,x1],[y,y1],transform=f.transFigure,color=c,lw=w))
def rng(r,v='f1'):return f'{r[v].min():.4f}–{r[v].max():.4f}'
f=plt.figure(figsize=(10,4.58));label(f,.012,.938,'Gait-based scoliosis screening',18,ink,True)
label(f,.986,.935,'SCOLILLM-BENCH    /    GRAPHICAL ABSTRACT',8.5,slate,True,ha='right');line(f,.012,.878,.988,.878,ink,1.2)
for x,t in zip([.012,.327,.705],['01   GAIT INPUTS','02   PREDICTION PROTOCOL','03   THREE-CLASS MACRO-F1']):label(f,x,.818,t,9.5,slate,True)
line(f,.296,.76,.296,.15);line(f,.677,.76,.677,.15)
label(f,.012,.729,'1,493 walking sequences',11.6,ink,True);label(f,.012,.66,'744 train   /   749 test',10.8,slate)
# Schematic side-view walkers, independent of study imagery.
ax=f.add_axes([.012,.346,.26,.263]);ax.set_xlim(0,9);ax.set_ylim(0,4.1);ax.axis('off');ax.set_aspect('equal')
for j,t in enumerate([.97,.25,-.65]):
 x=1.35+3*j;c=[blue,teal,blue][j]
 ax.add_patch(Circle((x+.14,3.55),.255,fc=c,ec='none'))
 ax.plot([x+.06,x-.08],[3.11,1.94],lw=5,c=c)
 for a,col in [(-1,'#80A6B4'),(1,c)]:
  knee=x-.04+a*t*.48+.2;foot=x-.13+a*t*.93
  ax.plot([x-.08,knee,foot,foot+.32],[1.94,1.1,.25+(a<0)*.14,.21+(a<0)*.14],lw=3.2,c=col)
  ax.plot([x+.06,x-a*t*.49,x-a*t*.79+.25],[3.06,2.44,2.02],lw=2.7,c=col)
 ax.plot([x-1.22,x+1.22],[.065,.065],c=rule,lw=1.4)
for x in [2.85,5.85]:ax.annotate('',(x+.37,2.12),(x-.32,2.12),arrowprops=dict(arrowstyle='->',lw=1,color=slate))
label(f,.012,.288,'102 pose summaries',10,ink,True);label(f,.012,.222,'or a 16-frame silhouette grid',9.8,slate)
for i,(head,sub,val,c) in enumerate([('Zero-shot prompting','3 models × 2 inputs × 2 prompts',rng(d.loc[d.index.str.startswith('T')]),blue),('Supervised coding agents','6 workflows fitted on training labels',rng(s.iloc[2:8]),teal),('Supervised reference','Logistic regression on pose summaries',f"{s.loc['LR','f1']:.4f}",ochre)]):
 yy=.697-i*.216;line(f,.328,yy+.043,.328,yy-.091,c,2.7);label(f,.344,yy,head,11.7,c,True);label(f,.344,yy-.069,sub,9,slate)
 label(f,.706,yy-.02,val,15,c,True)
 if i<2:line(f,.344,yy-.13,.985,yy-.13)
line(f,.012,.136,.988,.136,ink);label(f,.012,.068,'Reference: dataset screening labels',9.7,ink,True);label(f,.395,.068,'Negative   /   borderline   /   positive     •     No paired radiographic confirmation',9.2,slate)
save(f,'Fig1_graphical_abstract')
# Final Figure 1 uses the author-supplied reference layout. Keep the raster
# master alongside the generated formats so rerunning this script preserves it.
import base64
from PIL import Image
_master=out/'Fig1_graphical_abstract_master.jpg'
if _master.exists():
    _im=Image.open(_master).convert('RGB')
    _im.save(out/'Fig1_graphical_abstract.png')
    _im.save(out/'Fig1_graphical_abstract.pdf','PDF',resolution=300.0)
    _b64=base64.b64encode(_master.read_bytes()).decode('ascii')
    (out/'Fig1_graphical_abstract.svg').write_text('<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="1672" height="941" viewBox="0 0 1672 941">\n<image width="1672" height="941" xlink:href="data:image/jpeg;base64,'+_b64+'"/>\n</svg>\n',encoding='utf-8')
# Six matrices; use proportions for shading, exact counts in each cell.
f=plt.figure(figsize=(9.7,4.73))
cmap=LinearSegmentedColormap.from_list('sequential',['#F1F6F8','#C0E2DE','#539F9C','#005A5C'])
for i,name in enumerate(['DeepSeek Flash','Claude Opus 5.6','Qwen4 Max']):
 x=.153+i*.291;label(f,x+.113,.942,name,11,ink,True,ha='center')
 for k in range(2):
  y=.555-.405*k;ax=f.add_axes([x,y,.226,.317]);r=d.loc[f'T{i+1}{k+1}'];m=np.fromstring(r.matrix,sep=' ',dtype=int).reshape(3,3);frac=m/m.sum(1)[:,None]
  ax.imshow(frac,cmap=cmap,vmin=0,vmax=1,aspect='auto')
  for (a,b),n in np.ndenumerate(m):ax.text(b,a,n,ha='center',va='center',weight='bold',fontsize=11,color='white' if frac[a,b]>.64 else ink)
  ax.set_xticks(range(3),['Neg.','Border.','Pos.'] if k else ['']*3);ax.set_yticks(range(3),['Neg.','Border.','Pos.'])
  ax.tick_params(length=0,pad=5);ax.set_xticks([.5,1.5],minor=True);ax.set_yticks([.5,1.5],minor=True);ax.grid(which='minor',color='white',lw=1.7);ax.tick_params(which='minor',length=0)
  for spn in ax.spines.values():spn.set_visible(False)
  if i==0:label(f,.027,y+.158,['Minimal','Structured'][k],10,blue,True,ha='center',rotation=90)
  if not k:label(f,x+.113,y-.042,f'Valid n = {r.n}',8.5,slate,ha='center')
label(f,.017,.034,'Rows = reference    /    Columns = prediction',8.8,slate,True)
label(f,.602,.034,'Within-row share',8.5,slate)
ax=f.add_axes([.776,.022,.144,.024]);ax.imshow([np.linspace(0,1,128)],cmap=cmap,aspect='auto');ax.axis('off')
label(f,.766,.034,'0',8,slate,ha='right');label(f,.932,.034,'100%',8,slate)
save(f,'Fig2_pose_confusion')
names=['Logistic regression','RBF-SVM','A1   Antigravity · Opus 5.5','A2   Claude Code · DeepSeek','A3   DeepSeek Harness','A4   Codex · GPT-6 Astra','A5   Claude Code · Qwen4','A6   Codex · GPT-5.6 Luna']
def forest(ax,xlim,ticks,n):
 ax.set(xlim=xlim,ylim=(n-.5,-.5),xticks=ticks,yticks=[]);ax.grid(axis='x',lw=.6,c=rule)
 ax.tick_params(length=0,pad=5);ax.spines['left'].set_visible(False)
def bar(ax,j,m,l,h,c):ax.plot([l,h],[j,j],lw=1.5,c=c);ax.scatter(m,j,s=38,c=c,edgecolors='white',lw=.7,zorder=3)
f=plt.figure(figsize=(10,3.96));a=f.add_axes([.317,.132,.202,.69]);b=f.add_axes([.563,.132,.183,.69]);forest(a,(.585,.77),[.6,.65,.7,.75],8);forest(b,(-.122,.057),[-.10,-.05,0,.05],8);b.axvline(0,c=ink,ls='--',lw=1)
for x,t in [(.007,'System'),(.317,'Macro-F1'),(.562,'Difference vs LR'),(.774,'Recall by class')]:label(f,x,.946,t,10.7,ink,True)
for x,t in [(.317,'Estimate and 95% CI'),(.562,'Paired 95% CI')]:label(f,x,.873,t,8.6,slate)
for j,t in enumerate(['Neg.','Border.','Pos.']):label(f,.808+.073*j,.873,t,8.5,slate,True,ha='center')
for j,(id,r) in enumerate(s.iloc[:8].iterrows()):
 c=teal if j>1 else ochre;y=.822-(j+.5)*.69/8
 label(f,.007,y,names[j],9.1,ink,j<2)
 bar(a,j,r.f1,r.lo,r.hi,c)
 if j:
  z=pa.loc[id];bar(b,j,z.delta,z.lo,z.hi,c)
 else:b.text(0,0,'Ref.',va='center',ha='center',fontsize=8.5,bbox={'fc':'white','ec':'none','pad':1})
 for k,v in enumerate([r.rN,r.rB,r.rP]):
  x=.808+k*.073;f.add_artist(Rectangle((x-.0355,y-.041),.071,.082,transform=f.transFigure,facecolor=cmap((v-.35)/.65)))
  label(f,x,y,f'{v:.3f}',8.8,'white' if v>.76 else ink,True,ha='center')
line(f,.007,.649,.748,.649,rule,.8)
save(f,'Fig3_paired_performance')
# Curves from full class scores only.
f=plt.figure(figsize=(9.6,6.13))
ids=['LR','SVM','A2','A3'];cols=[ochre,blue,teal,violet];ls=['-','--','-.',':']
for k in range(4):
 x=.081+(k%2)*.491;y=.592-(k//2)*.436;ax=f.add_axes([x,y,.393,.296])
 label(f,x-.047,y+.344,['A    ROC','B    Precision–recall','C    Positive predictive value','D    Negative predictive value'][k],10.7,ink,True)
 ax.grid(c=rule,lw=.55,alpha=.8);ax.set_axisbelow(True);ax.tick_params(length=0,pad=4)
 for id,c,sty in zip(ids,cols,ls):
  z=cur.loc[id]
  if k==0:ax.plot(z.fpr,z.tpr,color=c,ls=sty,lw=1.65)
  if k==1:ax.step(z.recall,z.precision,where='pre',c=c,ls=sty,lw=1.65)
  if k>=2:
   r=s.loc[id];q=np.linspace(.01,.75,350);v=q*r.sens/(q*r.sens+(1-q)*(1-r.spec)) if k==2 else (1-q)*r.spec/((1-q)*r.spec+q*(1-r.sens))
   ax.plot(q,v,c=c,ls=sty,lw=1.65)
 if k==0:ax.plot([0,1],[0,1],lw=.9,color=slate,ls=(0,(4,4)));ax.set(xlabel='False-positive rate',ylabel='Sensitivity',xlim=(0,1),ylim=(0,1.016))
 elif k==1:
  ax.axhline(545/749,c=slate,ls=(0,(4,4)),lw=.9);ax.text(.04,.74,'Reference share  0.728',color=slate,fontsize=8)
  ax.set(xlabel='Recall',ylabel='Precision',xlim=(0,1),ylim=(.68,1.01))
 else:
  ax.set(xlim=(0,.75),ylim=(0 if k==2 else .4,1.016),xlabel='Assumed share requiring review',ylabel='PPV' if k==2 else 'NPV',xticks=[0,.15,.30,.45,.6,.75]);ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0));ax.axvline(545/749,c=slate,lw=.9,ls=(0,(4,4)))
f.legend([Line2D([0],[0],c=c,ls=sty,lw=2) for c,sty in zip(cols,ls)],['Logistic regression','RBF-SVM','A2   Claude Code · DeepSeek','A3   DeepSeek Harness'],loc='lower center',frameon=False,ncol=4,fontsize=8.7,bbox_to_anchor=(.5,-.002),columnspacing=1.55,handlelength=2.8)
save(f,'Fig4_discrimination')
f=plt.figure(figsize=(9.7,4.05));label(f,.01,.949,'A    Feature ablations',11,ink,True);label(f,.623,.949,'B    Sparse frame order',11,ink,True)
label(f,.01,.869,'Released split   /   744 train, 749 test',9,slate);label(f,.623,.869,'Separate experiment   /   100 fit, 649 evaluated',8.9,slate)
a=f.add_axes([.219,.145,.274,.648]);forest(a,(.24,.78),[.3,.4,.5,.6,.7],9);a.axvline(s.loc['LR','f1'],color=ochre,ls='--',lw=1)
for j,(name,r) in enumerate(zip(['Full pose','Means only','SDs only','Coordinates only','Confidence only','Shoulders + hips','Knees + ankles','Frame IoU only','Full pose + IoU'],[s.loc['LR']]+[v for _,v in ab.iterrows()])):
 yy=.793-(j+.5)*.648/9;label(f,.01,yy,name,9,ink,j==0);label(f,.569,yy,f'{r.f1:.4f}',8.9,ink,j==0,ha='right');bar(a,j,r.f1,r.lo,r.hi,teal if j else ochre)
a.set_xlabel('Three-class macro-F1');line(f,.594,.08,.594,.817)
a=f.add_axes([.647,.21,.323,.42]);forest(a,(.29,.53),[.30,.35,.40,.45,.50],3)
for j,(name,(_,r)) in enumerate(zip(['Pooled summaries','Lag differences','Pooled + lags'],sp.iterrows())):
 bar(a,j,r.f1,r.lo,r.hi,blue);label(f,.646,.624-j*.14,name,8.8,ink,True);label(f,.97,.624-j*.14,f'{r.f1:.4f}',8.8,blue,True,ha='right')
label(f,.626,.754,'16 silhouette tiles per sequence',9.5,blue,True);a.set_xlabel('Three-class macro-F1')
save(f,'Fig5_gait_ablation')
