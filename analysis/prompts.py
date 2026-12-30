from pathlib import Path
import textwrap
p=Path(__file__).resolve().parents[1];out=[]
for i,task in enumerate(['screening','three_class']):
 for j,v in enumerate(['minimal','structured']):
  if i+j:out.append(r'\newpage')
  for t in ['', '_vision']:
   label=['Binary','Three-class'][i]+' / '+v+' / '+('silhouette grid' if t else 'pose')
   out.append(r'\subsection*{'+label+'}')
   out.append(r'\begin{Verbatim}[fontsize=\small,baselinestretch=1.02]')
   orig=(p/'prompts'/(task+'_'+v+t+'.txt')).read_text()
   out.extend([textwrap.fill(line,width=88,break_long_words=False,break_on_hyphens=False) for line in orig.splitlines()])
   out.append(r'\end{Verbatim}')
(p/'tables/prompts.tex').write_text('\n'.join(out)+'\n')
