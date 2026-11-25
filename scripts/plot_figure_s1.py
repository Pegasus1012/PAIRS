"""Plot collection-level correspondence and planner-transfer statistics."""
from pathlib import Path
import argparse
import matplotlib.pyplot as plt
import numpy as np
from pairs.evaluation import recount

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--data',type=Path,default=Path('data/evaluation'))
parser.add_argument('--output',type=Path,default=Path('outputs/figure_s1'))
parser.add_argument('--font',default='DejaVu Serif')
args=parser.parse_args()
data=recount(args.data)
plt.rcParams.update({'font.family':args.font,'font.weight':'bold','axes.labelweight':'bold',
                     'text.color':'black','axes.labelcolor':'black','xtick.color':'black','ytick.color':'black'})
fig,axes=plt.subplots(1,2,figsize=(10,3.4))
specs=[('pusht',[('frozen','LE-WM','#9BA3AC'),('unpaired','Unpaired','#C1A782'),
                 ('shuffled','Shuffled','#AD9DB3'),('paired','PAIRS','#3E7066')],
        '(a) Paired correspondence'),
       ('cjepa',[('frozen','C-JEPA','#9BA3AC'),('doppler','C-JEPA + PAIRS','#3E7066')],
        '(b) Cross-planner reuse')]
for axis,(suite,methods,title) in zip(axes,specs):
    width=.8/len(methods)
    x=np.arange(3)
    for i,(key,label,color) in enumerate(methods):
        axis.bar(x+(i-(len(methods)-1)/2)*width,data[suite][key]['repeat_percent'],
                 width=width,color=color,label=label,edgecolor='black',linewidth=.6)
    axis.set_xticks(x,['Repeat 1','Repeat 2','Repeat 3'])
    axis.set_ylim(0,100);axis.set_ylabel('Task success (%)');axis.set_title(title)
    for spine in axis.spines.values():spine.set_visible(True);spine.set_color('black')
    axis.legend(fontsize=8,frameon=False,loc='upper center',ncol=2)
fig.tight_layout();args.output.parent.mkdir(parents=True,exist_ok=True)
for suffix in ['pdf','png']:fig.savefig(args.output.with_suffix('.'+suffix),dpi=300,bbox_inches='tight')
print('Saved',args.output)
