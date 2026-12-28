"""Render a reproducible report from the synthetic-fixture hold-out run, not an app mockup."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
import numpy as np
from model import train_models

b=train_models()
s=b.summary
base='#081426';panel='#10263e';ink='#e7f3ff';muted='#a3bbd5';teal='#5de1d3';blue='#73aaff'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'text.color':ink,
                     'axes.labelcolor':muted,'axes.edgecolor':'#284866',
                     'xtick.color':muted,'ytick.color':muted,
                     'axes.titlecolor':ink})
fig=plt.figure(figsize=(13.6,8.4),facecolor=base)
fig.text(.055,.948,'AHMED KHATER   /   MACHINE LEARNING PROJECT',color=teal,fontsize=11,weight='bold')
fig.text(.055,.894,'Student Performance Studio',fontsize=31,weight='bold')
fig.text(.055,.858,'Synthetic-fixture hold-out evaluation  ·  Linear regression + K-nearest neighbors',color=muted,fontsize=14)
cards=[('VALID OBSERVATIONS',f"{s['rows']:,}",'Synthetic fixture'),('HOLD-OUT OBSERVATIONS',f"{s['test_rows']:,}",'Fixed split, seed 42'),
       ('MEAN ABSOLUTE ERROR',f"{s['mae']:.2f}",f"Baseline {s['baseline_mae']:.2f} points"),
       ('BALANCED ACCURACY',f"{s['balanced_accuracy']:.1%}","Majority baseline 50.0%")]
for i,(name,val,note) in enumerate(cards):
    x=.055+i*.228
    fig.patches.append(FancyBboxPatch((x,.705),.215,.12,boxstyle='round,pad=0.009,rounding_size=0.015',
                                      transform=fig.transFigure,facecolor=panel,edgecolor='#294866',zorder=-1))
    fig.text(x+.014,.792,name,fontsize=9,color=muted,weight='bold')
    fig.text(x+.014,.747,val,fontsize=27,color=teal if i>=2 else ink,weight='bold')
    fig.text(x+.014,.722,note,fontsize=10,color=muted)
ax=fig.add_axes([.082,.203,.39,.397],facecolor=panel)
ax.scatter(b.test_actual,b.test_pred,s=15,color=teal,alpha=.35,edgecolors='none')
mi=min(int(b.test_actual.min()),int(b.test_pred.min()))-1
ma=max(int(b.test_actual.max()),int(b.test_pred.max()))+1
ax.plot([mi,ma],[mi,ma],linestyle='--',color=muted,alpha=.85,linewidth=1)
ax.set_xlim(mi,ma);ax.set_ylim(mi,ma)
ax.set_xlabel('Observed exam score');ax.set_ylabel('Estimated score')
ax.grid(alpha=.15,color='#83a9d5');ax.set_axisbelow(True)
fig.text(.082,.644,'01   Regression • observed vs estimated',fontsize=15,weight='bold')
fig.text(.082,.619,f"RMSE {s['rmse']:.2f} points  ·  R² {s['r2']:.3f}",color=muted,fontsize=11)
ax2=fig.add_axes([.58,.203,.34,.397],facecolor=panel)
cmap=LinearSegmentedColormap.from_list('studio',['#122944','#137780','#5de1d3'])
ax2.imshow(b.matrix,cmap=cmap,vmin=0,vmax=b.matrix.max())
for i in range(2):
    for j in range(2):
        count=b.matrix[i,j]; color=base if count>b.matrix.max()*.71 else ink
        ax2.text(j,i,f'{count:,}',ha='center',va='center',color=color,fontsize=26,weight='bold')
ax2.set_xticks([0,1],['Below 67','67 or above']);ax2.set_yticks([0,1],['Below 67','67 or above'])
ax2.set_xlabel('Model category');ax2.set_ylabel('Observed category')
fig.text(.58,.644,'02   Classification • confusion matrix',fontsize=15,weight='bold')
fig.text(.58,.619,f"Accuracy {s['accuracy']:.1%}  ·  KNN (5 neighbors)",color=muted,fontsize=11)
fig.text(.055,.083,'Model checks: fixed feature list • group-identical inputs • training-only preprocessing • no test tuning',fontsize=11,color=ink)
fig.text(.055,.048,'Fictional dataset only. Hold-out metrics are not real-world performance or proof of fairness.',fontsize=11,color=muted)
out=Path(__file__).with_name('student_performance_evaluation.png')
fig.savefig(out,dpi=135,facecolor=base);plt.close(fig)
Path(__file__).with_name('evaluation.json').write_text(json.dumps(s,indent=2)+'\n')
print(out)
