from data import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,Rectangle,FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter,FixedLocator
import numpy as np
F=root/'results'
B=F/'fixed-targets'
tr=F/'transfer/estimates'
def read(p):return json.loads(p.read_text())
D=read(repo/'commit-depth/comparison.json')['arms']
S=read(B/'analysis.json')
A=read(F/'depth-adaptation/analysis.json')

ink='#132e42';teal='#007769';brick='#bd4e20';grey='#465b6b';line='#cdd7dc';blue='#355f9d';plum='#794581'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'text.color':ink,'axes.labelcolor':ink,'xtick.color':grey,'ytick.color':grey,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':line,'axes.axisbelow':True,'xtick.major.size':0,'ytick.major.size':0,'ytick.minor.size':0,'axes.titlepad':5,'axes.titlesize':8.8,'legend.frameon':False,'legend.fontsize':7.3,'axes.unicode_minus':True})
dest=root/'rebuilt-figures'
dest.mkdir(exist_ok=True)
def save(name):
 # Keep the data palette separate from typography, including axis ticks and legends.
 for label in plt.gcf().findobj(mpl.text.Text):
  label.set_color('black')
 plt.savefig(dest/(name+'.pdf'),metadata={'Creator':'Matplotlib','CreationDate':None})
 plt.close()
def title(ax,label):ax.set_title(label,loc='left',weight='bold',color=ink)
def grid(ax):ax.grid(axis='y',lw=.5,color=line)
def style(ax,x,y,color,marker,label,**kw):ax.plot(x,y,color=color,marker=marker,ms=4,lw=1.4,markeredgewidth=.7,mec='white',label=label,**kw)
def planner():
 fig,ax=plt.subplots(figsize=(6.63,1.63));fig.subplots_adjust(0,0,1,1)
 ax.set_xlim(0,480);ax.set_ylim(0,118);ax.axis('off')
 def box(x,y,w,h,l,bg,fg=ink):
  ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=3',lw=.75,edgecolor=fg,facecolor=bg))
  ax.text(x+w/2,y+h/2,l,ha='center',va='center',fontsize=8.1,color=fg)
 def arr(p,q,c=grey):ax.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=8,color=c,lw=.9,shrinkA=1,shrinkB=1))
 for x,l in [(2,'Information at token t'),(166,'NT predicts the masks'),(361,'Frozen backbone')]:ax.text(x,107,l,weight='bold',fontsize=9)
 box(2,66,139,29,'Current state after layer 2','#f1f5f8')
 box(2,22,139,32,'Strong activations from\nthe previous token','#f1f5f8')
 box(164,22,175,73,'','#f0f8f6',teal)
 for x,lab in [(174,'3'),(222,'4'),(292,'L')]:box(x,52,36,32,'Mask\n'+lab,'white',teal)
 arr((210,68),(222,68),teal);arr((258,68),(269,68),teal);arr((280,68),(292,68),teal)
 ax.text(274,68,'···',ha='center',va='center',color=teal,weight='bold')
 ax.text(251,33,'Ready before layer 3 runs',ha='center',color=teal,weight='bold',fontsize=8.1)
 arr((141,80),(164,71));arr((141,38),(164,48))
 box(361,22,117,73,'Run layers 3 through L\nin order. Apply each\nmask before the MLP\ndown projection.','#fff6ef',brick)
 arr((339,59),(361,59))
 ax.plot([419,419,70,70],[22,8,8,16],color=grey,lw=.85)
 arr((70,15),(70,22))
 ax.text(245,8,' Record strong retained activations for token t + 1 ',ha='center',va='center',backgroundcolor='white',color=grey,fontsize=7.5)
 save('planner')
def calibration():
 fig,axs=plt.subplots(1,2,figsize=(6.64,1.98));fig.subplots_adjust(left=.056,right=.98,bottom=.19,top=.74,wspace=.19)
 for ax,task,lab in zip(axs,['gsm8k','mmlu'],['a   GSM8K','b   MMLU']):
  title(ax,lab+' accuracy (%)');grid(ax);ax.set_xlim(16,106);ax.set_ylim((0,82) if task=='gsm8k' else (48,66));ax.set_xticks([20,40,60,80,100])
  ax.set_xlabel('Routed neurons kept (%)',labelpad=2)
  ax.set_yticks([0,20,40,60,80] if task=='gsm8k' else [50,55,60,65])
  ax.axvline(50,color=grey,ls=':',lw=.8)
  for k,m in enumerate(['mistral','qwen','smollm3']):
   c=[blue,teal,brick][k];s=data[m+'_'+task]
   if 'calibrated' in s:
    x,y=s['nt50'][::-1];x2,y2=s['calibrated'][::-1];ax.plot([x,x2],[y,y2],c=c,lw=1.2)
   for label,mkr in [('nt50','o'),('calibrated','s'),('dense','*')]:
    if label not in s:continue
    y,x=s[label]
    if m=='qwen' and label=='dense' and task=='mmlu':continue
    ax.scatter(x,y,s=47 if label=='dense' else 26,marker=mkr,facecolor='white' if label=='nt50' else c,edgecolor=c,lw=.9,zorder=5)
   if task=='mmlu' and k==0:ax.text(96,63.7,'Mistral / Qwen',ha='right',fontsize=6.9,color=grey)
 fig.legend(handles=[Line2D([],[],color=c,lw=2,label=l)for l,c in [('Mistral',blue),('Qwen',teal),('SmolLM3',brick)]]+[Line2D([],[],color=ink,marker=m,ls='none',mfc='white' if m=='o' else ink,ms=5,label=l)for l,m in [('Text fit','o'),('Task fit','s'),('Dense','*')]],loc='upper center',ncol=6,handlelength=1.3,columnspacing=1.5,bbox_to_anchor=(.52,1.03))
 save('calibration')
def sparsity():
 fig,ax=plt.subplots(figsize=(3.17,2.32));fig.subplots_adjust(left=.155,right=.97,top=.85,bottom=.19)
 grid(ax)
 for off,k,col,mkr in [(43,'Mistral',blue,'D'),(75,'Qwen 1',teal,'o'),(107,'Qwen 2',ink,'x'),(139,'SmolLM3',brick,'s')]:
  x,y,lo,hi=np.array([[a[j+d]['value'] for d in [-1,0,1,2]] for j in range(off,off+32,8)]).T
  ax.errorbar(x,y,yerr=[y-lo,hi-y],marker=mkr,ms=3.5,linewidth=1.25,color=col,ls='--' if mkr=='x' else '-',label=k,capsize=2,elinewidth=.8)
 ax.set_yscale('log');ax.set_xticks([20,30,40,50]);ax.set_yticks([5,10,20,40,80,160]);ax.yaxis.set_major_formatter(ScalarFormatter())
 ax.set_ylabel('PPL increase (%)',labelpad=2);ax.set_xlabel('Routed neurons kept (%)',labelpad=2)
 ax.set_xlim(18,54);ax.set_ylim(4,230)
 fig.legend(loc='upper center',ncol=4,handlelength=1.15,fontsize=6.65,handletextpad=.3,columnspacing=.9,bbox_to_anchor=(.52,1.025))
 save('retention')
def depth():
 fig,axs=plt.subplots(1,3,figsize=(6.64,2.17));fig.subplots_adjust(left=.05,right=.987,bottom=.195,top=.755,wspace=.24)
 for i,(ax,l) in enumerate(zip(axs,['a   Text PPL rise (%)','b   GSM8K accuracy (%)','c   GSM8K accuracy (%)'])):
  title(ax,l);grid(ax)
  for h,c,mkr,label in [(True,teal,'o','With history'),(False,brick,'s','Without history')]:
   dd=[0,2,4,8,16]
   if i<2:yy=[100*x['relative_increase' if i==0 else 'gsm8k_accuracy'] for x in D if x['commit_depth'] in dd and x['history']==h]
   else:yy=[S['arms'][f'd{d:02}-'+('history' if h else 'current')]['accuracy_pct']['mean'] for d in dd]
   style(ax,dd,yy,c,mkr,label,ls='-' if h else '--')
  if i==0:ax.set_ylim(0,29);ax.set_yticks([0,5,10,15,20,25])
  else:ax.set_ylim(17,76);ax.set_yticks([20,30,40,50,60,70])
  ax.set_xlabel('Readout depth',labelpad=2);ax.set_xticks(dd);ax.set_xlim(-.6,16.7)
  ax.text(.98,.035 if i!=0 else .92,['Variable targets','Variable targets','Fixed layers 17–28'][i],transform=ax.transAxes,ha='right',fontsize=6.9,color=grey)
 fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=2,handlelength=2,columnspacing=2,bbox_to_anchor=(.5,1.03))
 save('depth')
def adapt():
 fig,axs=plt.subplots(1,2,figsize=(6.64,2.02));fig.subplots_adjust(left=.065,right=.984,bottom=.217,top=.835,wspace=.22)
 x=[2,4,8,16]
 ax=axs[0];title(ax,'a   GSM8K accuracy (%)')
 for arm,c,mkr,label,j in [('math',teal,'o','Worked solutions',-.16),('general',brick,'s','General text',.16)]:
  ys=np.array([[A['arms'][f'd{i:02}-{arm}-{s}']['accuracy_pct']['mean'] for s in (20261203,20261216,20261217)]for i in x])
  for i in range(3):ax.scatter(np.array(x)+j,ys[:,i],color=c,alpha=.45,s=9)
  style(ax,x,ys.mean(1),c,mkr,label,ls='-' if j<0 else '--')
 ax.legend(loc='lower right',handlelength=1.7);ax.set_ylim(50,76);ax.set_yticks([50,55,60,65,70,75])
 ax=axs[1];title(ax,'b   Math minus general (pp)')
 ys=[A['contrasts'][f'd{i:02} paired mean'] for i in x]
 y=np.array([r['mean'] for r in ys]);lo,hi=np.array([r['paired_ci95'] for r in ys]).T
 ax.axhline(0,color=grey,lw=.8)
 ax.errorbar(x,y,yerr=[y-lo,hi-y],marker='o',color=ink,ms=4,capsize=3,lw=1.25)
 ax.set_ylim(-2,18);ax.set_yticks([0,4,8,12,16])
 for ax in axs:
  grid(ax);ax.set_xlim(1,17);ax.set_xticks(x);ax.set_xlabel('Commit depth',labelpad=2)
 save('specialization')
planner();calibration();sparsity();depth();adapt()
def transfer():
 fig,ax=plt.subplots(figsize=(6.64,2.28))
 fig.subplots_adjust(left=.309,right=.778,bottom=.16,top=.86)
 ax.set_xlim(-7,28);ax.set_ylim(-.55,5.55)
 ax.set_yticks([]);ax.set_xticks([-5,0,5,10,15,20,25]);ax.grid(axis='x',color=line,lw=.55);ax.axvline(0,color=grey,lw=.9)
 for j,(m,t) in enumerate([(m,t) for t in ('gsm8k','svamp','math500') for m in ('qwen','smollm3')]):
  dd=read(tr/(m+'-'+t+('-paired' if t=='gsm8k' else '-audit')+'.json'))
  y=5-j;col=teal if m=='qwen' else brick
  if j in (1,3):ax.plot([-29,43],[y-.5]*2,lw=.55,color=line,clip_on=False)
  def txt(x,s,**kw):ax.text(x,y,s,va='center',clip_on=False,**kw)
  if j%2==0:txt(-29,{'gsm8k':'GSM8K','svamp':'SVAMP','math500':'MATH-500'}[t],weight='bold')
  txt(-17,'Qwen' if m=='qwen' else 'SmolLM3',color=col)
  for i,seed in enumerate([20261203,20261216,20261217]):
   p=dd['contrasts'].get(f'math-{seed} minus general-{seed}')
   if not p:continue
   yy=y+(.21-i*.21)
   ax.plot(p['ci95'],[yy,yy],lw=1.12,color=col,solid_capstyle='round')
   ax.plot(p['delta_pp'],yy,'o' if m=='qwen' else 's',mfc=col if p['matched'] else 'white',mec=col,mew=.9,ms=3.9)
  if 'seeds' in dd:
   val=dd['seeds']['math_minus_general_pp']['mean']
   txt(30,f'{val:+.2f}',weight='bold')
  else:txt(30,'Incomplete',fontsize=7.4,color=grey)
 for pos,lab in [(-29,'Test'),(-17,'Model'),(-7,'Math minus general accuracy (pp)'),(30,'Mean gap')]:
  ax.text(pos,5.92,lab,weight='bold',fontsize=8,clip_on=False)
 save('transfer')
transfer()
def timeline():
 fig,ax=plt.subplots(figsize=(3.18,.89))
 fig.subplots_adjust(0,0,1,1)
 ax.set(xlim=(0,230),ylim=(0,64));ax.axis('off')
 for start,end,label,clr,fc in [(45,63,'1–2',grey,'#f3f6f8'),(63,148,'3–16   Local',blue,'#eef3fc'),(148,228,'17–28   NT',teal,'#eaf6f4')]:
  ax.add_patch(Rectangle((start,22),end-start,19,edgecolor=clr,facecolor=fc,lw=.75))
  ax.text((start+end)/2,31.5,label,color=clr,ha='center',va='center',size=7.1,weight='bold')
 for y,h,x,lab,c in [(54,41,63,'Read 2',brick),(9,22,148,'Read 16',ink)]:
  ax.text(1,y,lab,size=7.3,weight='bold',va='center',color=c)
  ax.plot([37,x,x],[y,y,h],color=c,lw=.95)
  ax.plot(x,h,marker='o',ms=3,color=c)
  ax.add_patch(FancyArrowPatch((x,y),(188,y),color=c,lw=.95,arrowstyle='-|>',mutation_scale=7.5))
  ax.plot([188,188],[y,h],lw=.8,color=c)
save_ref=save
timeline();save('fixed-logic')

from subject_plots import plot
plot([read(F/'subjects'/arm/'summary.json') for arm in ['question-only','five-shot']])
