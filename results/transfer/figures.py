import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,Rectangle,FancyArrowPatch
import numpy as np,json
from pathlib import Path
here=Path(__file__).resolve().parent
C=here/'estimates'
dest=here/'rebuilt-figures'
dest.mkdir(exist_ok=True)
read=lambda f:json.loads(f.read_text())
ink='#162f44'; teal='#00766e'; orange='#b14b23'; grey='#536475'; pale='#d6dfe3'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'text.color':ink,'axes.labelcolor':ink,'xtick.color':grey,'ytick.color':grey,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':pale,'axes.axisbelow':True})
def save(n):
 plt.savefig(dest/(n+'.pdf'),metadata={'Creator':'Matplotlib','CreationDate':None})
 plt.close()
fig,ax=plt.subplots(figsize=(6.5,2.32))
fig.subplots_adjust(left=.30,right=.756,bottom=.19,top=.85)
ax.set_xlim(-7,28);ax.set_ylim(-.55,5.55)
ax.set_yticks([]);ax.set_xticks([-5,0,5,10,15,20,25])
ax.tick_params(length=0,pad=4)
ax.grid(axis='x',color=pale,lw=.5);ax.axvline(0,color=grey,lw=1)
for j,(m,t) in enumerate([(m,t) for t in ('gsm8k','svamp','math500') for m in ('qwen','smollm3')]):
 d=read(C/(m+'-'+t+('-paired' if t=='gsm8k' else '-audit')+'.json'))
 y=5-j;col=teal if m=='qwen' else orange
 if j in (1,3):ax.plot([-30,48],[y-.5]*2,lw=.55,color=pale,clip_on=False)
 def txt(x,s,**kw):ax.text(x,y,s,va='center',clip_on=False,**kw)
 if j%2==0:txt(-29,{'gsm8k':'GSM8K','svamp':'SVAMP','math500':'MATH-500'}[t],weight='bold')
 txt(-16.5,'Qwen' if m=='qwen' else 'SmolLM3',color=col)
 for i,s in enumerate([20261203,20261216,20261217]):
  p=d['contrasts'].get(f'math-{s} minus general-{s}')
  if not p:continue
  yy=y+(.21-i*.21)
  ax.plot(p['ci95'],[yy,yy],lw=1.15,color=col,solid_capstyle='round')
  ax.plot(p['delta_pp'],yy,'o' if m=='qwen' else 's',mfc=col if p['matched'] else 'white',mec=col,mew=1,ms=4)
 if 'seeds' in d:
  val=d['seeds']['math_minus_general_pp']['mean']
  txt(30,f'{val:+.2f}',weight='bold')
 else:txt(30,'Incomplete',fontsize=7.5,color=grey)
for x,lab in [(-29,'Test'),(-16.5,'Model'),(-7,'Math − general accuracy (pp)'),(30,'Mean gap')]:
 ax.text(x,5.91,lab,weight='bold',fontsize=7.7,clip_on=False)
save('contrasts')
fig,ax=plt.subplots(figsize=(6.5,2.04));fig.subplots_adjust(0,0,1,1)
ax.set_xlim(0,467);ax.set_ylim(0,147);ax.axis('off')
def box(x,y,w,h,l,bg,fg=ink):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=3',lw=.7,edgecolor=fg,facecolor=bg))
 ax.text(x+w/2,y+h/2,l,ha='center',va='center',fontsize=8.2,color=fg)
def arrow(a,b,c=grey,conn='arc3'):
 ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=8,color=c,lw=.9,connectionstyle=conn,shrinkA=1,shrinkB=1))
for x,lab in [(3,'Inputs at token t'),(160,'Planner steps'),(359,'Backbone')]:ax.text(x,133,lab,fontweight='bold',fontsize=9)
box(3,79,131,34,'State after layer 2','#f1f5fa')
box(3,25,131,37,'Strong activations\non token t − 1','#f1f5fa')
box(158,25,174,88,'','#f2faf8',teal)
for x,lab in [(170,'3'),(217,'4'),(284,'L')]:
 box(x,62,34,30,'Mask\n'+lab,'white',teal)
arrow((204,77),(217,77),teal);arrow((251,77),(262,77),teal);arrow((273,77),(284,77),teal)
ax.text(267,77,'···',ha='center',va='center',color=teal,weight='bold')
ax.text(245,40,'All masks ready together',ha='center',color=teal,weight='bold')
arrow((134,96),(158,90));arrow((134,44),(158,64))
box(360,25,104,88,'Run layers 3 to L\nin order\n\nApply each mask\nbefore the down\nprojection','#fff6ef',orange)
arrow((332,70),(360,70))
ax.plot([412,412,69,69],[25,9,9,17],color=grey,lw=.85)
arrow((69,16),(69,25))
ax.text(245,9,' Record retained activations for the next token ',ha='center',va='center',backgroundcolor='white',color=grey,fontsize=7.6)
save('planner')
fig,axs=plt.subplots(1,2,figsize=(6.5,2.19))
fig.subplots_adjust(left=.07,right=.975,bottom=.21,top=.80,wspace=.25)
data=read(C/'depth.json')['arms']
for j,(ax,metric,title) in enumerate(zip(axs,['relative_increase','gsm8k_accuracy'],['Text perplexity increase (%)','GSM8K accuracy (%)'])):
 ax.set_title(title,loc='left',fontsize=9,weight='bold',color=ink,pad=7)
 ax.set_xticks(range(6),[0,2,4,8,16,'Local'])
 ax.set_ylim((0,29) if not j else (15,77));ax.tick_params(length=0)
 ax.grid(axis='y',color=pale,lw=.6)
 for a,col,l,style in [(0,teal,'With history','-o'),(1,orange,'Without','--s')]:
  ys=[data[i][metric]*100 for i in range(a,10,2)]
  ax.plot(range(5),ys,style,color=col,ms=4,lw=1.35,label=l)
 ax.plot([5],[data[10][metric]*100],marker='D',ms=5,color=ink)
 ax.set_xlabel('Decision depth',labelpad=3)
axs[0].legend(loc='upper right',frameon=False,fontsize=7.5,borderpad=0)
save('depth')
fig,axs=plt.subplots(1,2,figsize=(6.5,1.95))
fig.subplots_adjust(left=.068,right=.974,bottom=.23,top=.8,wspace=.24)
for i,ax in enumerate(axs):
 r='qwen-svamp-math-'+str(20261216+i)
 data_block=read(C/'calibration.json')[r]
 data=data_block['fit_trials']
 best=data_block['selected_shift']
 ax.axhspan(45,55,color='#eef3f5')
 ax.axhline(data_block['target']*100,color=ink,lw=.7,ls='--')
 for j,t in enumerate(data):
  capped=data[j]['longest_steps']==512
  col=orange if capped else teal
  x=j+1;y=t['retention']*100
  ax.plot(x,y,'s' if capped else 'o',ms=4.6,color=col)
  if t['shift']==best:ax.plot(x,y,'o',ms=8.6,mfc='none',mec=ink)
 ax.set_xticks([1,3,5,7,9,12]);ax.tick_params(length=0)
 ax.set_xlabel('Fit trial');ax.set_title('Qwen  /  seed '+str(i+2)+'     Retention (%)',loc='left',weight='bold',fontsize=8.5,pad=6)
 ax.set_ylim(22,82);ax.set_yticks([30,40,50,60,70,80]);ax.grid(axis='y',color=pale,lw=.5)
save('calibration')
