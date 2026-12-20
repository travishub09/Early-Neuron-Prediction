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

ink='black'; grey='#5c5c5c'; line='#e6e6e6'
blue='#257de0'; orange='#f47230'; green='#00b894'
mpl.rcParams.update({
    'font.family':'STIXGeneral', 'mathtext.fontset':'stix', 'font.size':8.7,
    'pdf.fonttype':42, 'text.color':ink, 'axes.labelcolor':ink,
    'axes.spines.top':False, 'axes.spines.right':False, 'axes.edgecolor':grey,
    'axes.linewidth':.65, 'axes.axisbelow':True, 'axes.titlepad':4,
    'axes.titlesize':9, 'axes.labelsize':8.6, 'legend.frameon':False,
    'legend.fontsize':7.8, 'axes.unicode_minus':True, 'axes.labelpad':2.4,
    'xtick.color':grey, 'ytick.color':grey, 'xtick.major.size':2.4,
    'ytick.major.size':2.4, 'xtick.major.width':.55, 'ytick.major.width':.55,
    'xtick.major.pad':2.5, 'ytick.major.pad':2.5, 'xtick.labelsize':8, 'ytick.labelsize':8,
})
dest=root/'rebuilt-figures'
dest.mkdir(exist_ok=True)
def save(name):
 # Keep the data palette separate from typography, including axis ticks and legends.
 for label in plt.gcf().findobj(mpl.text.Text):
  label.set_color('black')
 plt.savefig(dest/(name+'.pdf'),metadata={'Creator':'Matplotlib','CreationDate':None})
 plt.close()

def grid(ax):
    ax.grid(True, color=line, linewidth=.52)
def planner():
    fig=plt.figure(figsize=(3.18,1.65))
    ax=fig.add_axes([0,0,1,1],xlim=(0,234),ylim=(-2,123))
    ax.axis('off')
    def box(x,y,w,h,label,fill='#f5f5f5',size=7):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=1.2',lw=.48,ec='black',fc=fill))
        ax.text(x+w/2,y+h/2,label,fontsize=size,va='center',ha='center',linespacing=1.08)
    def arrow(p,q,c='black'):
        ax.add_patch(FancyArrowPatch(p,q,shrinkA=0,shrinkB=0,arrowstyle='-|>',mutation_scale=5.6,lw=.45,color=c))
    for i,y in [(1,13),(2,29),(3,48),(4,64),('L',92)]:
        w=60 if i in (1,2) else 76
        box(40-w/2,y,w,11.5,rf'Layer ${i}$ ('+('dense' if w==60 else 'MLP masked')+')')
    ax.text(40,1,r'token $t$',ha='center',va='bottom',fontsize=6.7)
    arrow((40,8),(40,13))
    arrow((40,24.5),(40,29))
    ax.text(40,83.6,r'$\vdots$',ha='center',va='center')
    box(98,25,73,19,'context $c_t$'+'\n'+r'$h_t^{(2)}$ + previous path $b_{t-1}$','#fff2e5',6.25)
    arrow((70,34.75),(98,34.75))
    arrow((171,34.75),(194,53.75))
    ax.add_patch(FancyBboxPatch((190,44),34,64,boxstyle='round,pad=0,rounding_size=2.5',ls=(0,(4,3)),ec='black',fc='none',lw=.48))
    ax.text(207,109,'causal transformer\n over layer positions',ha='center',va='bottom',fontsize=5.9,linespacing=1)
    for i,y in [(3,48),(4,64),('L',92)]:
        box(194,y,26,11.5,rf'$u_{i}$','#ebebff',7)
        arrow((194,y+5.75),(78,y+5.75),'#000099')
        ax.text(132,y+8.5,rf'mask $m_{i}$',ha='center',fontsize=6.5)
    arrow((207,59.5),(207,64))
    arrow((207,75.5),(207,79))
    arrow((207,88),(207,92))
    ax.text(207,83.5,r'$\vdots$',ha='center',va='center')
    save('planner')

def calibration():
    fig,axs=plt.subplots(1,2,figsize=(6.5,2.34))
    fig.subplots_adjust(left=.065,right=.993,top=.795,bottom=.184,wspace=.15)
    groups=[('mistral','Mistral-7B',blue),('qwen','Qwen3-1.7B',orange),('smollm3','SmolLM3-3B',green)]
    labels=[('nt50','general-text threshold','o'),('calibrated','task-calibrated threshold','s'),('dense','dense (100%)','*')]
    for ax,task,title in zip(axs,['gsm8k','mmlu'],['GSM8K (generated answers)','MMLU (one answer prediction)']):
        grid(ax)
        ax.set_title(title)
        ax.set(xlim=(18,105),ylim=(0,80),xticks=range(20,101,10),yticks=range(0,81,20),
               ylabel='Accuracy (%)',xlabel='Routed MLP neurons retained on the benchmark (%)')
        for m,name,c in groups:
            s=data[m+'_'+task]
            points=[s[k] for k,_,_ in labels if k in s]
            ax.plot([v[1] for v in points],[v[0] for v in points],c=c,alpha=.62,lw=.9)
            for k,_,mk in labels:
                if k in s:
                    y,x=s[k]
                    ax.plot(x,y,marker=mk,ms=8 if mk=='*' else 5,mec=c,mfc=c,mew=.55,zorder=4)
    handles=[Line2D([],[],lw=1.5,color=c,label=n) for _,n,c in groups]
    handles+=[Line2D([],[],ls='none',color=grey,marker=mk,ms=6.8 if mk=='*' else 4.6,label=n) for _,n,mk in labels]
    fig.legend(handles=handles,ncol=6,loc='upper center',bbox_to_anchor=(.5,1.01),fontsize=7.35,
               handlelength=1.25,columnspacing=.96,handletextpad=.45)
    save('calibration')

def sparsity():
    fig,ax=plt.subplots(figsize=(3.16,2.40))
    fig.subplots_adjust(left=.153,right=.988,top=.975,bottom=.284)
    ax.grid(axis='y',color=line,lw=.56)
    for off,name,c,mk in [(43,'Mistral-7B',blue,'o'),(75,'Qwen3-1.7B (seed 1)',orange,'s'),
                         (107,'Qwen3-1.7B (seed 2)',orange,'s'),(139,'SmolLM3-3B',green,'D')]:
        x,y,lo,hi=np.array([[a[j+d]['value'] for d in [-1,0,1,2]] for j in range(off,off+32,8)]).T
        ax.errorbar(x,y,yerr=[y-lo,hi-y],marker=mk,ms=5.1 if off==107 else 4.1,
                    mfc='none' if off==107 else c,mew=.85,lw=1.15,color=c,capsize=1.55,
                    elinewidth=.7,label=name)
    ax.set(yscale='log',xlim=(55,17),ylim=(3.6,255),xticks=range(55,19,-5),
           ylabel='Perplexity increase over dense (%)',xlabel='Routed MLP neurons retained on held-out text (%)')
    ax.set_yticks([5,10,20,50,100,200])
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.tick_params(which='minor',length=1.2,width=.3)
    fig.legend(loc='lower center',ncol=2,handlelength=1.45,fontsize=7.4,handletextpad=.5,columnspacing=1.3,
               bbox_to_anchor=(.52,-.012),labelspacing=.26)
    save('retention')

def depth():
    fig,axs=plt.subplots(1,3,figsize=(6.6,1.99))
    fig.subplots_adjust(left=.059,right=.991,bottom=.205,top=.765,wspace=.37)
    dd=[0,2,4,8,16]
    titles=['(a) Variable targets','(b) Variable targets','(c) Fixed layers 17–28']
    for i,ax in enumerate(axs):
        ax.set_title(titles[i],fontsize=8.6,pad=3)
        grid(ax)
        key='relative_increase' if i==0 else 'gsm8k_accuracy'
        endpoint=100*next(r[key] for r in D if r['commit_depth']==28) if i<2 else S['arms']['magnitude']['accuracy_pct']['mean']
        for history,c,mk in [(True,blue,'o'),(False,orange,'s')]:
            if i<2:
                yy=[100*next(r[key] for r in D if r['commit_depth']==d and r['history']==history) for d in dd]
            else:
                yy=[S['arms'][f'd{d:02}-'+('history' if history else 'current')]['accuracy_pct']['mean'] for d in dd]
            ax.plot(dd+[28] if i<2 else dd,yy+[endpoint] if i<2 else yy,marker=mk,color=c,lw=1.05,ms=3.65,mew=.55)
        ax.plot(28,endpoint,marker='*',color='#898989',ms=7.6,zorder=6)
        ax.set(xticks=dd+[28],xlim=(-1.1,30.2),xlabel='Commit depth $d$')
        if i==2:
            ax.set_xticklabels(['0','2','4','8','16','local'])
        if i==0:
            ax.set(ylim=(0,30),yticks=range(0,31,5),ylabel='PPL increase over dense (%)')
        else:
            ref=S['arms']['dense']['accuracy_pct']['mean']
            ax.axhline(ref,color=grey,lw=.65,ls=(0,(3,2)))
            ax.text(24,ref+1.8,'dense',fontsize=6.9,ha='center')
            ax.set(ylim=(0,81),yticks=range(0,81,20),ylabel='GSM8K accuracy (%)')
    handles=[Line2D([],[],color=c,marker=m,lw=1.1,ms=4,label=label) for c,m,label in
             [(blue,'o',"with previous token's choices"),(orange,'s',"without previous token's choices")]]
    handles.append(Line2D([],[],marker='*',ms=7,ls='none',color='#898989',label='all layers chosen from activations'))
    fig.legend(handles=handles,loc='upper center',ncol=3,bbox_to_anchor=(.5,1.006),
               columnspacing=1.6,handlelength=1.7,handletextpad=.55)
    save('depth')

def adapt():
    fig,axs=plt.subplots(1,2,figsize=(6.5,2.17))
    fig.subplots_adjust(left=.068,right=.986,bottom=.209,top=.865,wspace=.25)
    x=[2,4,8,16]
    ax=axs[0]
    ax.set_title('GSM8K accuracy by training data')
    for arm,c,mk,label,side in [('math',blue,'o','Worked solutions',-1),('general',orange,'s','General text',1)]:
        ys=np.array([[A['arms'][f'd{i:02}-{arm}-{s}']['accuracy_pct']['mean'] for s in (20261203,20261216,20261217)] for i in x])
        ax.plot(x,ys.mean(1),color=c,marker=mk,lw=1.05,ms=4.0,label=label)
        # Displace markers in display points, leaving all measured coordinates unchanged.
        for i,offset in enumerate((4.3,7.7,11.1)):
            shift=mpl.transforms.ScaledTranslation(side*offset/72,0,fig.dpi_scale_trans)
            ax.scatter(x,ys[:,i],transform=ax.transData+shift,marker=mk,s=7.9,
                       color=c,edgecolor='white',linewidth=.4,zorder=4)
    ax.legend(loc='lower right',handlelength=1.6,labelspacing=.35)
    ax.set(ylim=(50,76),yticks=range(50,76,5),ylabel='Accuracy (%)')
    ax=axs[1]
    ax.set_title('Math minus general text')
    values=[A['contrasts'][f'd{i:02} paired mean'] for i in x]
    y=np.array([v['mean'] for v in values])
    lo,hi=np.array([v['paired_ci95'] for v in values]).T
    ax.axhline(0,color=grey,lw=.65,ls='--')
    ax.errorbar(x,y,yerr=[y-lo,hi-y],marker='D',color=green,ms=4,capsize=2,lw=1.1)
    ax.set(ylim=(-2,18),yticks=[0,4,8,12,16],ylabel='Accuracy difference (pp)')
    for ax in axs:
        grid(ax)
        ax.set(xlim=(.7,17.3),xticks=x,xlabel='Commit depth $d$')
    save('specialization')

def transfer():
    fig,ax=plt.subplots(figsize=(6.54,2.22))
    fig.subplots_adjust(left=.30,right=.802,bottom=.18,top=.86)
    ax.set(xlim=(-7,28),ylim=(-.55,5.55),yticks=[],xticks=range(-5,26,5))
    ax.spines['left'].set_visible(False)
    ax.grid(axis='x',color=line,lw=.55)
    ax.axvline(0,color=grey,lw=.7,ls='--')
    for j,(m,t) in enumerate([(m,t) for t in ('gsm8k','svamp','math500') for m in ('qwen','smollm3')]):
        dd=read(tr/(m+'-'+t+('-paired' if t=='gsm8k' else '-audit')+'.json'))
        y=5-j
        col=orange if m=='qwen' else green
        if j in (1,3):
            ax.plot([-27,41],[y-.5]*2,lw=.6,color=line,clip_on=False)
        def txt(x,s,**kw):
            ax.text(x,y,s,va='center',clip_on=False,**kw)
        if j%2==0:
            txt(-27,{'gsm8k':'GSM8K','svamp':'SVAMP','math500':'MATH-500'}[t])
        txt(-17,'Qwen' if m=='qwen' else 'SmolLM3')
        for i,seed in enumerate([20261203,20261216,20261217]):
            pair=dd['contrasts'].get(f'math-{seed} minus general-{seed}')
            if not pair: continue
            yy=y+(.23-i*.23)
            ax.plot(pair['ci95'],[yy,yy],lw=1.1,color=col)
            ax.plot(pair['delta_pp'],yy,'s' if m=='qwen' else 'D',mfc=col if pair['matched'] else 'white',mec=col,mew=.85,ms=3.2)
        if 'seeds' in dd:
            val=dd['seeds']['math_minus_general_pp']['mean']
            txt(31,f'{val:+.2f}')
        else:
            txt(31,'Incomplete',fontsize=8.3)
    for pos,lab in [(-27,'Test'),(-17,'Model'),(-7,'Math minus general text (percentage points)'),(31,'Mean gap')]:
        ax.text(pos,5.92,lab,fontsize=9,clip_on=False)
    save('transfer')

def timeline():
    fig,ax=plt.subplots(figsize=(3.18,.87))
    fig.subplots_adjust(0,0,1,1)
    ax.set(xlim=(0,230),ylim=(0,64))
    ax.axis('off')
    for start,end,label,fc in [(46,64,'1–2','#f5f5f5'),(64,148,'3–16   Local','#fff2e5'),(148,228,'17–28   NT','#ebebff')]:
        ax.add_patch(Rectangle((start,22),end-start,19,edgecolor='black',facecolor=fc,lw=.55))
        ax.text((start+end)/2,31.5,label,ha='center',va='center',size=8.2)
    for y,h,x,lab,c in [(54,41,64,'Read 2',orange),(9,22,148,'Read 16',blue)]:
        ax.text(2,y,lab,size=8.2,va='center')
        ax.plot([37,x,x],[y,y,h],color=c,lw=.85)
        ax.plot(x,h,marker='o',ms=3,color=c)
        ax.add_patch(FancyArrowPatch((x,y),(188,y),shrinkA=0,shrinkB=0,color=c,lw=.85,arrowstyle='-|>',mutation_scale=7.5))
        ax.plot([188,188],[y,h],lw=.85,color=c)
    save('fixed-logic')


if __name__=='__main__':
    planner()
    calibration()
    sparsity()
    depth()
    timeline()
    transfer()
    adapt()
    from subject_plots import plot
    plot([read(F/'subjects'/arm/'summary.json') for arm in ['question-only','five-shot']])
