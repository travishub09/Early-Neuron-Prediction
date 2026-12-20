"""Visualize the planned contrast and layer curves from the checked record."""
from pathlib import Path
import json
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt



def draw(folder, destination):
    d=json.loads((folder/'comparison.json').read_text())
    tr,rd=d['nt'],d['random_mean']
    blue='#186fc5';orange='#cb5515';gray='#777777';pale='#e1e5e9'
    mpl.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':11,'pdf.fonttype':42,
        'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':gray,'axes.axisbelow':True,
        'xtick.major.size':3,'ytick.major.size':3,'xtick.color':'black','ytick.color':'black'})
    fig=plt.figure(figsize=(10,5.45))
    fig.text(.063,.91,'Do random projections reproduce the MMLU subject gap?',fontsize=20,weight='bold')
    fig.text(.064,.852,'Question and choices only   /   Mistral-7B-v0.1   /   One trained checkpoint   /   Final prompt token',fontsize=12)
    ax=fig.add_axes([.102,.264,.26,.46])
    ax.set_title('Overall gap',fontsize=13,weight='bold',pad=10)
    ax.grid(axis='y',color=pale,lw=.75)
    for pos,obj,c in [(0,tr,blue),(1,rd,orange)]:
        lo,hi=obj['gap_ci'];y=obj['gap']
        ax.errorbar(pos,y,yerr=[[y-lo],[hi-y]],capsize=5,marker='o',lw=1.65,color=c,ms=7)
        ax.annotate(f'{y:.5f}',xy=(pos,hi),xytext=(0,7),textcoords='offset points',ha='center',fontsize=12)
    ax.set_xlim(-.65,1.65)
    ax.set_xticks([0,1],[f"NT-50\n{d['nt_retention']:.2%} kept",f"Random\n{d['random_retention']:.2%} kept"])
    ax.set_ylabel('Within-subject r minus across-subject r')
    ax.axhline(0,color=gray,lw=.6)
    lo=min(0,tr['gap_ci'][0],rd['gap_ci'][0]);hi=max(0,tr['gap_ci'][1],rd['gap_ci'][1])
    ax.set_ylim(lo-.025*(hi-lo),hi+.17*(hi-lo))
    ax=fig.add_axes([.466,.264,.49,.46])
    ax.set_title('Gap by Mistral layer',fontsize=13,weight='bold',pad=10)
    ax.grid(color=pale,lw=.75)
    layers=np.arange(3,33)
    for obj,c,marker,lab in [(tr,blue,'o','NT-50'),(rd,orange,'s','Random mean')]:
        ax.plot(layers,obj['layer_gap'],marker=marker,ms=3.8,color=c,label=lab,lw=1.3)
    ax.axhline(0,color=gray,lw=.6)
    ax.set_xlim(2.5,32.5)
    ax.set_xticks([3,8,12,16,20,24,28,32])
    ax.set_xlabel('Routed MLP layer')
    ax.legend(loc='lower center',ncol=2,fontsize=10,frameon=True,edgecolor='white',framealpha=.94)
    lower,upper=d['paired_ci95']
    fig.text(.063,.105,f"NT minus random: {d['nt_minus_random']:+.5f}    |    Paired 95% subject interval [{lower:+.5f}, {upper:+.5f}]",fontsize=12,weight='bold')
    fig.text(.063,.051,f"{d['eligible']:,} unique questions, {len(d['subjects'])} subjects, {d['draw_count']} projection draws. Bars show subject uncertainty. NT alone uses explicit history.",fontsize=11)
    fig.savefig(destination/'comparison.pdf',metadata={'Creator':'Matplotlib','CreationDate':None})
    fig.savefig(destination/'comparison.png',dpi=152)
    plt.close(fig)


if __name__ == '__main__':
    here = Path(__file__).resolve().parent
    destination = here.parents[2] / 'rebuilt-figures' / 'random-projection'
    destination.mkdir(parents=True, exist_ok=True)
    draw(here, destination)
