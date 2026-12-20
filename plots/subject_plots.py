from pathlib import Path
import numpy as np,json,hashlib
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator,FormatStrFormatter
import textwrap
from matplotlib.lines import Line2D
dest=Path(__file__).resolve().parents[1]/'rebuilt-figures'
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
def save(name):
 # Keep the data palette separate from typography, including axis ticks and legends.
 for label in plt.gcf().findobj(mpl.text.Text):
  label.set_color('black')
 plt.savefig(dest/(name+'.pdf'),metadata={'Creator':'Matplotlib','CreationDate':None})
 plt.close()
def plot(res):
 fig,axs=plt.subplots(1,2,figsize=(6.64,2.08),gridspec_kw={'width_ratios':[1.15,1]});fig.subplots_adjust(top=.76,bottom=.20,left=.085,right=.978,wspace=.34)
 for ax in axs:
  ax.grid(lw=.55,c=line);ax.axhline(0,lw=.8,color=grey)
 ax=axs[0]
 ax.set_title('Same subject minus different subjects')
 for v,c,label,m,ls in zip(res,[blue,orange],['Question and choices only','Subject header and five demonstrations'],['o','s'],['-','-']):
  ax.plot(range(3,33),v['mask']['layer_gap'],marker=m,markersize=3.2,lw=1.2,label=label,ls=ls,color=c)
 ax.set_xticks([3,8,12,16,20,24,28,32]);ax.set_xlabel('Mistral MLP layer',labelpad=2)
 ax.set_ylabel('Difference in r',labelpad=1);ax.yaxis.set_major_locator(MaxNLocator(5))
 ax=axs[1];ax.set_title('Average gap by subject')
 for v,c,label,m in zip(res,[blue,orange],['Question only','Five-shot'],['o','s']):
  values=np.sort(v['mask']['per_subject_gap'])
  ax.plot(range(1,58),values,marker=m,color=c,ms=2.65,lw=.85)
 ax.set_xticks([1,15,29,43,57]);ax.set_xlabel('Subject rank within each condition',labelpad=2)
 ax.yaxis.set_major_locator(MaxNLocator(5))
 fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=2,handlelength=2,columnspacing=2,bbox_to_anchor=(.5,1.01))
 save('subjects')
 names=res[0]['subjects']
 assert names==res[1]['subjects']
 fig=plt.figure(figsize=(6.64,6.18))
 ax=fig.add_axes([.272,.208,.702,.768])
 mat=np.array(res[0]['mask']['matrix'])
 im=ax.imshow(mat,interpolation='nearest',cmap=mpl.colors.LinearSegmentedColormap.from_list('similarity',['#f4f8ff','#abd3fb','#257de0','#153863']),vmin=mat.min(),vmax=mat.max(),aspect='auto',rasterized=False)
 ls=[s.replace('high_school','HS').replace('computer_science','CS').replace('government_and_politics','govt. and politics').replace('elementary_mathematics','elementary math').replace('international_law','international law').replace('professional','prof.').replace('us_history','US history').replace('us_foreign','US foreign').replace('mathematics','math').replace('electrical_engineering','electrical engineering').replace('information','info.').replace('_',' ')for s in names]
 ls=[x[0].upper()+x[1:] for x in ls]
 ax.set_yticks(range(57),ls,fontsize=6.25);ax.tick_params(axis='y',pad=3,length=0)
 ax.set_xticks(range(57),ls,fontsize=6.10,rotation=60,ha='right',rotation_mode='anchor')
 ax.tick_params(axis='x',pad=2,length=0);ax.spines['bottom'].set_visible(False)
 cb=fig.add_axes([.46,.012,.514,.014]);bar=fig.colorbar(im,cax=cb,orientation='horizontal',ticklocation='top');bar.outline.set_visible(False);bar.ax.tick_params(labelsize=7.8,pad=2)
 fig.text(.014,.017,'Mean mask correlation, questions only',fontsize=8.4,va='center')
 save('subject-matrix')
