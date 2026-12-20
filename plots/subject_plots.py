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
 control_path = Path(__file__).resolve().parents[1]/'results/subjects/random_projection/comparison.json'
 control = json.loads(control_path.read_text())
 assert control['subjects'] == res[0]['subjects'] == res[1]['subjects']
 assert np.isclose(control['nt']['gap'], res[0]['mask']['gap'], atol=1e-6)
 fig,axs=plt.subplots(1,2,figsize=(6.64,2.06),gridspec_kw={'width_ratios':[1.15,1]})
 fig.subplots_adjust(top=.76,bottom=.20,left=.085,right=.978,wspace=.34)
 for ax in axs:
  ax.grid(lw=.55,c=line)
  ax.axhline(0,lw=.8,color=grey)
 # The control uses the same question-only prompts as the trained reference.
 # Sort each set of subject gaps independently, as in the original figure.
 series=[
    (control['nt'], blue, 'NT · question only', 'o', '-'),
    (res[1]['mask'], orange, 'NT · five examples', 's', '-'),
    (control['random_mean'], '#00775c', 'Random · question only', '^', '--'),
 ]
 for v,c,label,marker,ls in series:
  axs[0].plot(range(3,33),v['layer_gap'],marker=marker,markersize=3.2,lw=1.1,
              label=label,ls=ls,color=c,markevery=3 if ls=='--' else 1)
  values=np.sort(v['per_subject_gap'])
  axs[1].plot(range(1,58),values,marker=marker,color=c,ms=2.65,lw=.95,ls=ls,
              markevery=3 if ls=='--' else 1)
 axs[0].set_title('Same subject minus different subjects')
 axs[0].set_xticks([3,8,12,16,20,24,28,32])
 axs[0].set_xlabel('Mistral MLP layer',labelpad=2)
 axs[0].set_ylabel('Difference in r',labelpad=1)
 axs[1].set_title('Average gap by subject')
 axs[1].set_xticks([1,15,29,43,57])
 axs[1].set_xlabel('Subject rank within each condition',labelpad=2)
 for ax in axs:
  ax.yaxis.set_major_locator(MaxNLocator(5))
 fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=3,
            handlelength=2,columnspacing=1.8,bbox_to_anchor=(.5,1.01))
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
