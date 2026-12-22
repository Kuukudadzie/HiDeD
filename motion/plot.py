from screen import *
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10,'pdf.fonttype':42})
fig,axs=plt.subplots(3,4,figsize=(11,8))
for j in range(4):
 for m in [0,1]:
  ax=axs[m,j]
  x=np.load(p/'U1.npy')[j+4,m,3:]
  z=ranks(x)/126
  ax.hexbin(*z.reshape(-1,2).T,gridsize=38,cmap='Blues' if not m else 'Oranges',mincnt=1,bins='log',linewidths=.1)
  ax.set(xlim=(0,1),ylim=(0,1),xticks=[0,.5,1],yticks=[0,.5,1])
  ax.set_title(('Stepper' if not m else 'Cross trainer')+'   |   $Q_U$ = %.2f'%diag(x)[:,0,1,1].mean(),fontsize=10)
  if not j:ax.set_ylabel('Arm gyro Z, rank')
  if m:ax.set_xlabel('Left leg magnetometer X, rank',fontsize=8)
 ax=axs[2,j]
 x=np.load(p/'X2.npy')[j+4,1]
 z=ranks(x)/126
 for h,color in enumerate(['#24589b','#ce4828']):
  ax.scatter(*z[h*30:(h+1)*30].reshape(-1,2).T,s=1.5,color=color,alpha=.18,edgecolors='none',rasterized=True)
 ax.set(title='Walk   |   P%d'%(j+5),xlim=(0,1),ylim=(0,1),xticks=[0,.5,1],yticks=[0,.5,1],xlabel='Right leg magnetometer X, rank')
 if not j:ax.set_ylabel('Magnetometer Y, rank')
 for ax in axs[:,j]:
  ax.spines[['top','right']].set_visible(False)
  ax.xaxis.label.set_fontsize(8)
 fig.text(.177+j*.232,.952,'Participant '+str(j+5),ha='center',weight='bold',fontsize=12)
fig.subplots_adjust(left=.085,right=.97,bottom=.115,top=.886,hspace=.66,wspace=.31)
fig.text(.08,.02,'Ranks computed within 5 s windows. Walking panels overlay the first (blue) and second (red) 150 s of each recording.',fontsize=10)
fig.savefig(p/'DSADS_U_X.pdf',dpi=180);fig.savefig(p/'DSADS_U_X.png',dpi=104)
