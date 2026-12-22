# Extract from history/create9.py, adjusted caption.
from pathlib import Path
import numpy as np, matplotlib.pyplot as plt, csv,re,shutil
f=Path('.')
plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
def save(n):
 plt.savefig(f/(n+'.pdf'),bbox_inches='tight',pad_inches=.05);plt.savefig(n+'.png',dpi=220,bbox_inches='tight',pad_inches=.05);plt.close()
blue,red,gray='#124775','#bc502e','#5c8391'
fig,axes=plt.subplots(1,2,figsize=(6.2,1.9),layout='constrained')
import datetime as dt
for ax,key in zip(axes,['Total','Taxi']):
 tags={r['date'] for r in csv.DictReader(open('daily.csv')) if r['series']==key and r['split']=='test'}
 data={}
 for row in list(csv.reader(open('bike.csv' if key=='Total' else 'taxi.csv')))[1:]:
  if key=='Total':day,h,vv=row[1],int(row[5]),int(row[-1])
  else:day,h,vv=row[0][:10],int(row[0][11:13])*2+int(row[0][14:16])//30,float(row[1])
  if day in tags:data.setdefault(day,{})[h]=vv
 for wk,c,st in [(False,blue,'Thu–Fri'),(True,red,'Sat–Sun')]:
  yy=np.mean([[d[i] for i in range(len(d))] for day,d in data.items() if (dt.date.fromisoformat(day).weekday()>=5)==wk],0)
  ax.plot(np.arange(len(yy))*24/len(yy),yy,color=c,label=st)
 ax.set_xticks([0,6,12,18,24]);ax.set_xlabel('Hour');ax.set_title('Bike rentals per hour' if key=='Total' else 'Taxi passengers per half hour',fontsize=9)
axes[0].legend(fontsize=7,frameon=False)
save('fig_daily')