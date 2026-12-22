from screen import *
z=source()
for h,k in [(38,41),(3,24)]:
 a=np.load(p/'screen.npy')
 for b in [10,12,13,14,18,19]:print(h,k,b,a[b-1,:,:,h-1,k-1].mean((0,1)).round(2),np.abs(a[b-1,:,:,h-1,k-1,0]).mean().round(2))
