using System;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Collections.Generic;
using System.Threading.Tasks;
using System.Diagnostics;
using static System.Math;
public class Experiment {
 static double[] normal;
 Random rng; int d;
 double U()=>rng.NextDouble();
 double Z(double u){double t=u*1000000;int i=Min(999999,(int)t);return normal[i]+(t-i)*(normal[i+1]-normal[i]);}
 double G()=>Z(U());
 class Col{
 public double[] x,u;public int[] rank,ord,bin;public ulong[] mask;public double mean,sd,iq;
 public Col(double[] v,double[] un=null){
 x=v;u=un;int n=v.Length;ord=Enumerable.Range(0,n).ToArray();var a=(double[])v.Clone();Array.Sort(a,ord);
 mean=v.Average();sd=Sqrt(v.Sum(t=>(t-mean)*(t-mean)));iq=a[3*n/4]-a[n/4];
 rank=new int[n];bin=new int[n];int b=(n+63)/64;mask=new ulong[n*b];ulong[] prev=new ulong[b];
 for(int i=0;i<n;i++){int j=ord[i];rank[j]=i+1;bin[j]=4*(i+1)/(n+1);for(int k=0;k<b;k++)mask[b*j+k]=prev[k];prev[j/64]|=1UL<<(j%64);}
 }
 public Col Sub(int[] p,int offset,int len){double[] v=new double[len];for(int i=0;i<len;i++)v[i]=x[p[offset+i]];return new Col(v);}
 }
 Col Draw(int n){var u=new double[n];for(int i=0;i<n;i++)u[i]=U();return new Col(Array.ConvertAll(u,Z),u);}
 Col Link(Col a,int r,double c){
 double[] v=new double[a.x.Length];
 for(int i=0;i<v.Length;i++){double z=G(),t=a.u[i]*Abs(r);
 double f=r==0?a.x[i]:Sign(r)*Z(Abs(2*(t-Floor(t))-1));
 v[i]=c*f+Sqrt(1-c*c)*z;if(r==0&&U()<.5)v[i]*=-1;}
 return new Col(v);}
 Col[] DrawAll(int n){
 var a=Enumerable.Range(0,d).Select(i=>Draw(n)).ToArray();
 foreach(int j in new[]{1,2,4,6,8}){int i=j==2?0:j-1; a[j]=new Col(a[j].x.Select((t,k)=>.6*a[i].x[k]+.8*t).ToArray());}
 for(int i=9;i<=15;i+=2)a[i+1]=Link(a[i],i<13?1:2,.95);
 return a;}
 double corr(Col a,Col b){double s=0;for(int i=0;i<300;i++)s+=(a.x[i]-a.mean)*(b.x[i]-b.mean);return Abs(s/a.sd/b.sd);}
 struct Stat{public double S,D,C; public int[] h;}
 static Stat StatOf(Col a,Col b,bool full=true){
 int n=a.rank.Length,k=(n+63)/64;var h=new int[16];double v=0,w=0,z=0,s=0;int l=0,r=0;
 for(int i=0;i<n;i++){
 h[4*a.bin[i]+b.bin[i]]++;if(!full)continue;
 int x=a.rank[i],y=b.rank[i];s+=(x-y)*(x-y);
 if(i>0){l+=Abs(a.rank[b.ord[i]]-a.rank[b.ord[i-1]]);r+=Abs(b.rank[a.ord[i]]-b.rank[a.ord[i-1]]);}
 int q=0;for(int j=i*k;j<(i+1)*k;j++)q+=BitOperations.PopCount(a.mask[j]&b.mask[j]);
 v+=q*(q-1);w+=(double)(x-1)*(x-2)*(y-1)*(y-2);z+=(double)(x-2)*(y-2)*q;}
 return new Stat{S=1-6*s/n/(n*n-1),C=1-3.0*Min(l,r)/(n*n-1),D=30*((n-2)*(n-3)*v+w-2*(n-2)*z)/n/(n-1)/(n-2)/(n-3)/(n-4),h=h};}
 static double H(int[] a,int[] b,int k){double s=0;for(int i=0;i<16;i++){int t=a[i]-k*b[i];s+=(double)(t*t)/Max(1,a[i]+b[i]);}return s/k;}
 class Pair{
 public int i,j;public bool sel;public Stat R;public double sd,sc,sh,mc,mh,md;
 public Pair(int x,int y){i=x;j=y;}
 public void Add(Col[] a,Col[] b){
 var t=StatOf(a[i],a[j]);var h=H(StatOf(b[i],b[j],false).h,t.h,2);
 md+=t.D;mc+=t.C;mh+=h;sd+=t.D*t.D;sc+=t.C*t.C;sh+=h*h;}
 public void Done(){sd=Sqrt((sd-md*md/50)/49);sc=Sqrt((sc-mc*mc/50)/49);sh=Sqrt((sh-mh*mh/50)/49);mc/=50;mh/=50;}
 public void Eval(Col[] a,double[] o){
 var t=StatOf(a[i],a[j]);if(sel)o[1]=Max(o[1],Abs(t.S-R.S));
 o[2]=Max(o[2],Abs(t.D-R.D)/sd);o[3]=Max(o[3],Abs(t.C-mc)/sc);o[4]=Max(o[4],(H(R.h,t.h,3)-mh)/sh);}
 }
 class View{
 public int i,j;double f,m;double[] a,b;
 double V(Col[] x,int k)=>x[i].x[k]+f*x[j].x[k];
 public View(Col[] x,int p,int q,int sign,int[][] splits,int[] mx){
 i=p;j=q;f=sign*x[i].iq/x[j].iq;
 a=new double[300];for(int k=0;k<300;k++)a[k]=V(x,k);
 int[] ix=Enumerable.Range(0,300).ToArray();Array.Sort(a,ix);m=(a[149]+a[150])/2;
 b=Array.ConvertAll(a,t=>Abs(t-m));var iy=(int[])ix.Clone();Array.Sort(b,iy);
 var rx=new int[300];var ry=new int[300];for(int k=0;k<300;k++){rx[ix[k]]=k+1;ry[iy[k]]=k+1;}
 for(int t=0;t<500;t++){int l=0,r=0;var h=splits[t];for(int k=0;k<100;k++){l+=rx[h[k]];r+=ry[h[k]];}mx[t]=Max(mx[t],Max(Abs(l-15050),Abs(r-15050)));}
 }
 static int Count(double[] a,double v){int l=0,r=300;while(l<r){int k=(l+r)/2;if(a[k]<v)l=k+1;else r=k;}return l;}
 public double Eval(Col[] x){int l=0,r=0;for(int k=0;k<100;k++){double v=V(x,k);l+=Count(a,v);r+=Count(b,Abs(v-m));}return Max(Abs(l-15000),Abs(r-15000))/15000.0;}
 }
 void Run(int id,int dim,int nnull){
 d=dim;rng??=new Random(41239+dim*10000+id);var sw=Stopwatch.StartNew();
 var R=DrawAll(300);var pairs=new List<Pair>();for(int i=0;i<d;i++)for(int j=i+1;j<d;j++)pairs.Add(new Pair(i,j));
 int loops=0;
 while(true){
 foreach(var p in pairs)p.sel=false;foreach(var p in pairs.OrderByDescending(p=>corr(R[p.i],R[p.j])).Take(3*d))p.sel=true;
 bool ok=true;foreach(int i in new[]{9,11,13,15})if(pairs.First(p=>p.i==i&&p.j==i+1).sel!=(i==9||i==13)){R[i]=Draw(300);R[i+1]=Link(R[i],i<13?1:2,.95);ok=false;}
 if(ok)break;if(++loops>2000){Run(id,dim,nnull);return;}}
 var targets=new List<Pair>();
 foreach(bool sel in new[]{true,false}){
 var eligible=pairs.Where(p=>p.sel==sel&&p.j>=17&&p.i>=17).ToArray();
 if(eligible.Length==0){Run(id,dim,nnull);return;}
 targets.Add(eligible[rng.Next(eligible.Length)]);}
 int[][] splits=new int[500][];for(int t=0;t<500;t++){var p=Enumerable.Range(0,300).ToArray();rng.Shuffle(p);splits[t]=p;}
 foreach(var p in pairs)p.R=StatOf(R[p.i],R[p.j]);
 for(int t=0;t<50;t++){
 var a=R.Select(v=>v.Sub(splits[t],0,100)).ToArray();var b=R.Select(v=>v.Sub(splits[t],100,200)).ToArray();
 foreach(var p in pairs)p.Add(a,b);}
 foreach(var p in pairs)p.Done();
 double FloorOf(Func<Pair,double> f){var a=pairs.Select(f).Order().ToArray();return (a[a.Length/2-1]+a[a.Length/2])/4;}
 double fd=FloorOf(p=>p.sd),fc=FloorOf(p=>p.sc),fh=FloorOf(p=>p.sh);
 foreach(var p in pairs){p.sd=Max(fd,p.sd);p.sc=Max(fc,p.sc);p.sh=Max(fh,p.sh);}
 double prepP=sw.Elapsed.TotalMilliseconds;
 int[] mx=new int[500];var views=new List<View>();for(int i=0;i<d;i++)views.Add(new View(R,i,i,0,splits,mx));
 foreach(var p in pairs.Where(p=>p.sel))foreach(int h in new[]{1,-1})views.Add(new View(R,p.i,p.j,h,splits,mx));
 double prepL=sw.Elapsed.TotalMilliseconds-prepP;
 using var file=new StreamWriter($"multi/r{dim}_{id}.csv");
 void Save(string label,double[] o){int cnt=1;foreach(int v in mx)if(v>=o[0]*10000-1e-8)cnt++;o[0]=-Log(cnt/501.0);file.WriteLine(label+","+string.Join(",",o.Select(v=>v.ToString("G10",System.Globalization.CultureInfo.InvariantCulture))));}
 double tp=0,tl=0;
 for(int t=0;t<nnull;t++){
 var x=DrawAll(100);var o=new double[5];double start=sw.Elapsed.TotalMilliseconds;
 foreach(var p in pairs)p.Eval(x,o);tp+=sw.Elapsed.TotalMilliseconds-start;start=sw.Elapsed.TotalMilliseconds;
 foreach(var v in views)o[0]=Max(o[0],v.Eval(x));tl+=sw.Elapsed.TotalMilliseconds-start;Save("null",o);
 if(t>0||id<100)continue;
 var baseScores=new Dictionary<int,double[]>();
 void Test(string name,int j,Col y){
 if(!baseScores.TryGetValue(j,out var a)){a=new double[5];foreach(var p in pairs)if(p.i!=j&&p.j!=j)p.Eval(x,a);foreach(var v in views)if(v.i!=j&&v.j!=j)a[0]=Max(a[0],v.Eval(x));baseScores[j]=a;}
 var z=(double[])a.Clone();var old=x[j];x[j]=y;foreach(var p in pairs)if(p.i==j||p.j==j)p.Eval(x,z);foreach(var v in views)if(v.i==j||v.j==j)z[0]=Max(z[0],v.Eval(x));x[j]=old;Save(name,z);}
 foreach(var p in targets){
 string tag=p.sel?"_m":"_u";int j=p.j;var a=x[p.i];
 foreach(int h in new[]{0,1,-1,2,3})foreach(int c in new[]{60,80,95})Test(new[]{"X","U","P2","P3"}[Abs(h)]+(h<0?"inv":"")+c+tag,j,Link(a,h,c*.01));
 Test("linear"+tag,j,new Col(a.x.Select(v=>.6*v+.8*G()).ToArray()));
 Test("mixture"+tag,j,new Col(a.x.Select(v=>{double c=U()<1.0/3?.96:-.48;return c*v+Sqrt(1-c*c)*G();}).ToArray()));
 }
 foreach(int i in new[]{9,11,13,15}){
 int h=i<13?1:2;string tag=(h==1?"U":"P2")+(i==9||i==13?"_m":"_u");
 Test("loss"+tag,i+1,Draw(100));Test("weak"+tag,i+1,Link(x[i],h,.6));Test("flip"+tag,i+1,Link(x[i],-h,.95));Test("replace"+tag,i+1,Link(x[i],h+1,.95));}
 Test("shift",17,new Col(x[17].x.Select(v=>v+.5).ToArray()));Test("scale",17,new Col(x[17].x.Select(v=>v*1.5).ToArray()));
 var copy=(Col[])x.Clone();copy[17]=Link(x[9],1,.8);copy[18]=Link(x[11],2,.8);copy[19]=Link(x[13],0,.8);var multi=new double[5];foreach(var p in pairs)p.Eval(copy,multi);foreach(var v in views)multi[0]=Max(multi[0],v.Eval(copy));Save("multiple",multi);
 }
 file.WriteLine(FormattableString.Invariant($"time,{prepP},{prepL},{tp/nnull},{tl/nnull},{loops}"));
 }
 public static void Start(int lo,int hi,int workers,int nn){
 normal=new double[1000001];Buffer.BlockCopy(File.ReadAllBytes("multi/quantile.bin"),0,normal,0,8000008);
 Parallel.For(lo*3,hi*3,new ParallelOptions{MaxDegreeOfParallelism=workers},i=>{new Experiment().Run(i/3,20<<(i%3),i/3<100?nn:10);});}
}
