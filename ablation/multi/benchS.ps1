$src=Get-Content multi/experiment.cs -Raw
$src=$src.Replace('public class Experiment {','public class Experiment { public static int mode=5;')
$src=$src.Replace('int q=0;for','if(mode==3)continue;int q=0;for').Replace('s+=(x-y)*(x-y);','if(mode==5)s+=(x-y)*(x-y);')
$src=$src.Replace('o[2]=Max','if(mode>=4)o[2]=Max').Replace('if(sel)o[1]','if(mode==5&&sel)o[1]')
$src=$src.Replace('multi/r{dim}_{id}.csv','multi/noS{mode}_{dim}_{id}.txt')
$src=$src.Replace('if(t>0||id<100)continue;', 'if(t>=0)continue;')
$src=$src.Replace('public static void Start','public static void Verify(){var a=new Col(new double[]{1,4,2,7,3,8,6,5});var b=new Col(new double[]{5,6,1,7,4,2,3,8});var t=StatOf(a,b);File.WriteAllText("multi/check.txt",FormattableString.Invariant($"{t.D},{t.C},{t.S},")+string.Join(",",t.h));} public static void Start')
Add-Type -TypeDefinition $src
[Experiment]::Verify()
foreach($id in 0..5){
 foreach($m in (4..5 | Sort-Object {($_+$id)%2})){
  [Experiment]::mode=$m
  [Experiment]::Start($id,($id+1),1,20)
 }
}
