param([int]$lo=0,[int]$hi=500)
Add-Type -Path multi/experiment.cs
[Experiment]::Start($lo,$hi,12,60)
