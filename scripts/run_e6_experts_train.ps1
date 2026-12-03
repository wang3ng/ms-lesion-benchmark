$ErrorActionPreference = "Stop"
Set-Location "e:\projects\homeworks\CV\Project"
$py = ".\.venv\Scripts\python.exe"
$log = "experiments\E6-biomarkers\score_train.log"
"START $(Get-Date -Format o)" | Set-Content -Path $log -Encoding ascii
& $py scripts\build_msseg_expert_pairs.py --root data/raw/msseg/extracted --splits Training --cohort-mode expert --out experiments/E6-biomarkers/pairs_experts_train_by_rater.csv 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $py -u scripts\run_e6_experts_batched.py --pairs experiments/E6-biomarkers/pairs_experts_train_by_rater.csv --out experiments/E6-biomarkers/out_experts_train_by_rater --batch-size 7 --python $py 2>&1 | Tee-Object -FilePath $log -Append
$code = $LASTEXITCODE
"END $(Get-Date -Format o) exit=$code" | Add-Content -Path $log -Encoding ascii
exit $code
