@echo off
cd /d e:\projects\homeworks\CV\Project
.\.venv\Scripts\python.exe -u scripts\run_e6_experts_batched.py --pairs experiments/E6-biomarkers/pairs_experts_train_by_rater.csv --out experiments/E6-biomarkers/out_experts_train_by_rater --batch-size 7 --python .\.venv\Scripts\python.exe >> experiments\E6-biomarkers\score_train_cmd.log 2>&1
echo EXIT=%ERRORLEVEL% >> experiments\E6-biomarkers\score_train_cmd.log
