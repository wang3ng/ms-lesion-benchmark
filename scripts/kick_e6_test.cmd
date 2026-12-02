@echo off
cd /d e:\projects\homeworks\CV\Project
.\.venv\Scripts\python.exe scripts\build_msseg_expert_pairs.py --root data/raw/msseg/extracted --splits Testing --cohort-mode expert --out experiments/E6-biomarkers/pairs_experts_test_by_rater.csv >> experiments\E6-biomarkers\score_test_cmd.log 2>&1
.\.venv\Scripts\python.exe -u scripts\run_e6_experts_batched.py --pairs experiments/E6-biomarkers/pairs_experts_test_by_rater.csv --out experiments/E6-biomarkers/out_experts_test_by_rater --batch-size 7 --python .\.venv\Scripts\python.exe >> experiments\E6-biomarkers\score_test_cmd.log 2>&1
echo EXIT=%ERRORLEVEL% >> experiments\E6-biomarkers\score_test_cmd.log
