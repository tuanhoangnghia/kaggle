import csv, sys
# usage: addrow.py no file desc predicted
with open("logs/submissions.csv", "a", newline="") as f:
    csv.writer(f).writerow([sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], "", "2026-12-08"])
