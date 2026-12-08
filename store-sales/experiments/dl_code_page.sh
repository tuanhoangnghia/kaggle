#!/bin/bash
# Download csv outputs (latest version) of every notebook in logs/code_page_refs.txt.
# Some notebooks answer "Permission 'kernels.get' was denied" to the CLI -> marked 'denied', fetch via MCP later.
# Token: pass KAGGLE_API_TOKEN in the environment.
cd "$(dirname "$0")/.." && export PYTHONIOENCODING=utf-8
while IFS= read -r ref; do
  [ -z "$ref" ] && continue
  d="ext/pub3/$(echo $ref | tr / _)"
  [ -n "$(find "$d" -name '*.csv' 2>/dev/null | head -1)" ] && continue
  [ -f "$d/nocsv" ] || [ -f "$d/denied" ] && continue
  mkdir -p "$d"
  timeout 240 kaggle kernels output "$ref" -p "$d" -q --file-pattern '.*\.csv$' >/dev/null 2>"$d/err.txt"
  n=$(find "$d" -name '*.csv' | wc -l)
  if grep -q denied "$d/err.txt"; then touch "$d/denied"; st=denied; elif [ "$n" = 0 ]; then touch "$d/nocsv"; st=nocsv; else st=ok; fi
  echo "$ref $n $st"
  sleep 2
done < logs/code_page_refs.txt
echo ALLDONE
