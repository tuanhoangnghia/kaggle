#!/bin/bash
# usage: fetch_urls.sh <file with "dirname url" lines>  -> ext/pub3/<dirname>/submission.csv
cd "$(dirname "$0")/.."
while read -r name url; do
  [ -z "$url" ] && continue; mkdir -p "ext/pub3/$name"
  curl -s -L -o "ext/pub3/$name/submission.csv" --max-time 120 "$url"
  echo "$name $(wc -l < ext/pub3/$name/submission.csv) lines $(head -c 20 ext/pub3/$name/submission.csv | head -1)"
done < "$1"
