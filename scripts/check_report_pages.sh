#!/usr/bin/env bash
# IEEE report must have five pages before references and a later bonus appendix.
set -euo pipefail
pdf=${1:-report/final_report.pdf}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
pdftotext -f 1 -l 1 -layout "$pdf" "$tmp/page1"
pdftotext -f 1 -l 5 "$pdf" "$tmp/main"
pdftotext -f 5 -l 5 "$pdf" "$tmp/page5"
pdftotext -f 6 -l 6 "$pdf" "$tmp/refs"
pdftotext -f 7 -l 7 "$pdf" "$tmp/page7"
pdftotext -f 7 "$pdf" "$tmp/appendix"
tr -d '[:space:]' < "$tmp/page5" > "$tmp/page5_compact"
grep -Eq '^[[:space:]]*Jayapradeep Jayaraman Srinivas[[:space:]]*$' "$tmp/page1"
grep -qi 'Thethree-modelcomparisonusedall40,000patches' "$tmp/page5_compact"
grep -q '0.9868' "$tmp/main"
grep -q '0.9990' "$tmp/main"
grep -q '10.17632/5y9wdsg2zt.1' "$tmp/refs"
tr -d '[:space:]' < "$tmp/page7" > "$tmp/page7_compact"
grep -qi 'BonusCreditEvidence' "$tmp/page7_compact"
grep -qi 'Runnable demonstration' "$tmp/appendix"
if grep -q '10.17632/5y9wdsg2zt.1' "$tmp/main"; then
  echo 'References must start after the five main pages.' >&2
  exit 1
fi
if tr -d '[:space:]' < "$tmp/refs" | grep -qi 'BonusCreditEvidence'; then
  echo 'The bonus appendix must follow the references page.' >&2
  exit 1
fi
pdfinfo "$pdf" | grep Pages
