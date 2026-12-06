#!/bin/sh
# usage: sh scripts_fetch_md.sh <run> <seed...>   copies Volume md analysis into results/<run>/md/seed<k>/
run=$1; shift
for k in "$@"; do
  if [ "$k" = 1 ]; then src="md/$run"; else src="md/$run/seed$k"; fi
  mkdir -p results/$run/md/seed$k
  for f in analysis.json curves.npz; do modal volume get --force lips-mlip $src/$f results/$run/md/seed$k/ >/dev/null; done
done
