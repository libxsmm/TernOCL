#!/bin/bash
for o in "-DU=1" "-DU=1 -DTILED" "-DU=2 -DTILED" "-DU=4 -DTILED"; do
  for cfg in "512 64" "1024 32"; do
    set -- $cfg
    echo "== opts [$o] WG=$1 G=$2"
    MK_OPTS="$o" WGS=$1 GRIDS=$2 timeout 100 ./ubench gemv 2>&1 | grep -E "gemv_|check|error|fail"
  done
done
