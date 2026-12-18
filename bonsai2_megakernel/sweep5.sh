#!/bin/bash
for o in "-DU=1 -DTILED -DPRE=2 -DSWZ" "-DU=2 -DTILED -DPRE=2 -DSWZ" "-DU=1 -DTILED -DPRE=4 -DSWZ"; do
  for cfg in "512 64" "1024 32"; do
    set -- $cfg
    echo "== opts [$o] WG=$1 G=$2"
    ONLY_PRE=1 MK_OPTS="$o" WGS=$1 GRIDS=$2 timeout 100 ./ubench gemv 2>&1 | grep -E "gemv_|error|fail"
  done
done
