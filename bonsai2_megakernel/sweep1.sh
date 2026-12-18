#!/bin/bash
for o in "" "-DPFN" "-DU=4" "-DPFN -DU=4"; do
  for cfg in "512 64" "1024 32"; do
    set -- $cfg
    echo "== opts [$o] WG=$1 G=$2"
    MK_OPTS="$o" WGS=$1 GRIDS=$2 timeout 100 ./ubench gemv 2>&1 | grep gemv_seq
  done
done
