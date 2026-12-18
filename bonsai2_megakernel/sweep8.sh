#!/bin/bash
for o in "" "-DSYNC_DEV_BARRIER"; do
MK_OPTS="$o" WGS=1024 GRIDS=32 timeout 60 ./ubench barrier | grep barrier
MK_OPTS="$o" WGS=512 GRIDS=64 timeout 60 ./ubench barrier | grep barrier
done
