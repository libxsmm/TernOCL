ONEAPI ?= /swtools/intel/2026.0
CXX    ?= icpx

build/bw_probe: bw_probe.cpp
	mkdir -p build
	$(CXX) -O3 -std=c++20 -I$(ONEAPI)/include $< -o $@ -L$(ONEAPI)/lib -lOpenCL

clean:
	rm -rf build
