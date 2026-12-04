# Xe compute-peak probe: make CXX=g++ && ./build/peak --dpas ; ./build/peak --gemm 1024 5120 17408
CXX      ?= icpx
CXXFLAGS  = -std=c++20 -O3 -I../../common
LDFLAGS   = -lOpenCL

BUILD = build

all: $(BUILD)/peak $(BUILD)/peak.cl

$(BUILD)/peak: peak.cpp ../../common/dt16.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(BUILD)/peak.cl: peak.cl | $(BUILD)
	cp $< $@

$(BUILD):
	mkdir -p $@

clean:
	rm -rf $(BUILD)

.PHONY: all clean
