# OpenCL BITCOS x E4M3-scale MoE drivers (decode GEMVs + prefill grouped GEMMs, Xe3).
#   make CXX=g++ && cd build && ./bitcos_fp8s_moe_ocl --t 1 --z 0.40
ONEAPI ?= /swtools/intel/2026.0
CXX      ?= icpx
CXXFLAGS  = -std=c++20 -O3 -fopenmp -I$(ONEAPI)/include -I../common
LDFLAGS   = -L$(ONEAPI)/lib -lOpenCL -fopenmp

BUILD  = build
TARGET = $(BUILD)/bitcos_fp8s_moe_ocl

all: $(TARGET) $(BUILD)/bitcos_fp8s_moe_prefill_ocl $(BUILD)/bitcos_fp8s_moe.cl $(BUILD)/bitcos_fp8s_moe_prefill.cl \
     $(BUILD)/moe_route.clh $(BUILD)/bitcos_fp8s_upcvt.cl $(BUILD)/epilogue.clh $(BUILD)/e4m3.clh

$(TARGET): main.cpp bitcos_fp8s_moe.hpp ../common/dt16.hpp ../common/bitcos.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(BUILD)/bitcos_fp8s_moe_prefill_ocl: prefill.cpp bitcos_fp8s_moe.hpp ../common/dt16.hpp ../common/bitcos.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

# the kernels include the dense BITCOS x E4M3 source and its epilogue header
$(BUILD)/bitcos_fp8s_moe.cl: bitcos_fp8s_moe.cl | $(BUILD)
	cp $< $@

$(BUILD)/bitcos_fp8s_moe_prefill.cl: bitcos_fp8s_moe_prefill.cl | $(BUILD)
	cp $< $@

$(BUILD)/moe_route.clh: ../common/moe_route.clh | $(BUILD)
	cp $< $@

$(BUILD)/bitcos_fp8s_upcvt.cl: ../bitcos_fp8s_upcvt/bitcos_fp8s_upcvt.cl | $(BUILD)
	cp $< $@

$(BUILD)/epilogue.clh: ../common/epilogue.clh | $(BUILD)
	cp $< $@

$(BUILD)/e4m3.clh: ../common/e4m3.clh | $(BUILD)
	cp $< $@

$(BUILD):
	mkdir -p $@

clean:
	rm -rf $(BUILD)

.PHONY: all clean
