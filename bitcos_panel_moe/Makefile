# BITCOS MoE prefill as L3-resident int2 expert groups + fp16 DPAS.
#   make CXX=g++ && cd build && ./bitcos_panel_moe_ocl --t 1024 --z 0.40
ONEAPI ?= /swtools/intel/2026.0
CXX      ?= icpx
CXXFLAGS  = -std=c++20 -O3 -fopenmp -I$(ONEAPI)/include -I../common -I../bitcos_moe
LDFLAGS   = -L$(ONEAPI)/lib -lOpenCL -fopenmp

BUILD  = build
TARGET = $(BUILD)/bitcos_panel_moe_ocl

all: $(TARGET) $(BUILD)/bitcos_panel_moe.cl $(BUILD)/int2_moe_prefill.cl $(BUILD)/int2_fp16_upcvt.cl \
     $(BUILD)/epilogue.clh $(BUILD)/bitcos_decode8.clh

$(TARGET): prefill.cpp ../bitcos_moe/bitcos_moe.hpp ../common/bitcos.hpp ../common/dt16.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(BUILD)/bitcos_panel_moe.cl: bitcos_panel_moe.cl | $(BUILD)
	cp $< $@

$(BUILD)/int2_moe_prefill.cl: ../int2_moe/int2_moe_prefill.cl | $(BUILD)
	cp $< $@

$(BUILD)/int2_fp16_upcvt.cl: ../int2_fp16_upcvt/int2_fp16_upcvt.cl | $(BUILD)
	cp $< $@

$(BUILD)/%.clh: ../common/%.clh | $(BUILD)
	cp $< $@

$(BUILD):
	mkdir -p $@

clean:
	rm -rf $(BUILD)

.PHONY: all clean
