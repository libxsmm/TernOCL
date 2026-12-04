# Fused int2 MoE prefill (gather in gate_up, gate+up in one GEMM, combine in down's epilogue).
#   make CXX=g++ && cd build && ./int2_moe_fused_ocl --t 1024
ONEAPI ?= /swtools/intel/2026.0
CXX      ?= icpx
CXXFLAGS  = -std=c++20 -O3 -I$(ONEAPI)/include -I../common
LDFLAGS   = -L$(ONEAPI)/lib -lOpenCL

BUILD  = build
TARGET = $(BUILD)/int2_moe_fused_ocl

all: $(TARGET) $(BUILD)/int2_moe_fused.cl $(BUILD)/int2_moe_prefill.cl $(BUILD)/int2_fp16_upcvt.cl $(BUILD)/epilogue.clh

$(TARGET): prefill.cpp ../common/dt16.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(BUILD)/int2_moe_fused.cl: int2_moe_fused.cl | $(BUILD)
	cp $< $@

$(BUILD)/int2_moe_prefill.cl: ../int2_moe/int2_moe_prefill.cl | $(BUILD)
	cp $< $@

$(BUILD)/int2_fp16_upcvt.cl: ../int2_fp16_upcvt/int2_fp16_upcvt.cl | $(BUILD)
	cp $< $@

$(BUILD)/epilogue.clh: ../common/epilogue.clh | $(BUILD)
	cp $< $@

$(BUILD):
	mkdir -p $@

clean:
	rm -rf $(BUILD)

.PHONY: all clean
