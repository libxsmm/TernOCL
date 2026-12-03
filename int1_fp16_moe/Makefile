# OpenCL 1-bit MoE expert GEMV driver.
#   source /swtools/intel/2026.0/oneapi-vars.sh --force   (icpx + CL headers/loader)
#   make && cd build && ./int1_moe_ocl --t 1
ONEAPI ?= /swtools/intel/2026.0
CXX      ?= icpx
CXXFLAGS  = -std=c++20 -O3 -I$(ONEAPI)/include -I../common
LDFLAGS   = -L$(ONEAPI)/lib -lOpenCL

BUILD  = build
TARGET = $(BUILD)/int1_moe_ocl

all: $(TARGET) $(BUILD)/int1_moe_prefill_ocl $(BUILD)/int1_moe.cl $(BUILD)/int1_moe_prefill.cl $(BUILD)/moe_route.clh $(BUILD)/int1_fp16_upcvt.cl $(BUILD)/epilogue.clh

$(TARGET): main.cpp int1_moe.hpp ../common/dt16.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(BUILD)/int1_moe_prefill_ocl: prefill.cpp int1_moe.hpp ../common/dt16.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

# the kernels include the unchanged dense 1-bit source and its epilogue header
$(BUILD)/int1_moe.cl: int1_moe.cl | $(BUILD)
	cp $< $@

$(BUILD)/int1_moe_prefill.cl: int1_moe_prefill.cl | $(BUILD)
	cp $< $@

$(BUILD)/moe_route.clh: ../common/moe_route.clh | $(BUILD)
	cp $< $@

$(BUILD)/int1_fp16_upcvt.cl: ../int1_fp16_upcvt/int1_fp16_upcvt.cl | $(BUILD)
	cp $< $@

$(BUILD)/epilogue.clh: ../common/epilogue.clh | $(BUILD)
	cp $< $@

$(BUILD):
	mkdir -p $@

clean:
	rm -rf $(BUILD)

.PHONY: all clean
