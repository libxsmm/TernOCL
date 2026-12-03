# OpenCL BITCOS MoE expert GEMV driver.
#   source /swtools/intel/2026.0/oneapi-vars.sh --force   (icpx + CL headers/loader)
#   make && cd build && ./bitcos_moe_ocl --t 1 --z 0.40
ONEAPI ?= /swtools/intel/2026.0
CXX      ?= icpx
CXXFLAGS  = -std=c++20 -O3 -fopenmp -I$(ONEAPI)/include -I../common
LDFLAGS   = -L$(ONEAPI)/lib -lOpenCL -fopenmp

BUILD  = build
TARGET = $(BUILD)/bitcos_moe_ocl

all: $(TARGET) $(BUILD)/bitcos_moe_prefill_ocl $(BUILD)/bitcos_moe.cl $(BUILD)/bitcos_moe_prefill.cl $(BUILD)/moe_route.clh $(BUILD)/bitcos_fp16_upcvt.cl $(BUILD)/epilogue.clh \
     $(BUILD)/bitcos_moe_i8.cl $(BUILD)/int2_moe_prefill_int8.cl $(BUILD)/int2_int8_dpas.cl

$(BUILD)/bitcos_moe_i8.cl: bitcos_moe_i8.cl | $(BUILD)
	cp $< $@

$(BUILD)/int2_moe_prefill_int8.cl: ../int2_moe/int2_moe_prefill_int8.cl | $(BUILD)
	cp $< $@

$(BUILD)/int2_int8_dpas.cl: ../int2_via_int2_x_int8_dpas/int2_int8_dpas.cl | $(BUILD)
	cp $< $@

$(TARGET): main.cpp bitcos_moe.hpp ../common/dt16.hpp ../common/bitcos.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(BUILD)/bitcos_moe_prefill_ocl: prefill.cpp bitcos_moe.hpp ../common/dt16.hpp ../common/bitcos.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

# the kernels include the unchanged dense BITCOS source and its epilogue header
$(BUILD)/bitcos_moe.cl: bitcos_moe.cl | $(BUILD)
	cp $< $@

$(BUILD)/bitcos_moe_prefill.cl: bitcos_moe_prefill.cl | $(BUILD)
	cp $< $@

$(BUILD)/moe_route.clh: ../common/moe_route.clh | $(BUILD)
	cp $< $@

$(BUILD)/bitcos_fp16_upcvt.cl: ../bitcos_fp16_upcvt/bitcos_fp16_upcvt.cl | $(BUILD)
	cp $< $@

$(BUILD)/epilogue.clh: ../common/epilogue.clh | $(BUILD)
	cp $< $@

$(BUILD):
	mkdir -p $@

clean:
	rm -rf $(BUILD)

.PHONY: all clean
