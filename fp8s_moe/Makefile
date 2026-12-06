# OpenCL driver for the E4M3-scale MoE experts: native 1-bit or BITCOS gate/up, BITCOS down (decode + fused prefill).
#   make CXX=g++ && cd build && ./fp8s_moe_ocl --t 1 --pin-cpu 4
ONEAPI ?= /swtools/intel/2026.0
CXX      ?= icpx
CXXFLAGS  = -std=c++20 -O3 -fopenmp -I$(ONEAPI)/include -I../common -I../bitcos_fp8s_moe
LDFLAGS   = -L$(ONEAPI)/lib -lOpenCL -fopenmp

BUILD  = build
TARGET = $(BUILD)/fp8s_moe_ocl
# kernels and everything they include, next to the binary (compiled at run time)
KSRC = int1_fp8s_moe.cl bitcos_fp8s_moe_fused.cl bitcos_panel_i8_moe.cl bitcos_fp8s_moe_wg.cl bitcos_i8_moe_wg.cl ../bitcos_fp8s_moe/bitcos_fp8s_moe.cl \
       ../bitcos_fp8s_upcvt/bitcos_fp8s_upcvt.cl ../int1_fp8s_upcvt/int1_fp8s_upcvt.cl \
       ../int2_moe/int2_moe_prefill_int8.cl ../int2_via_int2_x_int8_dpas/int2_int8_dpas.cl \
       ../common/moe_fp8s.clh ../common/moe_route.clh ../common/epilogue.clh ../common/e4m3.clh \
       ../common/bitcos_decode8.clh ../int1_via_int2_x_int8_dpas/int1_i8_moe.cl ../int1_via_int2_x_int8_dpas/int1_i2.clh
KDST = $(addprefix $(BUILD)/,$(notdir $(KSRC)))

all: $(TARGET) $(KDST)

$(TARGET): main.cpp ../bitcos_fp8s_moe/bitcos_fp8s_moe.hpp ../common/dt16.hpp ../common/bitcos.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(KDST): $(KSRC) | $(BUILD)
	cp $(KSRC) $(BUILD)/

$(BUILD):
	mkdir -p $@

clean:
	rm -rf $(BUILD)

.PHONY: all clean
