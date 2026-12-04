# OpenCL BITCOS GEMM on the s8 x s2 DPAS (activations quantized upfront) driver.
#   make CXX=g++ && ./build/bitcos_i8_dpas_ocl --m 1024 --k 17408 --n 5120 --z 0.40
ONEAPI ?= /swtools/intel/2026.0
CXX      ?= icpx
CXXFLAGS  = -std=c++20 -O3 -fopenmp -I$(ONEAPI)/include -I../common
LDFLAGS   = -L$(ONEAPI)/lib -lOpenCL -fopenmp

BUILD  = build
TARGET = $(BUILD)/bitcos_i8_dpas_ocl

all: $(TARGET) $(BUILD)/bitcos_i8_dpas.cl $(BUILD)/int2_int8_dpas.cl $(BUILD)/epilogue.clh $(BUILD)/bitcos_decode8.clh

$(TARGET): main.cpp ../common/bitcos.hpp ../common/dt16.hpp ../common/epilogue.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

# the kernel includes the dense int2 x int8 source (quant_a, load_sa, tile defaults) and its epilogue header
$(BUILD)/bitcos_i8_dpas.cl: bitcos_i8_dpas.cl | $(BUILD)
	cp $< $@

$(BUILD)/int2_int8_dpas.cl: ../int2_via_int2_x_int8_dpas/int2_int8_dpas.cl | $(BUILD)
	cp $< $@

$(BUILD)/%.clh: ../common/%.clh | $(BUILD)
	cp $< $@

$(BUILD):
	mkdir -p $@

clean:
	rm -rf $(BUILD)

.PHONY: all clean
