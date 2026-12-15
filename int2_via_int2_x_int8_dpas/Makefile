# OpenCL int2 x int8 DPAS GEMM driver.
#   source /swtools/intel/2026.0/oneapi-vars.sh --force   (icpx + CL headers/loader)
#   make && ./build/int2_int8_dpas_ocl --m 1 --n 17408 --k 5120
ONEAPI ?= /swtools/intel/2026.0
CXX      ?= icpx
CXXFLAGS  = -std=c++20 -O3 -fopenmp -I$(ONEAPI)/include -I../common
LDFLAGS   = -L$(ONEAPI)/lib -lOpenCL -fopenmp

BUILD  = build
TARGET = $(BUILD)/int2_int8_dpas_ocl

all: $(TARGET) $(BUILD)/int2_int8_dpas.cl $(BUILD)/epilogue.clh $(BUILD)/e4m3.clh

compare_27b: $(BUILD)/compare_27b $(BUILD)/int2_int8_dpas.cl $(BUILD)/epilogue.clh $(BUILD)/e4m3.clh

compare_l0: $(BUILD)/compare_l0 $(BUILD)/int2_int8_dpas.cl $(BUILD)/epilogue.clh $(BUILD)/e4m3.clh

$(BUILD)/compare_l0: main.cpp level_zero.hpp ../common/dt16.hpp ../common/epilogue.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -DTERNOCL_LEVEL_ZERO $< -o $@ $(LDFLAGS) -lze_loader

$(BUILD)/compare_27b: main.cpp ../common/dt16.hpp ../common/epilogue.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -DTERNOCL_ONEDNN $< -o $@ $(LDFLAGS) -ldnnl

$(TARGET): main.cpp ../common/dt16.hpp ../common/epilogue.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

# the driver loads the kernel source (and its include) from next to the binary
$(BUILD)/int2_int8_dpas.cl: int2_int8_dpas.cl | $(BUILD)
	cp $< $@

$(BUILD)/%.clh: ../common/%.clh | $(BUILD)
	cp $< $@

$(BUILD):
	mkdir -p $@

clean:
	rm -rf $(BUILD)

.PHONY: all clean compare_27b compare_l0
