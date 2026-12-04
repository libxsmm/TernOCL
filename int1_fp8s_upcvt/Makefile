# OpenCL int1 x E4M3-scale GEMV / GEMM driver.
#   make CXX=g++ && ./build/int1_fp8s_upcvt_ocl --m 1 --n 17408 --k 5120
ONEAPI ?= /swtools/intel/2026.0
CXX      ?= icpx
CXXFLAGS  = -std=c++20 -O3 -fopenmp -I$(ONEAPI)/include -I../common
LDFLAGS   = -L$(ONEAPI)/lib -lOpenCL -fopenmp

BUILD  = build
TARGET = $(BUILD)/int1_fp8s_upcvt_ocl

all: $(TARGET) $(BUILD)/int1_fp8s_upcvt.cl $(BUILD)/epilogue.clh $(BUILD)/e4m3.clh

$(TARGET): main.cpp ../common/dt16.hpp ../common/epilogue.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

# the driver loads the kernel source (and its include) from next to the binary
$(BUILD)/int1_fp8s_upcvt.cl: int1_fp8s_upcvt.cl | $(BUILD)
	cp $< $@

$(BUILD)/%.clh: ../common/%.clh | $(BUILD)
	cp $< $@

$(BUILD):
	mkdir -p $@

clean:
	rm -rf $(BUILD)

.PHONY: all clean
