# OpenCL int2 x E4M3-scale GEMV (Xe3: native hf8 -> hf convert) and prefill GEMM driver.
#   make CXX=g++ && ./build/int2_fp8s_upcvt_ocl --m 1 --k 17408 --n 5120
#                   ./build/int2_fp8s_upcvt_ocl --m 1024 --k 17408 --n 5120 --mt-m 32 --wg-m 4 --wg-n 4
ONEAPI ?= /swtools/intel/2026.0
CXX      ?= icpx
CXXFLAGS  = -std=c++20 -O3 -fopenmp -I$(ONEAPI)/include -I../common
LDFLAGS   = -L$(ONEAPI)/lib -lOpenCL -fopenmp

BUILD  = build
TARGET = $(BUILD)/int2_fp8s_upcvt_ocl

all: $(TARGET) $(BUILD)/int2_fp8s_upcvt.cl $(BUILD)/epilogue.clh $(BUILD)/e4m3.clh

$(TARGET): main.cpp ../common/dt16.hpp ../common/epilogue.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

# the driver loads the kernel source (and its include) from next to the binary
$(BUILD)/int2_fp8s_upcvt.cl: int2_fp8s_upcvt.cl | $(BUILD)
	cp $< $@

$(BUILD)/%.clh: ../common/%.clh | $(BUILD)
	cp $< $@

$(BUILD):
	mkdir -p $@

clean:
	rm -rf $(BUILD)

.PHONY: all clean
