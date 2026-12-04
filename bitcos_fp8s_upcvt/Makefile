# OpenCL BITCOS x E4M3-scale GEMV / GEMM driver (Xe3: native hf8 -> hf convert).
#   make CXX=g++ && ./build/bitcos_fp8s_upcvt_ocl --m 1 --k 16384 --n 32768 --z 0.40
ONEAPI ?= /swtools/intel/2026.0
CXX      ?= icpx
CXXFLAGS  = -std=c++20 -O3 -fopenmp -I$(ONEAPI)/include -I../common
LDFLAGS   = -L$(ONEAPI)/lib -lOpenCL -fopenmp

BUILD  = build
TARGET = $(BUILD)/bitcos_fp8s_upcvt_ocl

all: $(TARGET) $(BUILD)/bitcos_fp8s_upcvt.cl $(BUILD)/epilogue.clh $(BUILD)/e4m3.clh

$(TARGET): main.cpp ../common/bitcos.hpp ../common/dt16.hpp ../common/epilogue.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

# the driver loads the kernel source (and its include) from next to the binary
$(BUILD)/bitcos_fp8s_upcvt.cl: bitcos_fp8s_upcvt.cl | $(BUILD)
	cp $< $@

$(BUILD)/%.clh: ../common/%.clh | $(BUILD)
	cp $< $@

$(BUILD):
	mkdir -p $@

clean:
	rm -rf $(BUILD)

.PHONY: all clean
