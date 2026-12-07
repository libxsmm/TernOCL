# OpenCL 5-bit (Q5_0 numbers) x fp16 GEMV / GEMM driver.
#   make CXX=g++ && ./build/q5_fp16_upcvt_ocl --m 1 --k 4096 --n 154880 --out-f32
ONEAPI ?= /swtools/intel/2026.0
CXX      ?= icpx
CXXFLAGS  = -std=c++20 -O3 -fopenmp -I$(ONEAPI)/include -I../common
LDFLAGS   = -L$(ONEAPI)/lib -lOpenCL -fopenmp

BUILD  = build
TARGET = $(BUILD)/q5_fp16_upcvt_ocl
# the driver loads the kernel source (and its includes) from next to the binary
KSRC = q5_fp16_upcvt.cl ../common/epilogue.clh ../common/e4m3.clh
KDST = $(addprefix $(BUILD)/,$(notdir $(KSRC)))

all: $(TARGET) $(KDST)

$(TARGET): main.cpp ../common/dt16.hpp ../common/epilogue.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(KDST): $(KSRC) | $(BUILD)
	cp $(KSRC) $(BUILD)/

$(BUILD):
	mkdir -p $@

clean:
	rm -rf $(BUILD)

.PHONY: all clean
