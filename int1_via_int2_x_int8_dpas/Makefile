# OpenCL binary (1-bit) x int8 DPAS GEMM / GEMV driver (int1_int8_dpas.cl).
#   make CXX=g++ && ./build/int1_int8_dpas_ocl --m 1024 --n 17408 --k 5120 --qmode 0
# The MoE gate/up kernel (int1_i8_moe.cl) runs from ../fp8s_moe (--gu-i8).
ONEAPI ?= /swtools/intel/2026.0
CXX      ?= icpx
CXXFLAGS  = -std=c++20 -O3 -fopenmp -I$(ONEAPI)/include -I../common
LDFLAGS   = -L$(ONEAPI)/lib -lOpenCL -fopenmp

BUILD  = build
TARGET = $(BUILD)/int1_int8_dpas_ocl
# the driver loads the kernel source (and its includes) from next to the binary
KSRC = int1_int8_dpas.cl int1_i2.clh ../int2_via_int2_x_int8_dpas/int2_int8_dpas.cl ../common/epilogue.clh \
       ../common/e4m3.clh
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
