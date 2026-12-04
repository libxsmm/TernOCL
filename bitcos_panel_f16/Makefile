# OpenCL BITCOS GEMM as L3-resident int2 panels + fp16/bf16 DPAS driver.
#   make CXX=g++ && ./build/bitcos_panel_f16_ocl --m 1024 --k 17408 --n 5120 --z 0.40
ONEAPI ?= /swtools/intel/2026.0
CXX      ?= icpx
CXXFLAGS  = -std=c++20 -O3 -fopenmp -I$(ONEAPI)/include -I../common
LDFLAGS   = -L$(ONEAPI)/lib -lOpenCL -fopenmp

BUILD  = build
TARGET = $(BUILD)/bitcos_panel_f16_ocl

all: $(TARGET) $(BUILD)/bitcos_panel_f16.cl $(BUILD)/int2_fp16_upcvt.cl $(BUILD)/epilogue.clh $(BUILD)/bitcos_decode8.clh \
     $(BUILD)/e4m3.clh

$(TARGET): main.cpp ../common/bitcos.hpp ../common/dt16.hpp ../common/epilogue.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

# the kernel includes the int2 x fp16 upconvert GEMM source (dq_word, tile macros) and the shared headers
$(BUILD)/bitcos_panel_f16.cl: bitcos_panel_f16.cl | $(BUILD)
	cp $< $@

$(BUILD)/int2_fp16_upcvt.cl: ../int2_fp16_upcvt/int2_fp16_upcvt.cl | $(BUILD)
	cp $< $@

$(BUILD)/%.clh: ../common/%.clh | $(BUILD)
	cp $< $@

$(BUILD):
	mkdir -p $@

clean:
	rm -rf $(BUILD)

.PHONY: all clean
