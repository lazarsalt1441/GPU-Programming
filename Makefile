NVCC ?= nvcc
ARCH ?= sm_70
NVFLAGS ?= -O3 -std=c++17 -arch=$(ARCH)
BUILD := build

.PHONY: all clean
all: $(BUILD)/pipeline $(BUILD)/matrix $(BUILD)/sssp $(BUILD)/wildfire

$(BUILD):
	mkdir -p $@

$(BUILD)/pipeline: 01-image-preprocessing/pipeline.cu | $(BUILD)
	$(NVCC) $(NVFLAGS) $< -o $@

$(BUILD)/matrix: 02-matrix-computation/matrix.cu | $(BUILD)
	$(NVCC) $(NVFLAGS) $< -o $@

$(BUILD)/sssp: 03-delta-stepping/sssp.cu | $(BUILD)
	$(NVCC) $(NVFLAGS) $< -o $@

$(BUILD)/wildfire: 04-wildfire/wildfire.cu 04-wildfire/demo.cu 04-wildfire/wildfire.h | $(BUILD)
	$(NVCC) $(NVFLAGS) 04-wildfire/wildfire.cu 04-wildfire/demo.cu -o $@

clean:
	rm -rf $(BUILD)
