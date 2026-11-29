CXX       ?= g++
CXXFLAGS  ?= -O3 -std=c++17 -Wall -Wextra
NVCC      ?= nvcc
NVCCFLAGS ?= -O3 -std=c++17
CUDA_ARCH ?=

BIN        := bin
COMMON_SRC := src/dataset.cpp src/encode.cpp src/eval.cpp src/fnn_common.cpp src/runner.cpp src/util.cpp
FNN_CHECKS := tests/fnn_checks.cpp tests/fnn_math.cpp tests/fnn_training.cpp
GPU_SRC    := src/fnn_gpu.cpp src/fnn_gpu_batch.cu
GPU_EMU_SRC := src/fnn_gpu.cpp src/fnn_gpu_batch_emu.cpp
GPU_CHECKS := tests/fnn_cuda_checks.cpp src/fnn_cpu.cpp
HEADERS    := $(wildcard include/*.h)
ARCH_FLAG  := $(if $(strip $(CUDA_ARCH)),-arch=$(CUDA_ARCH))

ifeq ($(OS),Windows_NT)
  EXE := .exe
  MKDIR := mkdir
  LDFLAGS ?= -static
else
  MKDIR := mkdir -p
endif

.PHONY: all test gpu test-gpu test-gpu-emu
all: $(BIN)/dataset_info$(EXE) $(BIN)/fnn_cpu$(EXE)

test: $(BIN)/test_data_pipeline$(EXE) $(BIN)/test_fnn_cpu$(EXE)
	$(BIN)/test_data_pipeline$(EXE) data/examples/encoder.csv
	$(BIN)/test_fnn_cpu$(EXE) data/examples/xor.csv

gpu: $(BIN)/fnn_gpu$(EXE) $(BIN)/fnn_sweep$(EXE)

test-gpu: $(BIN)/test_fnn_gpu$(EXE)
	$(BIN)/test_fnn_gpu$(EXE)

test-gpu-emu: $(BIN)/test_fnn_gpu_emu$(EXE)
	$(BIN)/test_fnn_gpu_emu$(EXE)

$(BIN):
	$(MKDIR) $(BIN)

$(BIN)/dataset_info$(EXE): src/dataset_info.cpp $(COMMON_SRC) $(HEADERS) | $(BIN)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -Iinclude $< $(COMMON_SRC) $(LDFLAGS) -o $@

$(BIN)/fnn_cpu$(EXE): src/fnn_main.cpp src/fnn_cpu.cpp $(COMMON_SRC) $(HEADERS) | $(BIN)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -Iinclude $< src/fnn_cpu.cpp $(COMMON_SRC) $(LDFLAGS) -o $@

$(BIN)/test_data_pipeline$(EXE): tests/data_pipeline.cpp $(COMMON_SRC) $(HEADERS) | $(BIN)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -Iinclude $< $(COMMON_SRC) $(LDFLAGS) -o $@

$(BIN)/test_fnn_cpu$(EXE): $(FNN_CHECKS) src/fnn_cpu.cpp $(COMMON_SRC) $(HEADERS) tests/validation_output.h | $(BIN)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -Iinclude $(FNN_CHECKS) src/fnn_cpu.cpp $(COMMON_SRC) $(LDFLAGS) -o $@

$(BIN)/fnn_gpu$(EXE): src/fnn_main.cpp $(GPU_SRC) $(COMMON_SRC) $(HEADERS) | $(BIN)
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) $(ARCH_FLAG) --cudart=shared -Iinclude -DFNN_USE_CUDA $< $(GPU_SRC) $(COMMON_SRC) -lcublas -o $@

$(BIN)/fnn_sweep$(EXE): src/fnn_sweep.cpp $(GPU_SRC) $(COMMON_SRC) $(HEADERS) | $(BIN)
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) $(ARCH_FLAG) --cudart=shared -Iinclude $< $(GPU_SRC) $(COMMON_SRC) -lcublas -o $@

$(BIN)/test_fnn_gpu$(EXE): $(GPU_CHECKS) $(GPU_SRC) $(COMMON_SRC) $(HEADERS) tests/validation_output.h | $(BIN)
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) $(ARCH_FLAG) --cudart=shared -Iinclude -DFNN_NATIVE_CUDA_TEST $(GPU_CHECKS) $(GPU_SRC) $(COMMON_SRC) -lcublas -o $@

$(BIN)/test_fnn_gpu_emu$(EXE): $(GPU_CHECKS) $(GPU_EMU_SRC) src/fnn_gpu_batch.cu $(COMMON_SRC) $(HEADERS) tests/validation_output.h | $(BIN)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -Iinclude $(GPU_CHECKS) $(GPU_EMU_SRC) $(COMMON_SRC) $(LDFLAGS) -o $@
