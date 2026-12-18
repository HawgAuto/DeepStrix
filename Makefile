# DeepStrix — Pure libiree.so (ZERO HIP / ZERO ROCm runtime / ZERO XRT) Build System
# Targets AMD Strix Halo (gfx1151 RDNA 3.5 GPU + XDNA 2 AIE2P NPU)

HIPCC        ?= hipcc
BUNDLER      ?= /opt/rocm/lib/llvm/bin/clang-offload-bundler
CXX          ?= g++
PYTHON       ?= python3
LOOM_COMPILE ?= $(shell command -v loom-compile 2>/dev/null || echo $(HOME)/.local/bin/loom-compile)

# Point these to your IREE AMD HAL headers & libiree.so directory
IREE_INC_SRC   ?= $(HOME)/xdna-engine/hrx-headers/runtime/src
IREE_INC_BUILD ?= $(HOME)/xdna-engine/hrx-headers/build/runtime/src
IREE_LIB_DIR   ?= $(HOME)/xdna-engine/.venv/bin

BUILD       := build
GPU_ARCH    := gfx1151
XDNA_TARGET ?= amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11
GENCO_FLAGS := --genco --offload-arch=$(GPU_ARCH) -O3 -std=c++20 -Isrc
CXXFLAGS    := -O3 -std=c++20 -march=native -Wall -Wextra -Wno-unused-parameter \
               -DDSV41_NO_HIP -Isrc \
               -isystem $(IREE_INC_SRC) -isystem $(IREE_INC_BUILD)
LDFLAGS     := -L$(IREE_LIB_DIR) -Wl,-rpath,$(IREE_LIB_DIR) -liree -lpthread -lm

FULLBOX_SRCS := \
	src/main_fb.cpp \
	src/iree_fullbox.cpp \
	src/dsv41_kernels_iree.cpp \
	src/dsv41_weights_fb.cpp \
	src/dsv41_engine_fb.cpp \
	src/expert_cache.cpp \
	src/safetensors.cpp \
	src/engram.cpp \
	src/prefix_ring.cpp

HSACOS := $(BUILD)/fp8.hsaco $(BUILD)/ops.hsaco $(BUILD)/mxfp4.hsaco
XDNA_ROUTER := $(BUILD)/xdna/i8_dec8_2048x5120.xdna
XDNA_PREFILL_BFP16 := $(BUILD)/xdna/deepstrix_prefill_8col.xdna

.PHONY: all hsaco xdna xdna-all xdna-optional audit check-ldd clean

all: $(HSACOS) $(BUILD)/dsv41-fullbox $(BUILD)/dsv41-repack xdna-optional

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/xdna:
	mkdir -p $(BUILD)/xdna

$(BUILD)/fp8.hsaco: src/dsv41_kernels_fp8.hip | $(BUILD)
	TMPDIR=/tmp $(HIPCC) $(GENCO_FLAGS) $< -o $(BUILD)/fp8.co
	$(BUNDLER) -type=o -targets=hipv4-amdgcn-amd-amdhsa--$(GPU_ARCH) -input=$(BUILD)/fp8.co -output=$@ -unbundle

$(BUILD)/ops.hsaco: src/dsv41_kernels_ops.hip | $(BUILD)
	TMPDIR=/tmp $(HIPCC) $(GENCO_FLAGS) $< -o $(BUILD)/ops.co
	$(BUNDLER) -type=o -targets=hipv4-amdgcn-amd-amdhsa--$(GPU_ARCH) -input=$(BUILD)/ops.co -output=$@ -unbundle

$(BUILD)/mxfp4.hsaco: src/dsv41_kernels_mxfp4.hip | $(BUILD)
	TMPDIR=/tmp $(HIPCC) $(GENCO_FLAGS) $< -o $(BUILD)/mxfp4.co
	$(BUNDLER) -type=o -targets=hipv4-amdgcn-amd-amdhsa--$(GPU_ARCH) -input=$(BUILD)/mxfp4.co -output=$@ -unbundle

$(BUILD)/xdna/%.xdna: kernels/xdna/%.loom | $(BUILD)/xdna
	$(LOOM_COMPILE) --target=$(XDNA_TARGET) $< --output=$@

hsaco: $(HSACOS)

$(BUILD)/xdna/deepstrix_prefill_8col.xdna: tools/gen_bfp16_prefill_32t.py | $(BUILD)/xdna
	LOOM_COMPILE=$(LOOM_COMPILE) $(PYTHON) $< --bench all --out $(BUILD)/xdna/deepstrix_prefill_8col

xdna: $(XDNA_ROUTER) $(XDNA_PREFILL_BFP16)

xdna-all: $(XDNA_ROUTER) $(XDNA_PREFILL_BFP16)

xdna-optional:
	@if [ -x "$(LOOM_COMPILE)" ]; then \
		$(MAKE) --no-print-directory $(XDNA_ROUTER) $(XDNA_PREFILL_BFP16); \
	else \
		echo "WARNING: loom-compile not found ($(LOOM_COMPILE)); skipping XDNA 2 .xdna targets (run 'make xdna' once loom-compile is installed)."; \
	fi

$(BUILD)/dsv41-fullbox: $(FULLBOX_SRCS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(FULLBOX_SRCS) $(LDFLAGS) -o $@

$(BUILD)/dsv41-repack: src/safetensors.cpp tools/dsv41_repack.cpp | $(BUILD)
	$(CXX) -O3 -std=c++20 -march=native -Isrc $^ -o $@

audit: $(HSACOS)
	@for f in $(HSACOS); do \
		echo "=== ISA Audit: $$f ==="; \
		OUT=$$($(PYTHON) audit_isa.py $$f); \
		echo "$$OUT" | grep -E "AUDIT_SUMMARY|BAD_|FAIL" || true; \
		echo "$$OUT" | grep -q "w64=0 spills=0 priv=0 scratch_ops=0 v_div_ops=0" || { echo "ISA AUDIT FAILED on $$f"; exit 1; }; \
	done

check-ldd: $(BUILD)/dsv41-fullbox
	@ldd $(BUILD)/dsv41-fullbox | grep -Ei 'hip|hsa|rocm|xrt|amdxdna' && { echo "ERROR: forbidden runtime dependency found!"; exit 1; } || echo "OK: ZERO HIP/HSA/ROCm/XRT runtime dependencies!"

clean:
	rm -rf $(BUILD)/*.co $(BUILD)/*.hsaco $(BUILD)/xdna/*.xdna $(BUILD)/dsv41-fullbox $(BUILD)/dsv41-repack
