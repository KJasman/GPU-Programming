BUILD_DIR  ?= build
BIN        := $(BUILD_DIR)/bin/a1
# for enabling/disabling nsight and ncu profiling
NSYS       ?= nsys
NCU        ?= ncu
PROF_DIR   ?= $(BUILD_DIR)/prof

all: build

# Configure once per build directyory, then we can build multiple targets in parallel.
$(BUILD_DIR)/CMakeCache.txt:
	cmake -S . -B $(BUILD_DIR) 

build: $(BUILD_DIR)/CMakeCache.txt
	cmake --build $(BUILD_DIR) --target a1 --parallel

# Nsight Systems
# open with nsys-ui <generated-file>
# need to pre-pend sudo 
nsys-gpu nsys-radix: nsys-%: build
	mkdir -p $(PROF_DIR)
	$(NSYS) profile --trace=cuda,nvtx --force-overwrite=true \
		-o $(PROF_DIR)/$* ./$(BIN) $(subst radix,radix,$*)

# Nsight Compute for both GPU and Radix programs
# need to pre-pend sudo 
ncu-gpu ncu-radix: ncu-%: build
	mkdir -p $(PROF_DIR)
	$(NCU) --set full --import-source yes -f \
		-o $(PROF_DIR)/$* ./$(BIN) $*

run: 
	./$(BIN)

run-cpu: 
	./$(BIN) cpu

run-gpu: 
	./$(BIN) gpu

run-radix: 
	./$(BIN) radix

run-test:
	./$(BIN) gpu cpu 
	diff 'C:\000AA1UVic\Semester 5B Fall 2026\CSC 485\GPU-Programming\Assignments\A1\out'/GPUoutput.txt 'C:\000AA1UVic\Semester 5B Fall 2026\CSC 485\GPU-Programming\Assignments\A1\out'/CPUoutput.txt


clean:
	rm -rf $(BUILD_DIR) 

.PHONY: all build run run-cpu run-gpu run-radix nsys-gpu nsys-radix ncu-gpu ncu-radix clean
