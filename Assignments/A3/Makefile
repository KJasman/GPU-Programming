BUILD_DIR  ?= build
BIN        := $(BUILD_DIR)/bin/a3
# for enabling/disabling nsight and ncu profiling
NSYS       ?= nsys
NCU        ?= ncu
PROF_DIR   ?= $(BUILD_DIR)/prof

all: build

# Configure once per build directory, then we can build multiple targets in parallel.
$(BUILD_DIR)/CMakeCache.txt:
	cmake -S . -B $(BUILD_DIR)

build: $(BUILD_DIR)/CMakeCache.txt
	cmake --build $(BUILD_DIR) --target a3 --parallel

# enable --tool racecheck, synccheck, initcheck
sanitize: build
	compute-sanitizer --print-limit 5 ./$(BIN) 
# 	compute-sanitizer --print-limit 5 --tool initcheck ./$(BIN) 


#   make run ARGS="--kernel naive". Use to specify what kernel to run. If not specified, run all.
ARGS       ?=

run: build
	./$(BIN) $(ARGS)

# Nsight Systems
# open with nsys-ui <generated-file>
# need to pre-pend sudo
nsys: build
	mkdir -p $(PROF_DIR)
	$(NSYS) profile --trace=cuda,nvtx --force-overwrite=true \
		-o $(PROF_DIR)/a3 ./$(BIN)

# Nsight Compute
# need to pre-pend sudo
ncu: build
	mkdir -p $(PROF_DIR)
	$(NCU) --set full --import-source yes -f \
		-o $(PROF_DIR)/a3 ./$(BIN)

clean:
	rm -rf $(BUILD_DIR)

.PHONY: all build sanitize run nsys ncu clean
