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
		compute-sanitizer --print-limit 5 ./$(BIN) $(ARGS)
# 	compute-sanitizer --print-limit 5 --tool initcheck ./$(BIN) $(ARGS)


#   make run ARGS="-k v3 v4 --M 1024 --N 1024 --K 1024". No -k runs all kernels. See ./build/bin/a3 --help
ARGS       ?=

run: build
	./$(BIN) $(ARGS)

# Nsight Systems
# open with nsys-ui <generated-file>
# need to pre-pend sudo
nsys: build
	mkdir -p $(PROF_DIR)
	$(NSYS) profile --trace=cuda,nvtx --force-overwrite=true \
			-o $(PROF_DIR)/a3 ./$(BIN) $(ARGS)

# Nsight Compute
# need to pre-pend sudo
ncu: build
	mkdir -p $(PROF_DIR)
	$(NCU) --set full --import-source yes -f \
		-o $(PROF_DIR)/a3 ./$(BIN) $(ARGS)

clean:
	rm -rf $(BUILD_DIR)

.PHONY: all build sanitize run nsys ncu clean
