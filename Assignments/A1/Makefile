BUILD_DIR  ?= build
BIN        := $(BUILD_DIR)/bin/a1

all: build

# Configure once per build directyory, then we can build multiple targets in parallel.
$(BUILD_DIR)/CMakeCache.txt:
	cmake -S . -B $(BUILD_DIR) 

build: $(BUILD_DIR)/CMakeCache.txt
	cmake --build $(BUILD_DIR) --target a1 --parallel

run: 
	./$(BIN)

run-cpu: 
	./$(BIN) cpu

run-gpu: 
	./$(BIN) gpu

run-radix: 
	./$(BIN) radix

clean:
	rm -rf $(BUILD_DIR) 

.PHONY: all build run run-cpu run-gpu clean
