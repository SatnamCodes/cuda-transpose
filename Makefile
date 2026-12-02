NVCC  := nvcc
# RTX 4060 Laptop (Ada)
ARCH  := sm_89
FLAGS := -O3 -std=c++17 -arch=$(ARCH) -lineinfo -Iinclude
SRCS  := $(wildcard src/*.cu)
BINS  := $(patsubst src/%.cu,build/%,$(SRCS))

all: $(BINS)
build/%: src/%.cu
	@mkdir -p build
	$(NVCC) $(FLAGS) $< -o $@ -lcublas
clean:
	rm -rf build
