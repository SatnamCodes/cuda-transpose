NVCC  := nvcc
ARCH  := sm_89            # RTX 4060 Laptop (Ada)
FLAGS := -O3 -std=c++17 -arch=$(ARCH) -lineinfo -Iinclude
SRCS  := $(wildcard src/*.cu)
BINS  := $(patsubst src/%.cu,build/%,$(SRCS))

all: $(BINS)
build/%: src/%.cu
	@mkdir -p build
	$(NVCC) $(FLAGS) $< -o $@
clean:
	rm -rf build
