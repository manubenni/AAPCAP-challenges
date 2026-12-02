# Build: make            (ARCH=sm_75 targets the Tesla T4 used on Colab)
# Run:   make run        (writes results/t4_output.txt)

NVCC  ?= nvcc
ARCH  ?= sm_75
FLAGS ?= -O3 -std=c++17 -lineinfo

matvec: matvec.cu
	$(NVCC) $(FLAGS) -arch=$(ARCH) $< -o $@

run: matvec
	mkdir -p results
	./matvec 16384 20 | tee results/t4_output.txt

clean:
	rm -f matvec

.PHONY: run clean
