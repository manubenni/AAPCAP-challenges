# Build:   make            (tests + benchmark)
# Test:    make test
# Bench:   make bench      (writes results/benchmark.json)
#
# BENCHMARK_DIR is where Google Benchmark is installed
# (contains include/benchmark/ and lib/libbenchmark.a).

CXX           ?= g++
CXXFLAGS      ?= -O2 -std=c++17 -Wall -Wextra -Wpedantic
BENCHMARK_DIR ?= /usr/local

INC  = -Iinclude
SRC  = src/select.cpp

all: build/test_select build/bench_select

build:
	mkdir -p build

build/test_select: tests/test_select.cpp $(SRC) include/select.hpp | build
	$(CXX) $(CXXFLAGS) $(INC) -fsanitize=address,undefined -g $< $(SRC) -o $@

build/bench_select: bench/bench_select.cpp $(SRC) include/select.hpp | build
	$(CXX) $(CXXFLAGS) $(INC) -isystem $(BENCHMARK_DIR)/include $< $(SRC) \
	    -L$(BENCHMARK_DIR)/lib -lbenchmark -lpthread -o $@

test: build/test_select
	./build/test_select

bench: build/bench_select
	mkdir -p results
	./build/bench_select --benchmark_repetitions=3 \
	    --benchmark_report_aggregates_only=true \
	    --benchmark_out=results/benchmark.json --benchmark_out_format=json

plot:
	python3 ../scripts/plot_challenge2.py results/benchmark.json results/

clean:
	rm -rf build

.PHONY: all test bench plot clean
