CC      ?= gcc
MPICC   ?= mpicc
PYTHON  ?= python3

# Keep standard, include path, and POSIX clock features out of CFLAGS so
# command-line overrides like `make all CFLAGS="-O2 -fopenmp -Wall -Wextra -Werror"` work cleanly.
BASE_CPPFLAGS := -Isrc -D_POSIX_C_SOURCE=200809L -std=c11
CFLAGS        ?= -O3 -march=native -fopenmp -Wall -Wextra
# seq/MPI drop -fopenmp but keep `omp simd` loops vectorised like kmeans_omp.c (fair T_seq baseline)
SIMD_FLAGS    := -fopenmp-simd
LDFLAGS       ?= -lm

ifeq ($(OS),Windows_NT)
	EXE := .exe
else
	EXE :=
endif

BIN_DIR   := bin
BUILD_DIR := build

COMMON_SRCS := $(wildcard src/common/*.c)
COMMON_OBJS := $(patsubst src/common/%.c,$(BUILD_DIR)/common_%.o,$(COMMON_SRCS))

DOT_TARGETS :=
ifneq ($(wildcard src/dot/dot_seq.c),)
	DOT_TARGETS += $(BIN_DIR)/dot_seq$(EXE)
endif
ifneq ($(wildcard src/dot/dot_omp.c),)
	DOT_TARGETS += $(BIN_DIR)/dot_omp$(EXE)
endif
ifneq ($(wildcard src/dot/dot_mpi.c),)
	DOT_TARGETS += $(BIN_DIR)/dot_mpi$(EXE)
endif

KMEANS_TARGETS :=
ifneq ($(COMMON_SRCS),)
	ifneq ($(wildcard src/kmeans_seq.c),)
		KMEANS_TARGETS += $(BIN_DIR)/kmeans_seq$(EXE)
	endif
	ifneq ($(wildcard src/kmeans_omp.c),)
		KMEANS_TARGETS += $(BIN_DIR)/kmeans_omp$(EXE)
	endif
	ifneq ($(wildcard src/kmeans_mpi.c),)
		KMEANS_TARGETS += $(BIN_DIR)/kmeans_mpi$(EXE)
	endif
endif

.PHONY: all dot dot-no-mpi kmeans debug tsan test env bench analyze plot clean

all: dot kmeans
	@if [ -z "$(DOT_TARGETS)$(KMEANS_TARGETS)" ]; then \
		echo "Header-only scaffold ready; no .c targets present yet."; \
	fi

dot: $(DOT_TARGETS)

dot-no-mpi: $(filter-out %dot_mpi$(EXE),$(DOT_TARGETS))

kmeans: $(KMEANS_TARGETS)

$(BIN_DIR) $(BUILD_DIR):
	mkdir -p $@

$(BUILD_DIR)/common_%.o: src/common/%.c src/common/*.h | $(BUILD_DIR)
	$(CC) $(BASE_CPPFLAGS) $(CFLAGS) -c $< -o $@

$(BIN_DIR)/dot_seq$(EXE): src/dot/dot_seq.c | $(BIN_DIR)
	$(CC) $(BASE_CPPFLAGS) $(filter-out -fopenmp,$(CFLAGS)) $< -o $@ $(LDFLAGS)

$(BIN_DIR)/dot_omp$(EXE): src/dot/dot_omp.c | $(BIN_DIR)
	$(CC) $(BASE_CPPFLAGS) $(CFLAGS) $< -o $@ $(LDFLAGS)

$(BIN_DIR)/dot_mpi$(EXE): src/dot/dot_mpi.c | $(BIN_DIR)
	$(MPICC) $(BASE_CPPFLAGS) $(filter-out -fopenmp,$(CFLAGS)) $< -o $@ $(LDFLAGS)

$(BIN_DIR)/kmeans_seq$(EXE): src/kmeans_seq.c $(COMMON_OBJS) | $(BIN_DIR)
	$(CC) $(BASE_CPPFLAGS) $(filter-out -fopenmp,$(CFLAGS)) $(SIMD_FLAGS) $^ -o $@ $(LDFLAGS)

$(BIN_DIR)/kmeans_omp$(EXE): src/kmeans_omp.c $(COMMON_OBJS) | $(BIN_DIR)
	$(CC) $(BASE_CPPFLAGS) $(CFLAGS) $^ -o $@ $(LDFLAGS)

$(BIN_DIR)/kmeans_mpi$(EXE): src/kmeans_mpi.c $(COMMON_OBJS) | $(BIN_DIR)
	$(MPICC) $(BASE_CPPFLAGS) $(filter-out -fopenmp,$(CFLAGS)) $(SIMD_FLAGS) $^ -o $@ $(LDFLAGS)

debug:
	$(MAKE) all CFLAGS="-O0 -g -fopenmp -Wall -Wextra -fsanitize=address,undefined -fno-omit-frame-pointer"

tsan:
	@if [ -f src/dot/dot_omp.c ]; then \
		mkdir -p $(BIN_DIR); \
		$(CC) $(BASE_CPPFLAGS) -O1 -g -fopenmp -Wall -Wextra -fsanitize=thread src/dot/dot_omp.c -o $(BIN_DIR)/dot_omp_tsan$(EXE) $(LDFLAGS); \
	fi
	@if [ -f src/kmeans_omp.c ] && [ -n "$(COMMON_SRCS)" ]; then \
		mkdir -p $(BIN_DIR); \
		$(CC) $(BASE_CPPFLAGS) -O1 -g -fopenmp -Wall -Wextra -fsanitize=thread src/kmeans_omp.c $(COMMON_SRCS) -o $(BIN_DIR)/kmeans_omp_tsan$(EXE) $(LDFLAGS); \
	fi

test:
	$(PYTHON) tests/run_tests.py --verbose

# Machine that runs the experiments: may-M (main, default) or may-L. Example: make bench MAY=may-L
MAY ?= may-M
RES := results/$(MAY)

env:
	bash scripts/env_info.sh $(RES)/env.json

bench:
	for f in scripts/configs/$(MAY)/*.yaml; do $(PYTHON) scripts/run_bench.py --config $$f --allow-oversubscribe || exit 1; done

analyze:
	$(PYTHON) scripts/analyze.py --input $(RES)/raw --out $(RES)/summary.csv --a1-out $(RES)/a1_summary.csv

plot:
	$(PYTHON) scripts/plot.py --summary $(RES)/summary.csv --a1-summary $(RES)/a1_summary.csv --env $(RES)/env.json --out-dir $(RES)/figures

clean:
	rm -rf $(BUILD_DIR) $(BIN_DIR) *.o *.exe
