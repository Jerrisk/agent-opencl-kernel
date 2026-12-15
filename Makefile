CC      := clang
# On ARM64 (Apple Silicon / Linux aarch64), NEON is enabled by default.
# -march=armv8.1-a enables vaddvq_f32 (horizontal vector reduction).
CFLAGS  := -O3 -march=armv8.1-a -Wall -Wextra
LDFLAGS := -lm

# OpenCL 在 macOS 上已弃用，但仍可通过 -framework OpenCL 链接。
# 本机 (Apple Silicon) OpenCL 暴露的是 GPU 设备（Apple M4 Pro, GPU）。
# Linux 上改为：OPENCL_LDFLAGS := -lOpenCL
OPENCL_LDFLAGS := -framework OpenCL
OPENCL_CFLAGS  := -Wno-deprecated-declarations

BIN     := bin
NEON    := $(BIN)/attn_neon
OPENCL  := $(BIN)/attn_opencl

.PHONY: all run run-neon run-opencl run-mlx web check check-c check-mlx clean

all: $(NEON) $(OPENCL)

$(BIN):
	mkdir -p $(BIN)

$(NEON): neon/attn_neon.c | $(BIN)
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

$(OPENCL): opencl/attn_opencl.c | $(BIN)
	$(CC) $(CFLAGS) $(OPENCL_CFLAGS) $< -o $@ $(LDFLAGS) $(OPENCL_LDFLAGS)

run: run-neon

run-neon: $(NEON)
	$(NEON)

run-opencl: $(OPENCL)
	$(OPENCL)

run-mlx:
	python3 mlx/attn_demo.py

# 打开静态页面（macOS 用 open；Linux 用 xdg-open）
web:
	open web/index.html

# 正确性回归：任一后端误差超限（退出码非 0）则 make 失败
# MLX 需要 `pip install mlx`；没装时可用 `make check-c` 只跑 C 后端。
check: check-c check-mlx

check-c: $(NEON) $(OPENCL)
	$(NEON)
	$(OPENCL) 1024 64 0
	$(OPENCL) 1024 64 1
	$(OPENCL) 512  64 1
	$(OPENCL) 256 128 1
	$(OPENCL) 1000  63 1

check-mlx:
	python3 mlx/attn_demo.py

clean:
	rm -rf $(BIN)
