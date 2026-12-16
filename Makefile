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

# Accelerate / BNNS 是 macOS 自带框架，无需安装。
ACCEL_LDFLAGS := -framework Accelerate

# 可选 Python 环境：torch 用系统 python3；TVM 用独立虚拟环境（见 README）
PYTHON     ?= python3
TVM_PYTHON ?= .venv-tvm/bin/python

BIN     := bin
NEON    := $(BIN)/attn_neon
OPENCL  := $(BIN)/attn_opencl
ACCEL   := $(BIN)/attn_accelerate
BNNS    := $(BIN)/attn_bnns

.PHONY: all run run-neon run-opencl run-mlx run-accelerate run-bnns run-torch run-tvm tune-tvm tvm-env \
        web check check-c check-mlx check-extra clean

all: $(NEON) $(OPENCL) $(ACCEL) $(BNNS)

$(BIN):
	mkdir -p $(BIN)

$(NEON): neon/attn_neon.c | $(BIN)
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

$(OPENCL): opencl/attn_opencl.c | $(BIN)
	$(CC) $(CFLAGS) $(OPENCL_CFLAGS) $< -o $@ $(LDFLAGS) $(OPENCL_LDFLAGS)

$(ACCEL): accelerate/attn_accelerate.c | $(BIN)
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS) $(ACCEL_LDFLAGS)

$(BNNS): accelerate/attn_bnns.c | $(BIN)
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS) $(ACCEL_LDFLAGS)

run: run-neon

run-neon: $(NEON)
	$(NEON)

run-opencl: $(OPENCL)
	$(OPENCL)

run-mlx:
	python3 mlx/attn_demo.py

run-accelerate: $(ACCEL)
	$(ACCEL)
	VECLIB_MAXIMUM_THREADS=1 $(ACCEL)

run-bnns: $(BNNS)
	$(BNNS)

run-torch:
	$(PYTHON) pytorch/attn_torch.py

run-tvm:
	$(TVM_PYTHON) tvm/attn_tvm.py --target all

# 创建 TVM 虚拟环境（需要 uv）。apache-tvm-ffi 必须固定为 0.1.14.post1，更新的版本会让 MetaSchedule 序列化失败
tvm-env:
	uv venv -p 3.12 .venv-tvm
	uv pip install -p $(TVM_PYTHON) apache-tvm numpy "apache-tvm-ffi==0.1.14.post1" psutil xgboost cloudpickle

# MetaSchedule 自动调优（耗时较长），结果存入 tvm/tuning_db/，之后 run-tvm 直接复用
tune-tvm:
	$(TVM_PYTHON) tvm/attn_tvm.py --target all --tune

# 打开静态页面（macOS 用 open；Linux 用 xdg-open）
web:
	open web/index.html

# 正确性回归：任一后端误差超限（退出码非 0）则 make 失败
# MLX 需要 `pip install mlx`；没装时可用 `make check-c` 只跑 C 后端。
check: check-c check-mlx

check-c: $(NEON) $(OPENCL) $(ACCEL) $(BNNS)
	$(NEON)
	$(ACCEL)
	$(BNNS)
	$(OPENCL) 1024 64 0
	$(OPENCL) 1024 64 1
	$(OPENCL) 512  64 1
	$(OPENCL) 256 128 1
	$(OPENCL) 1000  63 1

check-mlx:
	python3 mlx/attn_demo.py

# 依赖可选环境的后端（torch MPS、TVM），不进默认 check
check-extra: run-torch run-tvm

clean:
	rm -rf $(BIN)
