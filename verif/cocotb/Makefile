SIM ?= verilator
TOPLEVEL_LANG ?= verilog

PWD := $(shell pwd)
RTL_DIR := $(PWD)/../../rtl/npu

VERILOG_SOURCES += $(RTL_DIR)/systolic_pe.sv
VERILOG_SOURCES += $(RTL_DIR)/systolic_array.sv
VERILOG_SOURCES += $(RTL_DIR)/npu_gemm_core.sv

TOPLEVEL = npu_gemm_core
MODULE = test_npu_gemm_core

# Array dimension parameters (override via e.g. make ROWS=8 COLS=8)
ROWS ?= 4
COLS ?= 4

EXTRA_ARGS += -Wall -Wno-DECLFILENAME -Wno-WIDTHEXPAND
EXTRA_ARGS += -GROWS=$(ROWS) -GCOLS=$(COLS)

include $(shell cocotb-config --makefiles)/Makefile.sim
