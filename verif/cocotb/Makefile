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

ifeq ($(SIM),verilator)
    COMPILE_ARGS += -Wall -Wno-DECLFILENAME -Wno-WIDTHEXPAND
    COMPILE_ARGS += -GROWS=$(ROWS) -GCOLS=$(COLS)
else ifeq ($(SIM),icarus)
    COMPILE_ARGS += -Pnpu_gemm_core.ROWS=$(ROWS) -Pnpu_gemm_core.COLS=$(COLS)
endif

include $(shell cocotb-config --makefiles)/Makefile.sim
