.PHONY: all model sim clean help

help:
	@echo "OmniCore-AI Build & Simulation Targets:"
	@echo "  make model   - Run Roofline & LLM Prefill/Decode architectural analyzer"
	@echo "  make sim     - Run Verilator + Cocotb simulation on Phase 0 NPU Systolic Core & generate Perfetto trace"
	@echo "  make clean   - Clean all simulation and build artifacts"

all: model sim

model:
	python3 model/roofline_llm.py

sim:
	$(MAKE) -C verif/cocotb

clean:
	$(MAKE) -C verif/cocotb clean
	rm -rf verif/traces/*.json __pycache__ model/__pycache__
