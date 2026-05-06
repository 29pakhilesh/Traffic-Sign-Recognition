.PHONY: help setup install train catalog run infer clean

# Convenience wrapper: allows running targets from inside backend/

help:
	@$(MAKE) -C .. help

setup:
	@$(MAKE) -C .. setup

install:
	@$(MAKE) -C .. install

train:
	@$(MAKE) -C .. train

catalog:
	@$(MAKE) -C .. catalog

run:
	@$(MAKE) -C .. run

detector-train:
	@$(MAKE) -C .. detector-train

infer:
	@$(MAKE) -C .. infer IMAGE="$(IMAGE)"

clean:
	@$(MAKE) -C .. clean

