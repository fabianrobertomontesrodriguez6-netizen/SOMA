CC ?= cc
CFLAGS ?= -std=c11 -O2 -Wall -Wextra -Werror
CPPFLAGS ?= -Isrc/runtime
# -l:soname porque en esta maquina falta el paquete -dev de sqlite3
# (solo la libreria runtime); con libsqlite3-dev bastaria -lsqlite3.
LDLIBS ?= -lm -l:libsqlite3.so.0

BUILD_DIR := build
SOMA_SIM := $(BUILD_DIR)/soma_sim
# Destino de `make install` (debe estar en el PATH del usuario).
PREFIX ?= $(HOME)/.local
TEST_NEURON := $(BUILD_DIR)/test_neuron
TEST_SYNAPSE := $(BUILD_DIR)/test_synapse
TEST_VM := $(BUILD_DIR)/test_vm
RT_SRC := src/runtime/neuron.c src/runtime/synapse.c src/runtime/sim.c src/runtime/vm.c src/runtime/lexicon.c
RT_HDR := src/runtime/neuron.h src/runtime/synapse.h src/runtime/sim.h src/runtime/vm.h src/runtime/lexicon.h

.PHONY: all test demo bench clean install uninstall

all: $(SOMA_SIM)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(SOMA_SIM): $(RT_SRC) src/runtime/main.c $(RT_HDR) | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(RT_SRC) src/runtime/main.c -o $@ $(LDLIBS)

$(TEST_NEURON): tests/test_neuron.c $(RT_SRC) $(RT_HDR) | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_neuron.c $(RT_SRC) -o $@ $(LDLIBS)

$(TEST_SYNAPSE): tests/test_synapse.c $(RT_SRC) $(RT_HDR) | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_synapse.c $(RT_SRC) -o $@ $(LDLIBS)

$(TEST_VM): tests/test_vm.c $(RT_SRC) $(RT_HDR) | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_vm.c $(RT_SRC) -o $@ $(LDLIBS)

test: $(SOMA_SIM) $(TEST_NEURON) $(TEST_SYNAPSE) $(TEST_VM)
	./$(TEST_NEURON)
	./$(TEST_SYNAPSE)
	./$(TEST_VM)
	bash tests/test_cli.sh
	python3 tests/test_frontend.py

demo: $(SOMA_SIM)
	./$(SOMA_SIM) lif --out run.csv
	./$(SOMA_SIM) izh --i-ext 10 --duration 200 --out run_izh.csv
	./$(SOMA_SIM) two --kind chemical --out run_two.csv
	./$(SOMA_SIM) two --kind basic --out run_two_basic.csv
	./$(SOMA_SIM) network --n 100 --duration 100 --p 0.1 --out run_network.csv

bench: $(SOMA_SIM)
	python3 benchmarks/bench_network.py
	python3 benchmarks/bench_compare.py
	python3 benchmarks/bench_tick.py

# Instala el lenguaje y el runtime como comandos del usuario:
#   soma      -> frontend (run/check/vmrun) apuntando a este repo
#   soma_sim  -> copia del runtime compilado (independiente del build)
install: $(SOMA_SIM)
	mkdir -p $(PREFIX)/bin
	printf '#!/bin/sh\nPYTHONPATH="%s/src" exec python3 -m soma "$$@"\n' '$(CURDIR)' > $(PREFIX)/bin/soma
	chmod +x $(PREFIX)/bin/soma
	install -m 755 $(SOMA_SIM) $(PREFIX)/bin/soma_sim
	@echo "instalado en $(PREFIX)/bin: soma y soma_sim"

uninstall:
	rm -f $(PREFIX)/bin/soma $(PREFIX)/bin/soma_sim
	@echo "desinstalado de $(PREFIX)/bin"

clean:
	rm -rf $(BUILD_DIR) run.csv run_izh.csv run_two.csv run_two_basic.csv run_network.csv
