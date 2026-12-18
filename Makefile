CC ?= cc
CFLAGS ?= -std=c11 -O2 -Wall -Wextra -Werror
CPPFLAGS ?= -Isrc/runtime
# -l:soname porque en esta maquina falta el paquete -dev de sqlite3
# (solo la libreria runtime); con libsqlite3-dev bastaria -lsqlite3.
LDLIBS ?= -lm -l:libsqlite3.so.0

# Voz dentro del runtime: whisper.cpp (submodulo third_party/whisper.cpp,
# compilado una vez en build-deps/ para que `make clean` no lo repita) y
# PulseAudio para microfono y altavoz; libespeak-ng (sin -dev: prototipos a
# mano en voz.c) para hablar. ggml es C++: se enlaza -lstdc++.
WHISPER_DIR := third_party/whisper.cpp
WHISPER_BUILD := build-deps/whisper
WHISPER_LIBS := $(WHISPER_BUILD)/src/libwhisper.a \
	$(WHISPER_BUILD)/ggml/src/libggml.a \
	$(WHISPER_BUILD)/ggml/src/libggml-cpu.a \
	$(WHISPER_BUILD)/ggml/src/libggml-base.a
# Carpeta de modelos compilada en el binario (el paquete .deb pone la suya).
MODELOS_DIR ?= $(CURDIR)/modelos
VOZ_CPPFLAGS := -isystem $(WHISPER_DIR)/include -isystem $(WHISPER_DIR)/ggml/include \
	-DSOMA_MODELOS_DIR='"$(MODELOS_DIR)"'
VOZ_LDLIBS := $(WHISPER_LIBS) -lstdc++ -lpulse-simple -lpulse -l:libespeak-ng.so.1 \
	-fopenmp -lpthread
ALL_LDLIBS = $(VOZ_LDLIBS) $(LDLIBS)
# Modelo de whisper que usa escuchar() (ver voz.h); `make modelos` lo baja.
WHISPER_MODEL := modelos/ggml-small-q5_1.bin
WHISPER_MODEL_URL := https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small-q5_1.bin
WHISPER_MODEL_SHA := ae85e4a935d7a567bd102fe55afc16bb595bdb618e11b2fc7591bc08120411bb

# Version de Soma: una sola fuente, el fichero VERSION.
SOMA_VERSION := $(shell cat VERSION)

BUILD_DIR ?= build
SOMA_SIM := $(BUILD_DIR)/soma_sim
# Destino de `make install` (debe estar en el PATH del usuario).
PREFIX ?= $(HOME)/.local
TEST_NEURON := $(BUILD_DIR)/test_neuron
TEST_SYNAPSE := $(BUILD_DIR)/test_synapse
TEST_VM := $(BUILD_DIR)/test_vm
RT_SRC := src/runtime/neuron.c src/runtime/synapse.c src/runtime/sim.c src/runtime/vm.c src/runtime/lexicon.c src/runtime/voz.c
RT_HDR := src/runtime/neuron.h src/runtime/synapse.h src/runtime/sim.h src/runtime/vm.h src/runtime/lexicon.h src/runtime/voz.h

.PHONY: all test demo bench clean distclean install uninstall modelos deb

all: $(SOMA_SIM)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(WHISPER_LIBS) &:
	@test -f $(WHISPER_DIR)/CMakeLists.txt || { echo "falta whisper.cpp: git submodule update --init"; exit 1; }
	cmake -S $(WHISPER_DIR) -B $(WHISPER_BUILD) -DCMAKE_BUILD_TYPE=Release \
		-DBUILD_SHARED_LIBS=OFF -DWHISPER_BUILD_EXAMPLES=OFF \
		-DWHISPER_BUILD_TESTS=OFF -DWHISPER_BUILD_SERVER=OFF > /dev/null
	cmake --build $(WHISPER_BUILD) -j4 > /dev/null

$(SOMA_SIM): $(RT_SRC) src/runtime/main.c $(RT_HDR) $(WHISPER_LIBS) VERSION | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(VOZ_CPPFLAGS) -DSOMA_VERSION='"$(SOMA_VERSION)"' $(CFLAGS) $(RT_SRC) src/runtime/main.c -o $@ $(ALL_LDLIBS)

$(TEST_NEURON): tests/test_neuron.c $(RT_SRC) $(RT_HDR) $(WHISPER_LIBS) | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(VOZ_CPPFLAGS) $(CFLAGS) tests/test_neuron.c $(RT_SRC) -o $@ $(ALL_LDLIBS)

$(TEST_SYNAPSE): tests/test_synapse.c $(RT_SRC) $(RT_HDR) $(WHISPER_LIBS) | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(VOZ_CPPFLAGS) $(CFLAGS) tests/test_synapse.c $(RT_SRC) -o $@ $(ALL_LDLIBS)

$(TEST_VM): tests/test_vm.c $(RT_SRC) $(RT_HDR) $(WHISPER_LIBS) | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(VOZ_CPPFLAGS) $(CFLAGS) tests/test_vm.c $(RT_SRC) -o $@ $(ALL_LDLIBS)

# Benchmarks en C enlazados con el runtime (benchmarks/bench_X.c ->
# build/bench_X): los compilan sus scripts de Python con `make`.
$(BUILD_DIR)/bench_%: benchmarks/bench_%.c $(RT_SRC) $(RT_HDR) $(WHISPER_LIBS) | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(VOZ_CPPFLAGS) $(CFLAGS) $< $(RT_SRC) -o $@ $(ALL_LDLIBS)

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

# Paquete Debian/Ubuntu en dist/ (ver tools/empaquetar_deb.sh). Compila su
# propio soma_sim en build/deb, con los modelos en /usr/lib/soma/modelos.
deb:
	bash tools/empaquetar_deb.sh

# Modelo de whisper para escuchar() (~190 MB, una vez), comprobado por hash.
modelos: $(WHISPER_MODEL)

$(WHISPER_MODEL):
	mkdir -p modelos
	curl -fL --retry 3 -o $@.part $(WHISPER_MODEL_URL)
	echo "$(WHISPER_MODEL_SHA)  $@.part" | sha256sum -c --quiet
	mv $@.part $@

clean:
	rm -rf $(BUILD_DIR) run.csv run_izh.csv run_two.csv run_two_basic.csv run_network.csv

# Tambien whisper.cpp compilado (tarda un par de minutos en rehacerse).
distclean: clean
	rm -rf build-deps
