#!/usr/bin/env bash
# Construye el paquete Debian/Ubuntu de Soma: dist/soma_VERSION_ARCH.deb.
#
#   make deb                      (o: bash tools/empaquetar_deb.sh)
#   sudo apt install ./dist/soma_0.1.0_amd64.deb
#
# Que instala:
#   /usr/lib/soma/          copia con la misma forma que el repo, porque asi
#                           encuentra todo sin configurar nada:
#     build/soma_sim        el runtime (busca ../extensions y ../modelos)
#     src/soma/             el frontend (su raiz es /usr/lib/soma)
#     src/runtime/*.c *.h   las fuentes que `soma run` compila con gcc
#     extensions/           lexico, sinonimos y vec0.so
#     modelos/              el modelo de whisper de escuchar(), si existe
#     lib/                  modulos para `import` (aprende, persona, herramientas, episodica)
#     examples/  VERSION
#   /usr/bin/soma           lanzador del frontend
#   /usr/bin/soma_sim       enlace al runtime
#   /usr/share/doc/soma/    guia del lenguaje, README y licencias
#
# Sin el modelo (modelos/ggml-small-q5_1.bin, `make modelos`) el paquete
# pesa ~3 MB en vez de ~190 MB y todo funciona salvo escuchar().
# SIN_MODELO=1 lo deja fuera aunque exista.
set -euo pipefail

cd "$(dirname "$0")/.."
RAIZ=$PWD
VERSION=$(cat VERSION)
ARCH=$(dpkg --print-architecture)
DESTINO=/usr/lib/soma
MODELO=modelos/ggml-small-q5_1.bin

# 1. Un soma_sim propio, con la carpeta de modelos del sistema compilada
#    dentro (el de build/ apunta a este repo).
make -s BUILD_DIR=build/deb MODELOS_DIR="$DESTINO/modelos" build/deb/soma_sim

# 2. El arbol del paquete.
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
PKG=$TMP/soma
LIB=$PKG$DESTINO
DOC=$PKG/usr/share/doc/soma
mkdir -p "$LIB/build" "$LIB/src/soma" "$LIB/src/runtime" "$LIB/extensions" "$LIB/lib" \
         "$PKG/usr/bin" "$DOC" "$PKG/DEBIAN"

install -m 755 -s build/deb/soma_sim "$LIB/build/soma_sim"
install -m 644 src/soma/*.py "$LIB/src/soma/"
install -m 644 src/runtime/*.c src/runtime/*.h "$LIB/src/runtime/"
install -m 644 VERSION "$LIB/VERSION"
install -m 644 lib/*.soma "$LIB/lib/"
cp -r examples "$LIB/examples"
find "$LIB/examples" -type f -exec chmod 644 {} +
install -m 644 extensions/lexico_es.bin extensions/sinonimos_es.txt \
               extensions/sinonimos_extra_es.txt extensions/LEXICO.md \
               "$LIB/extensions/"
install -m 755 -s extensions/vec0.so "$LIB/extensions/vec0.so"
cp -r extensions/licencias "$DOC/licencias-lexico"
if [ -f "$MODELO" ] && [ "${SIN_MODELO:-0}" = 0 ]; then
    mkdir -p "$LIB/modelos"
    install -m 644 "$MODELO" "$LIB/modelos/"
    echo "con el modelo de voz ($MODELO)"
else
    echo "sin el modelo de voz: escuchar() necesitara SOMA_WHISPER_MODEL"
fi

# El lanzador se situa por su propia ruta: el mismo paquete descomprimido
# en otra carpeta (dpkg-deb -x) tambien funciona.
cat > "$PKG/usr/bin/soma" <<'EOF'
#!/bin/sh
# Lanzador del frontend de Soma (paquete .deb).
raiz=$(dirname "$(readlink -f "$0")")/../lib/soma
exec python3 "$raiz/src/soma/__main__.py" "$@"
EOF
chmod 755 "$PKG/usr/bin/soma"
ln -s ../lib/soma/build/soma_sim "$PKG/usr/bin/soma_sim"

install -m 644 docs/LENGUAJE.md README.md "$DOC/"
install -m 644 LICENSE "$DOC/copyright"
gzip -9n -c > "$DOC/changelog.gz" <<EOF
soma ($VERSION) unstable; urgency=low

  * Paquete generado por tools/empaquetar_deb.sh desde $(git rev-parse --short HEAD 2>/dev/null || echo "un arbol sin git").

 -- Soma <soma@localhost>  $(date -R)
EOF

# 3. Dependencias de las bibliotecas que enlaza soma_sim, calculadas por
#    dpkg-shlibdeps (vec0.so solo necesita libc).
mkdir -p "$TMP/shlib/debian"
printf 'Source: soma\n\nPackage: soma\nArchitecture: any\n' \
    > "$TMP/shlib/debian/control"
LIBDEPS=$(cd "$TMP/shlib" &&
          dpkg-shlibdeps -O "$LIB/build/soma_sim" "$LIB/extensions/vec0.so" \
              2>/dev/null | sed 's/^shlibs:Depends=//')
[ -n "$LIBDEPS" ] || { echo "dpkg-shlibdeps no dio dependencias" >&2; exit 1; }

TAM=$(du -sk "$PKG" | cut -f1)
cat > "$PKG/DEBIAN/control" <<EOF
Package: soma
Version: $VERSION
Architecture: $ARCH
Maintainer: Fabian <soma@localhost>
Installed-Size: $TAM
Depends: $LIBDEPS, python3 (>= 3.8)
Recommends: gcc
Section: devel
Priority: optional
Homepage: https://github.com/fabianrobertomontesrodriguez6-netizen/SOMA
Description: lenguaje de simulacion neuronal con memoria y voz
 Soma describe neuronas, sinapsis y redes, y un cuerpo que las usa:
 memoria persistente en SQLite, sesiones, aprendizaje por recompensa,
 crecimiento de la red, dialogo que aprende y voz (whisper y espeak-ng).
 .
 Comandos: soma (vmrun, run, check) y soma_sim (runtime).
 La guia del lenguaje esta en /usr/share/doc/soma/LENGUAJE.md.
EOF

chmod -R u=rwX,go=rX "$PKG"
chmod 755 "$PKG/usr/bin/soma" "$LIB/build/soma_sim" "$LIB/extensions/vec0.so"

mkdir -p dist
SALIDA=dist/soma_${VERSION}_${ARCH}.deb
dpkg-deb --root-owner-group -Zxz --build "$PKG" "$SALIDA" >/dev/null

# 4. Prueba de humo: el paquete descomprimido en otra carpeta, ejecutado
#    desde otra carpeta, sin nada del repo (versiones, run con gcc, la VM
#    con memoria y sinonimos del lexico, y el sandbox de scripts).
P=$TMP/prueba
mkdir -p "$P/raiz" "$P/cwd"
dpkg-deb -x "$SALIDA" "$P/raiz"
B=$P/raiz/usr/bin
E=$P/raiz/usr/lib/soma/examples
(
    cd "$P/cwd"
    unset SOMA_LEXICO_DIR SOMA_VEC0_PATH SOMA_SIM_BIN SOMA_WHISPER_MODEL
    [ "$("$B/soma" --version)" = "soma $VERSION" ]
    [ "$("$B/soma_sim" --version)" = "soma_sim $VERSION" ]
    "$B/soma" check "$E/example1_neuron.soma" >/dev/null
    if command -v gcc >/dev/null; then
        "$B/soma" run "$E/example1_neuron.soma" >/dev/null
    fi
    printf '%s\n' 'neuron LIF { i_ext: 0pA }' 'launch { dt 0.1 }' \
        'recordar "mi perro se llama Toby"' \
        'imprimir(recuperar_similar("como se llama mi can"))' > p.soma
    [ "$("$B/soma" vmrun p.soma m.db)" = "mi perro se llama Toby" ]
    printf '%s\n' 'neuron LIF { i_ext: 0pA }' 'import aprende' \
        'aprender_con_recompensa(200)' 'sec = secuencia_de("hola")' \
        'ensenar(sec, ["buenos", "dias", FIN])' \
        'imprimir(unir(leer_respuesta(activar(entradas_de(sec), [])), " "))' \
        > i.soma
    [ "$("$B/soma" vmrun i.soma)" = "buenos dias" ]
    printf 'PUSH_CONST 7\nPRINT\nHALT\n' > s.txt
    "$B/soma_sim" script-save m.db s s.txt >/dev/null
    [ "$("$B/soma_sim" script-run m.db s)" = "7" ]
) || { echo "la prueba del paquete fallo: $SALIDA no sirve" >&2; exit 1; }
echo "paquete probado: $RAIZ/$SALIDA ($(du -h "$SALIDA" | cut -f1))"
