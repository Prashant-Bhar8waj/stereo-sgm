#!/bin/sh
# Compile the C++ aggregation into a shared library next to this script.
set -e
cd "$(dirname "$0")"
case "$(uname)" in Darwin) ext=dylib ;; *) ext=so ;; esac
c++ -O3 -std=c++17 -shared -fPIC sgm_core.cpp -o "libsgm_core.$ext"
echo "built cpp/libsgm_core.$ext"
