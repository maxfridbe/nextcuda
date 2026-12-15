// ggml_stub.c: the few ggml functions ggml-quants.c calls besides its own, for check.cpp's reference (the dequantizers
// never call them; the quantizers' error paths do)
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
void ggml_abort(const char* file, int line, const char* fmt, ...) { fprintf(stderr, "ggml_abort %s:%d %s\n", file, line, fmt); abort(); }
size_t ggml_row_size(int type, int64_t ne) { (void) type; (void) ne; abort(); }
size_t ggml_type_size(int type) { (void) type; abort(); }
const char* ggml_type_name(int type) { (void) type; return "?"; }
