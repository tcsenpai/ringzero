// T185: XCC's stdlib.h hides system() and abort() on wasm
#pragma once
#include_next <stdlib.h>
#if defined(__wasm)
int system(const char *command);
_Noreturn void abort(void);
#endif
