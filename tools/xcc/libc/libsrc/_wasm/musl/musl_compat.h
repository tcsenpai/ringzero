// ringzero (T194): what musl's sources expect from musl's own internal headers, for XCC's wcc. tools/xcc.sh puts
// an #include of this file first in every musl file it copies here.
#pragma once
#include <stdlib.h>  // MB_CUR_MAX
#define hidden
// XCC has no symbol aliases: the *_l (locale_t) variants stay internal; the dummy declaration takes the ';'
#define weak_alias(old, new) extern int __musl_no_alias
typedef void *locale_t;
#define LCTRANS_CUR(s) (s)
