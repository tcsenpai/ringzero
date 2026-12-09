// T185: the C locale only, for Lua built by XCC's wcc (its libc has no locale.h)
#pragma once
#define LC_ALL 0
#define LC_COLLATE 1
#define LC_CTYPE 2
#define LC_MONETARY 3
#define LC_NUMERIC 4
#define LC_TIME 5
struct lconv {
  char *decimal_point;
};
char *setlocale(int category, const char *locale);
struct lconv *localeconv(void);
