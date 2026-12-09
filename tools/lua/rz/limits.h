// T185: XCC's limits.h spells LLONG_MIN as -9223372036854775808LL; the literal does not fit a long long, wcc makes
// it unsigned and (double)LLONG_MIN comes out positive, which breaks Lua's float to integer conversions
#pragma once
#include_next <limits.h>
#undef LLONG_MIN
#define LLONG_MIN (-LLONG_MAX - 1LL)
