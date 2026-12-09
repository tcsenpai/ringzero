// T185: what Lua needs on top of XCC's time.h (UTC only: ringzero has no time zones)
#pragma once
#include_next <time.h>
typedef long long clock_t;
#define CLOCKS_PER_SEC 1000000
struct tm {
  int tm_sec, tm_min, tm_hour, tm_mday, tm_mon, tm_year, tm_wday, tm_yday, tm_isdst;
};
clock_t clock(void);
double difftime(time_t t1, time_t t0);
time_t mktime(struct tm *tm);
struct tm *gmtime(const time_t *t);
struct tm *localtime(const time_t *t);
size_t strftime(char *s, size_t max, const char *fmt, const struct tm *tm);
