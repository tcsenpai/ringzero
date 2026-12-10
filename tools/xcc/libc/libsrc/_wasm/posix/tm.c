// ringzero (T194, from T185's Lua layer): calendar time, UTC only (ringzero has no time zones), and sleeping
#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>
#include "_wasi.h"

long timezone;
int daylight;
char *tzname[2] = {"UTC", "UTC"};
void tzset(void) {}

static long long now_us(void) {
  struct timespec ts;
  clock_gettime(CLOCK_REALTIME, &ts);
  return (long long)ts.tv_sec * 1000000 + ts.tv_nsec / 1000;
}

// shortcut: wall time since the first call, not CPU time (WASI preview 1 programs here have no CPU clock)
clock_t clock(void) {
  static long long t0;
  if (t0 == 0)
    t0 = now_us();
  return now_us() - t0;
}

int gettimeofday(struct timeval *tv, void *tz) {
  (void)tz;
  long long us = now_us();
  tv->tv_sec = us / 1000000;
  tv->tv_usec = us % 1000000;
  return 0;
}

double difftime(time_t t1, time_t t0) { return (double)(t1 - t0); }

// days since 1970-01-01 for a proleptic Gregorian date (H. Hinnant's algorithm)
static long long days_from_civil(long long y, int m, int d) {
  y -= m <= 2;
  long long era = (y >= 0 ? y : y - 399) / 400;
  long long yoe = y - era * 400;
  long long doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
  long long doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
  return era * 146097 + doe - 719468;
}

struct tm *gmtime_r(const time_t *restrict t, struct tm *restrict tm) {
  long long s = *t, days = s / 86400, rem = s % 86400;
  if (rem < 0)
    rem += 86400, --days;
  tm->tm_hour = rem / 3600;
  tm->tm_min = rem / 60 % 60;
  tm->tm_sec = rem % 60;
  tm->tm_wday = (int)((days % 7 + 11) % 7);  // 1970-01-01 was a Thursday
  long long z = days + 719468, era = (z >= 0 ? z : z - 146096) / 146097;
  long long doe = z - era * 146097;
  long long yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
  long long doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
  long long mp = (5 * doy + 2) / 153;
  int d = doy - (153 * mp + 2) / 5 + 1, m = mp < 10 ? mp + 3 : mp - 9;
  long long y = yoe + era * 400 + (m <= 2);
  tm->tm_year = y - 1900;
  tm->tm_mon = m - 1;
  tm->tm_mday = d;
  tm->tm_yday = days - days_from_civil(y, 1, 1);
  tm->tm_isdst = 0;
  tm->tm_gmtoff = 0;
  tm->tm_zone = "UTC";
  return tm;
}

static struct tm tm_static;
struct tm *gmtime(const time_t *t) { return gmtime_r(t, &tm_static); }
struct tm *localtime_r(const time_t *restrict t, struct tm *restrict tm) { return gmtime_r(t, tm); }
struct tm *localtime(const time_t *t) { return gmtime_r(t, &tm_static); }

time_t timegm(struct tm *tm) {
  long long mon = tm->tm_mon, y = tm->tm_year + 1900LL + mon / 12;
  mon %= 12;
  if (mon < 0)
    mon += 12, --y;
  long long s = days_from_civil(y, mon + 1, 1) * 86400 + (tm->tm_mday - 1) * 86400LL + tm->tm_hour * 3600LL +
                tm->tm_min * 60LL + tm->tm_sec;
  time_t t = s;
  gmtime_r(&t, tm);  // normalized fields, as mktime does
  return t;
}

time_t mktime(struct tm *tm) { return timegm(tm); }

static const char *const kDay[] = {"Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"};
static const char *const kMon[] = {"January", "February", "March",     "April",   "May",      "June",
                                   "July",    "August",   "September", "October", "November", "December"};

// ISO 8601 week number and week-based year
static int iso_week(const struct tm *tm, int *year) {
  int y = tm->tm_year + 1900, wday = (tm->tm_wday + 6) % 7;  // Monday = 0
  int w = (tm->tm_yday - wday + 10) / 7;
  if (w < 1) {
    --y;
    int prev = 365 + ((y % 4 == 0 && y % 100 != 0) || y % 400 == 0);
    w = (tm->tm_yday + prev - wday + 10) / 7;
  } else if (w == 53) {
    int len = 365 + ((y % 4 == 0 && y % 100 != 0) || y % 400 == 0);
    if (tm->tm_yday - wday + 3 >= len)  // the Thursday of this week is in the next year
      w = 1, ++y;
  }
  *year = y;
  return w;
}

size_t strftime(char *restrict s, size_t max, const char *restrict fmt, const struct tm *restrict tm) {
  char tmp[64];
  size_t n = 0;
  for (; *fmt; ++fmt) {
    const char *add = tmp;
    tmp[0] = '\0';
    if (*fmt != '%') {
      tmp[0] = *fmt, tmp[1] = '\0';
    } else {
      char c = *++fmt;
      if (c == 'E' || c == 'O')
        c = *++fmt;
      int iy;
      switch (c) {
      case 'a': snprintf(tmp, sizeof(tmp), "%.3s", kDay[tm->tm_wday % 7]); break;
      case 'A': add = kDay[tm->tm_wday % 7]; break;
      case 'b': case 'h': snprintf(tmp, sizeof(tmp), "%.3s", kMon[tm->tm_mon % 12]); break;
      case 'B': add = kMon[tm->tm_mon % 12]; break;
      case 'c': strftime(tmp, sizeof(tmp), "%a %b %e %H:%M:%S %Y", tm); break;
      case 'C': snprintf(tmp, sizeof(tmp), "%02d", (tm->tm_year + 1900) / 100); break;
      case 'd': snprintf(tmp, sizeof(tmp), "%02d", tm->tm_mday); break;
      case 'D': strftime(tmp, sizeof(tmp), "%m/%d/%y", tm); break;
      case 'e': snprintf(tmp, sizeof(tmp), "%2d", tm->tm_mday); break;
      case 'F': strftime(tmp, sizeof(tmp), "%Y-%m-%d", tm); break;
      case 'g': iso_week(tm, &iy); snprintf(tmp, sizeof(tmp), "%02d", iy % 100); break;
      case 'G': iso_week(tm, &iy); snprintf(tmp, sizeof(tmp), "%d", iy); break;
      case 'y': snprintf(tmp, sizeof(tmp), "%02d", (tm->tm_year + 1900) % 100); break;
      case 'Y': snprintf(tmp, sizeof(tmp), "%d", tm->tm_year + 1900); break;
      case 'H': snprintf(tmp, sizeof(tmp), "%02d", tm->tm_hour); break;
      case 'I': snprintf(tmp, sizeof(tmp), "%02d", (tm->tm_hour + 11) % 12 + 1); break;
      case 'j': snprintf(tmp, sizeof(tmp), "%03d", tm->tm_yday + 1); break;
      case 'm': snprintf(tmp, sizeof(tmp), "%02d", tm->tm_mon + 1); break;
      case 'M': snprintf(tmp, sizeof(tmp), "%02d", tm->tm_min); break;
      case 'n': add = "\n"; break;
      case 'p': add = tm->tm_hour < 12 ? "AM" : "PM"; break;
      case 'r': strftime(tmp, sizeof(tmp), "%I:%M:%S %p", tm); break;
      case 'R': strftime(tmp, sizeof(tmp), "%H:%M", tm); break;
      case 's': { struct tm c2 = *tm; snprintf(tmp, sizeof(tmp), "%lld", (long long)timegm(&c2)); } break;
      case 'S': snprintf(tmp, sizeof(tmp), "%02d", tm->tm_sec); break;
      case 't': add = "\t"; break;
      case 'T': case 'X': strftime(tmp, sizeof(tmp), "%H:%M:%S", tm); break;
      case 'u': snprintf(tmp, sizeof(tmp), "%d", tm->tm_wday == 0 ? 7 : tm->tm_wday); break;
      case 'U': snprintf(tmp, sizeof(tmp), "%02d", (tm->tm_yday + 7 - tm->tm_wday) / 7); break;
      case 'V': snprintf(tmp, sizeof(tmp), "%02d", iso_week(tm, &iy)); break;
      case 'w': snprintf(tmp, sizeof(tmp), "%d", tm->tm_wday); break;
      case 'W': snprintf(tmp, sizeof(tmp), "%02d", (tm->tm_yday + 7 - (tm->tm_wday + 6) % 7) / 7); break;
      case 'x': strftime(tmp, sizeof(tmp), "%m/%d/%y", tm); break;
      case 'z': add = "+0000"; break;
      case 'Z': add = "UTC"; break;
      case '%': add = "%"; break;
      default: tmp[0] = '%', tmp[1] = c, tmp[2] = '\0'; break;
      }
    }
    size_t l = strlen(add);
    if (n + l >= max)
      return 0;
    memcpy(s + n, add, l);
    n += l;
  }
  s[n] = '\0';
  return n;
}

char *asctime(const struct tm *tm) {
  static char buf[32];
  strftime(buf, sizeof(buf), "%a %b %e %H:%M:%S %Y\n", tm);
  return buf;
}

char *ctime(const time_t *t) { return asctime(localtime(t)); }

// reads up to w digits into *v (lo..hi), returns the rest or NULL
static const char *num(const char *s, int w, int lo, int hi, int *v) {
  int n = 0, d = 0;
  while (isspace((unsigned char)*s))
    ++s;
  int neg = *s == '-' && lo < 0;
  if (*s == '+' || neg)
    ++s;
  for (; d < w && isdigit((unsigned char)*s); ++d)
    n = n * 10 + (*s++ - '0');
  if (d == 0 || (neg ? -n : n) < lo || (neg ? -n : n) > hi)
    return NULL;
  *v = neg ? -n : n;
  return s;
}

static const char *name(const char *s, const char *const *names, int count, int *v) {
  for (int i = 0; i < count; ++i) {
    size_t l = strlen(names[i]);
    if (strncasecmp(s, names[i], l) == 0) { *v = i; return s + l; }
    if (strncasecmp(s, names[i], 3) == 0) { *v = i; return s + 3; }
  }
  return NULL;
}

char *strptime(const char *restrict s, const char *restrict fmt, struct tm *restrict tm) {
  int v, century = -1, yy = -1;
  for (; *fmt && s; ++fmt) {
    if (isspace((unsigned char)*fmt)) {
      while (isspace((unsigned char)*s))
        ++s;
      continue;
    }
    if (*fmt != '%') {
      if (*s++ != *fmt)
        return NULL;
      continue;
    }
    char c = *++fmt;
    if (c == 'E' || c == 'O')
      c = *++fmt;
    switch (c) {
    case 'a': case 'A': s = name(s, kDay, 7, &tm->tm_wday); break;
    case 'b': case 'B': case 'h': s = name(s, kMon, 12, &tm->tm_mon); break;
    case 'C': if ((s = num(s, 2, 0, 99, &century))) {} break;
    case 'd': case 'e': s = num(s, 2, 1, 31, &tm->tm_mday); break;
    case 'D': s = strptime(s, "%m/%d/%y", tm); break;
    case 'F': s = strptime(s, "%Y-%m-%d", tm); break;
    case 'H': case 'k': s = num(s, 2, 0, 23, &tm->tm_hour); break;
    case 'I': case 'l': s = num(s, 2, 1, 12, &v); if (s) tm->tm_hour = v % 12; break;
    case 'j': s = num(s, 3, 1, 366, &v); if (s) tm->tm_yday = v - 1; break;
    case 'm': s = num(s, 2, 1, 12, &v); if (s) tm->tm_mon = v - 1; break;
    case 'M': s = num(s, 2, 0, 59, &tm->tm_min); break;
    case 'n': case 't': while (isspace((unsigned char)*s)) ++s; break;
    case 'p':
      if (strncasecmp(s, "AM", 2) == 0) { if (tm->tm_hour == 12) tm->tm_hour = 0; s += 2; }
      else if (strncasecmp(s, "PM", 2) == 0) { if (tm->tm_hour < 12) tm->tm_hour += 12; s += 2; }
      else s = NULL;
      break;
    case 'r': s = strptime(s, "%I:%M:%S %p", tm); break;
    case 'R': s = strptime(s, "%H:%M", tm); break;
    case 's': {
      char *e;
      long long t = strtoll(s, &e, 10);
      if (e == s) return NULL;
      time_t tt = t;
      gmtime_r(&tt, tm);
      s = e;
    } break;
    case 'S': s = num(s, 2, 0, 61, &tm->tm_sec); break;
    case 'T': s = strptime(s, "%H:%M:%S", tm); break;
    case 'w': s = num(s, 1, 0, 6, &tm->tm_wday); break;
    case 'y': if ((s = num(s, 2, 0, 99, &yy))) {} break;
    case 'Y': s = num(s, 4, -9999, 9999, &v); if (s) tm->tm_year = v - 1900; break;
    case 'z': case 'Z': while (*s && !isspace((unsigned char)*s)) ++s; break;  // UTC only: zones are skipped
    case '%': if (*s++ != '%') return NULL; break;
    default: return NULL;
    }
  }
  if (s == NULL)
    return NULL;
  if (yy >= 0)
    tm->tm_year = (century >= 0 ? century * 100 : yy < 69 ? 2000 : 1900) + yy - 1900;
  else if (century >= 0)
    tm->tm_year = century * 100 - 1900;
  return (char *)s;
}

int nanosleep(const struct timespec *req, struct timespec *rem) {
  if (req->tv_sec < 0 || req->tv_nsec < 0 || req->tv_nsec >= 1000000000) {
    errno = EINVAL;
    return -1;
  }
  // a subscription to a relative CLOCK_MONOTONIC timeout (WASI's layout: 48 bytes) and its event (32 bytes)
  unsigned char sub[48] = {0}, ev[32];
  uint64_t t = (uint64_t)req->tv_sec * 1000000000ull + req->tv_nsec;
  uint32_t id = 1;
  memcpy(sub + 16, &id, 4);
  memcpy(sub + 24, &t, 8);
  size_t n;
  int r = _wasi_ret(poll_oneoff(sub, ev, 1, &n));
  if (r == 0 && rem != NULL)
    rem->tv_sec = rem->tv_nsec = 0;
  return r;
}

unsigned sleep(unsigned seconds) {
  struct timespec ts = {seconds, 0};
  return nanosleep(&ts, NULL) == 0 ? 0 : seconds;
}

int usleep(unsigned usec) {
  struct timespec ts = {usec / 1000000, (long)(usec % 1000000) * 1000};
  return nanosleep(&ts, NULL);
}
