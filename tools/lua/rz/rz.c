// T185: the libc functions Lua 5.4 needs and XCC's libc (wcc, wasm32-wasip1) does not have. Small on purpose:
// the C locale, UTC time, no signals, no shell. Built on ringzero next to Lua's own files.
#include <locale.h>
#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>  // sbrk

// XCC's malloc is K&R's: free() walks the whole free list, and a Lua heap of many small blocks spent 99.6% of
// its time there (locals.lua: 63 s under node instead of a fraction of a second). Power-of-two size classes with
// one free list each: O(1) malloc and free, at most 2x the request; the class sits in an 8-byte header.
// shortcut: freed memory is reused only for its own class and never returned, fine for a program run
#define RZ_MINSHIFT 4   // 16 bytes
#define RZ_CLASSES 28   // up to 2 GiB
static void *rz_free_list[RZ_CLASSES];

static int rz_class(size_t n) {
  int c = 0;
  size_t s = (size_t)1 << RZ_MINSHIFT;
  while (s < n + 8) {
    s <<= 1;
    if (++c >= RZ_CLASSES)
      return -1;
  }
  return c;
}

void *malloc(size_t n) {
  int c = rz_class(n);
  if (c < 0)
    return NULL;
  char *p = rz_free_list[c];
  if (p != NULL) {
    rz_free_list[c] = *(void **)(p + 8);
  } else {
    static int aligned;
    if (!aligned) {  // blocks start on 16 bytes
      aligned = 1;
      sbrk((16 - ((intptr_t)sbrk(0) & 15)) & 15);
    }
    p = sbrk((intptr_t)1 << (c + RZ_MINSHIFT));
    if (p == (char *)-1)
      return NULL;
  }
  *(long long *)p = c;
  return p + 8;
}

void free(void *ptr) {
  if (ptr == NULL)
    return;
  char *p = (char *)ptr - 8;
  int c = (int)*(long long *)p;
  *(void **)(p + 8) = rz_free_list[c];
  rz_free_list[c] = p;
}

void *realloc(void *ptr, size_t n) {
  if (ptr == NULL)
    return malloc(n);
  if (n == 0) {
    free(ptr);
    return NULL;
  }
  int c = (int)*(long long *)((char *)ptr - 8);
  size_t have = ((size_t)1 << (c + RZ_MINSHIFT)) - 8;
  if (n <= have && n > have / 2)
    return ptr;  // same class
  void *q = malloc(n);
  if (q != NULL) {
    memcpy(q, ptr, n < have ? n : have);
    free(ptr);
  }
  return q;
}

void *calloc(size_t a, size_t b) {
  if (b != 0 && a > (size_t)-1 / b)
    return NULL;
  void *p = malloc(a * b);
  if (p != NULL)
    memset(p, 0, a * b);
  return p;
}

char *setlocale(int category, const char *locale) {
  (void)category;
  if (locale == NULL || !*locale || !strcmp(locale, "C") || !strcmp(locale, "POSIX"))
    return "C";
  return NULL;
}

struct lconv *localeconv(void) {
  static struct lconv c = {"."};
  return &c;
}

sighandler_t signal(int sig, sighandler_t handler) {
  (void)sig;
  (void)handler;
  return SIG_DFL;
}

FILE *freopen(const char *path, const char *mode, FILE *fp) {
  if (fp != NULL)
    fclose(fp);
  return fopen(path, mode);
}

int setvbuf(FILE *fp, char *buf, int mode, size_t size) {
  (void)fp, (void)buf, (void)mode, (void)size;
  return 0;
}

// shortcut: XCC's FILE keeps no error flag, so a failed read looks like an end of file
int ferror(FILE *fp) { (void)fp; return 0; }
void clearerr(FILE *fp) { (void)fp; }

char *tmpnam(char *s) {
  static char buf[L_tmpnam];
  static unsigned n;
  if (s == NULL)
    s = buf;
  snprintf(s, L_tmpnam, "/tmp/lua_%lx%u", (long)time(NULL), n++);
  return s;
}

int system(const char *command) {
  return command == NULL ? 0 : -1;  // no shell
}

_Noreturn void abort(void) { exit(134); }

#undef pow
double rz_pow(double x, double y) {
  if (y == 0)
    return 1.0;
  if (x == 0) {  // XCC's pow gives nan here too
    int odd = y == floor(y) && fmod(y, 2.0) != 0;
    double r = y > 0 ? 0.0 : 1.0 / 0.0;
    return odd && 1.0 / x < 0 ? -r : r;
  }
  if (x < 0&& y == floor(y) && fabs(y) < 9007199254740992.0) {  // integral exponent: the sign comes from its parity
    double r = pow(-x, y);
    return fmod(y, 2.0) != 0 ? -r : r;
  }
  return pow(x, y);
}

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

static int is_leap(long long y) { return (y % 4 == 0 && y % 100 != 0) || y % 400 == 0; }

struct tm *gmtime(const time_t *t) {
  static struct tm tm;
  long long s = *t, days = s / 86400, rem = s % 86400;
  if (rem < 0)
    rem += 86400, --days;
  tm.tm_hour = rem / 3600;
  tm.tm_min = rem / 60 % 60;
  tm.tm_sec = rem % 60;
  tm.tm_wday = (int)((days % 7 + 11) % 7);  // 1970-01-01 was a Thursday
  long long z = days + 719468, era = (z >= 0 ? z : z - 146096) / 146097;
  long long doe = z - era * 146097;
  long long yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
  long long doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
  long long mp = (5 * doy + 2) / 153;
  int d = doy - (153 * mp + 2) / 5 + 1, m = mp < 10 ? mp + 3 : mp - 9;
  long long y = yoe + era * 400 + (m <= 2);
  tm.tm_year = y - 1900;
  tm.tm_mon = m - 1;
  tm.tm_mday = d;
  tm.tm_yday = days - days_from_civil(y, 1, 1);
  tm.tm_isdst = 0;
  return &tm;
}

struct tm *localtime(const time_t *t) { return gmtime(t); }

time_t mktime(struct tm *tm) {
  long long mon = tm->tm_mon, y = tm->tm_year + 1900LL + mon / 12;
  mon %= 12;
  if (mon < 0)
    mon += 12, --y;
  long long s = days_from_civil(y, mon + 1, 1) * 86400 + (tm->tm_mday - 1) * 86400LL + tm->tm_hour * 3600LL +
                tm->tm_min * 60LL + tm->tm_sec;
  time_t t = s;
  *tm = *gmtime(&t);  // normalized fields, as mktime does
  return t;
}

static const char *const kDay[] = {"Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"};
static const char *const kMon[] = {"January", "February", "March",     "April",   "May",      "June",
                                   "July",    "August",   "September", "October", "November", "December"};

size_t strftime(char *s, size_t max, const char *fmt, const struct tm *tm) {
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
      switch (c) {
      case 'a': snprintf(tmp, sizeof(tmp), "%.3s", kDay[tm->tm_wday % 7]); break;
      case 'A': add = kDay[tm->tm_wday % 7]; break;
      case 'b': case 'h': snprintf(tmp, sizeof(tmp), "%.3s", kMon[tm->tm_mon % 12]); break;
      case 'B': add = kMon[tm->tm_mon % 12]; break;
      case 'c': {
        char d[32], t[16];
        strftime(d, sizeof(d), "%a %b %e", tm);
        strftime(t, sizeof(t), "%H:%M:%S", tm);
        snprintf(tmp, sizeof(tmp), "%s %s %d", d, t, tm->tm_year + 1900);
      } break;
      case 'C': snprintf(tmp, sizeof(tmp), "%02d", (tm->tm_year + 1900) / 100); break;
      case 'd': snprintf(tmp, sizeof(tmp), "%02d", tm->tm_mday); break;
      case 'D': strftime(tmp, sizeof(tmp), "%m/%d/%y", tm); break;
      case 'e': snprintf(tmp, sizeof(tmp), "%2d", tm->tm_mday); break;
      case 'F': strftime(tmp, sizeof(tmp), "%Y-%m-%d", tm); break;
      case 'g': case 'G': case 'y': case 'Y': {
        int y = tm->tm_year + 1900;
        snprintf(tmp, sizeof(tmp), c == 'y' || c == 'g' ? "%02d" : "%d", c == 'y' || c == 'g' ? y % 100 : y);
      } break;
      case 'H': snprintf(tmp, sizeof(tmp), "%02d", tm->tm_hour); break;
      case 'I': snprintf(tmp, sizeof(tmp), "%02d", (tm->tm_hour + 11) % 12 + 1); break;
      case 'j': snprintf(tmp, sizeof(tmp), "%03d", tm->tm_yday + 1); break;
      case 'm': snprintf(tmp, sizeof(tmp), "%02d", tm->tm_mon + 1); break;
      case 'M': snprintf(tmp, sizeof(tmp), "%02d", tm->tm_min); break;
      case 'n': add = "\n"; break;
      case 'p': add = tm->tm_hour < 12 ? "AM" : "PM"; break;
      case 'r': strftime(tmp, sizeof(tmp), "%I:%M:%S %p", tm); break;
      case 'R': strftime(tmp, sizeof(tmp), "%H:%M", tm); break;
      case 'S': snprintf(tmp, sizeof(tmp), "%02d", tm->tm_sec); break;
      case 't': add = "\t"; break;
      case 'T': case 'X': strftime(tmp, sizeof(tmp), "%H:%M:%S", tm); break;
      case 'u': snprintf(tmp, sizeof(tmp), "%d", tm->tm_wday == 0 ? 7 : tm->tm_wday); break;
      case 'w': snprintf(tmp, sizeof(tmp), "%d", tm->tm_wday); break;
      case 'x': strftime(tmp, sizeof(tmp), "%m/%d/%y", tm); break;
      case 'z': add = "+0000"; break;
      case 'Z': add = "UTC"; break;
      case '%': add = "%"; break;
      case 'U': case 'V': case 'W':  // week numbers: Sunday-based approximation
        snprintf(tmp, sizeof(tmp), "%02d", (tm->tm_yday + 7 - tm->tm_wday) / 7);
        break;
      default: break;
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
