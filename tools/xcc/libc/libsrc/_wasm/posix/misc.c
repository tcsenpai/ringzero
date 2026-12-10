// ringzero (T194, partly from T185's Lua layer): the C locale, environment changes, sysconf, getopt, random,
// div, and small string functions
#include <errno.h>
#include <inttypes.h>
#include <locale.h>
#include <pwd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <unistd.h>
#include <wchar.h>

char *setlocale(int category, const char *locale) {
  (void)category;
  // "" (the environment's locale) is the C locale with UTF-8 here, as on a Linux C.UTF-8 system
  if (locale == NULL || !*locale || !strcmp(locale, "C") || !strcmp(locale, "POSIX") || !strcmp(locale, "C.UTF-8"))
    return "C.UTF-8";
  return NULL;
}

struct lconv *localeconv(void) {
  static struct lconv c = {".", "", ""};
  return &c;
}

extern char **environ;

static int env_index(const char *name, size_t len) {
  if (environ == NULL)
    return -1;
  for (int i = 0; environ[i] != NULL; ++i)
    if (strncmp(environ[i], name, len) == 0 && environ[i][len] == '=')
      return i;
  return -1;
}

static int env_put(char *s, size_t len) {
  int i = env_index(s, len);
  if (i >= 0) {
    environ[i] = s;  // shortcut: the replaced string is not freed (it may be the caller's, as putenv allows)
    return 0;
  }
  int n = 0;
  while (environ != NULL && environ[n] != NULL)
    ++n;
  char **e = malloc(sizeof(*e) * (n + 2));
  if (e == NULL) {
    errno = ENOMEM;
    return -1;
  }
  if (n > 0)
    memcpy(e, environ, sizeof(*e) * n);
  e[n] = s;
  e[n + 1] = NULL;
  environ = e;  // shortcut: the old array is not freed (the first one is the startup block)
  return 0;
}

int putenv(char *s) {
  char *eq = strchr(s, '=');
  if (eq == NULL)
    return unsetenv(s);
  return env_put(s, eq - s);
}

int setenv(const char *name, const char *value, int overwrite) {
  size_t l = strlen(name);
  if (l == 0 || strchr(name, '=') != NULL) {
    errno = EINVAL;
    return -1;
  }
  if (!overwrite && env_index(name, l) >= 0)
    return 0;
  char *s = malloc(l + strlen(value) + 2);
  if (s == NULL) {
    errno = ENOMEM;
    return -1;
  }
  sprintf(s, "%s=%s", name, value);
  return env_put(s, l);
}

int unsetenv(const char *name) {
  size_t l = strlen(name);
  if (l == 0 || strchr(name, '=') != NULL) {
    errno = EINVAL;
    return -1;
  }
  int i;
  while ((i = env_index(name, l)) >= 0)
    for (; environ[i] != NULL; ++i)
      environ[i] = environ[i + 1];
  return 0;
}

long sysconf(int name) {
  switch (name) {
  case _SC_ARG_MAX: return 131072;
  case _SC_CHILD_MAX: return 1;
  case _SC_CLK_TCK: return 100;
  case _SC_NGROUPS_MAX: return 32;
  case _SC_OPEN_MAX: return 64;
  case _SC_PAGESIZE: return 65536;  // a wasm page
  case _SC_LINE_MAX: return 2048;
  case _SC_HOST_NAME_MAX: return 64;
  case _SC_LOGIN_NAME_MAX: return 256;
  case _SC_NPROCESSORS_ONLN: return 1;
  default: errno = EINVAL; return -1;
  }
}

long pathconf(const char *path, int name) {
  (void)path;
  switch (name) {
  case _PC_NAME_MAX: return 255;
  case _PC_PATH_MAX: return 4096;
  default: errno = EINVAL; return -1;
  }
}

char *optarg;
int optind = 1, opterr = 1, optopt;

int getopt(int argc, char *const argv[], const char *opts) {
  static int pos = 1;  // inside argv[optind]
  if (optind == 0)
    optind = 1, pos = 1;
  if (optind >= argc || argv[optind] == NULL || argv[optind][0] != '-' || argv[optind][1] == '\0')
    return -1;
  if (strcmp(argv[optind], "--") == 0) {
    ++optind;
    return -1;
  }
  int c = argv[optind][pos++];
  const char *o = *opts == ':' ? opts + 1 : opts;
  const char *p = c != ':' ? strchr(o, c) : NULL;
  if (argv[optind][pos] == '\0')
    ++optind, pos = 1;
  if (p == NULL) {
    optopt = c;
    if (opterr && *opts != ':')
      fprintf(stderr, "%s: invalid option -- '%c'\n", argv[0], c);
    return '?';
  }
  if (p[1] == ':') {
    if (pos > 1) {  // the argument is the rest of this word
      optarg = &argv[optind][pos];
      ++optind, pos = 1;
    } else if (optind < argc) {
      optarg = argv[optind++];
    } else {
      optopt = c;
      if (*opts == ':')
        return ':';
      if (opterr)
        fprintf(stderr, "%s: option requires an argument -- '%c'\n", argv[0], c);
      return '?';
    }
  }
  return c;
}

long random(void) { return lrand48(); }
void srandom(unsigned seed) { srand48(seed); }

div_t div(int a, int b) { return (div_t){a / b, a % b}; }
ldiv_t ldiv(long a, long b) { return (ldiv_t){a / b, a % b}; }

char *strsep(char **sp, const char *delim) {
  char *s = *sp;
  if (s == NULL)
    return NULL;
  char *e = s + strcspn(s, delim);
  *sp = *e ? e + 1 : NULL;
  *e = '\0';
  return s;
}

void *memmem(const void *h, size_t hl, const void *n, size_t nl) {
  if (nl == 0)
    return (void *)h;
  for (const char *p = h; hl >= nl; ++p, --hl)
    if (*p == *(const char *)n && memcmp(p, n, nl) == 0)
      return (void *)p;
  return NULL;
}

char *strcasestr(const char *h, const char *n) {
  size_t l = strlen(n);
  for (; *h; ++h)
    if (strncasecmp(h, n, l) == 0)
      return (char *)h;
  return l == 0 ? (char *)h : NULL;
}

size_t strlcpy(char *dst, const char *src, size_t n) {
  size_t l = strlen(src);
  if (n > 0) {
    size_t c = l < n - 1 ? l : n - 1;
    memcpy(dst, src, c);
    dst[c] = '\0';
  }
  return l;
}

size_t strlcat(char *dst, const char *src, size_t n) {
  size_t d = strnlen(dst, n);
  return d == n ? n + strlen(src) : d + strlcpy(dst + d, src, n - d);
}

int isblank(int c) { return c == ' ' || c == '\t'; }

wchar_t *wcschr(const wchar_t *s, wchar_t c) {
  for (;; ++s) {
    if (*s == c)
      return (wchar_t *)s;
    if (*s == 0)
      return NULL;
  }
}

int wcscmp(const wchar_t *a, const wchar_t *b) {
  for (; *a && *a == *b; ++a, ++b) {}
  return *a < *b ? -1 : *a > *b;
}

intmax_t strtoimax(const char *restrict s, char **restrict end, int base) { return strtoll(s, end, base); }
uintmax_t strtoumax(const char *restrict s, char **restrict end, int base) { return strtoull(s, end, base); }

char *getlogin(void) {
  struct passwd *pw = getpwuid(getuid());
  return pw != NULL ? pw->pw_name : NULL;
}
