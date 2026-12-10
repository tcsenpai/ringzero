// T194: checks for what ringzero adds to XCC (tools/xcc): the POSIX layer of the wasm libc, musl's regex,
// fnmatch, tsearch and wide character classes, and wcc's backward gotos and gotos to a case label. Every check
// here failed (or did not compile) with XCC before T194. Run with a writable directory as the first argument:
//   cc -o /t/posix_test.wasm posix_test.c && /t/posix_test.wasm /tmp
// It prints one line per failed check and "posix_test: N checks, F failed" at the end; exit status 1 on a failure.
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <fnmatch.h>
#include <grp.h>
#include <limits.h>
#include <locale.h>
#include <math.h>
#include <pwd.h>
#include <regex.h>
#include <search.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/utsname.h>
#include <time.h>
#include <unistd.h>
#include <wchar.h>
#include <wctype.h>

static int checks, failed;
#define CHECK(c) do { ++checks; if (!(c)) { ++failed; printf("FAIL %d: %s\n", __LINE__, #c); } } while (0)

static int rematch(const char *re, int flags, const char *s, int *so, int *eo) {
  regex_t r;
  regmatch_t m[2];
  if (regcomp(&r, re, flags) != 0)
    return -1;
  int ok = regexec(&r, s, 2, m, 0) == 0;
  if (ok && so) *so = m[0].rm_so, *eo = m[0].rm_eo;
  regfree(&r);
  return ok;
}

// wcc: a backward goto (a loop), and a goto to a label at a case
static int sum_to(int n) {
  int s = 0, i = 0;
again:
  s += i;
  if (++i <= n)
    goto again;
  return s;
}

static int sw(int c) {
  switch (c) {
  case 1: goto two;
  case 3: return 30;
  case 2: two: return 20;
  default: return -1;
  }
}

static int cmp(const void *a, const void *b) { return strcmp(a, b); }

int main(int argc, char *argv[]) {
  const char *tmp = argc > 1 ? argv[1] : "/tmp";
  char path[256], path2[256];
  int so = 0, eo = 0;

  // compiler
  CHECK(sum_to(4) == 10);
  CHECK(sw(1) == 20 && sw(2) == 20 && sw(3) == 30 && sw(9) == -1);
  CHECK(sizeof(INT_MIN) == sizeof(int) && INT_MIN < 0);
  CHECK((double)LLONG_MIN < 0);
  CHECK(pow(-2.0, 3.0) == -8.0 && pow(0.0, 2.0) == 0.0);

  // regex: BRE, ERE, back references, case folding, classes, anchors, UTF-8
  CHECK(rematch("b*c", 0, "aabbbcd", &so, &eo) == 1 && so == 2 && eo == 6);
  CHECK(rematch("^(ab|cd)+$", REG_EXTENDED, "abcdab", NULL, NULL) == 1);
  CHECK(rematch("^(ab|cd)+$", REG_EXTENDED, "abce", NULL, NULL) == 0);
  CHECK(rematch("\\(a.\\)\\1", 0, "xaxaxy", &so, &eo) == 1 && so == 1 && eo == 5);
  CHECK(rematch("HELLO", REG_ICASE, "say hello", NULL, NULL) == 1);
  CHECK(rematch("[[:digit:]]\\{3\\}", 0, "ab1234", &so, &eo) == 1 && so == 2 && eo == 5);
  CHECK(rematch("caf.$", REG_EXTENDED, "caf\xc3\xa9", &so, &eo) == 1 && eo == 5);  // . is one UTF-8 character
  CHECK(rematch("a{2,", REG_EXTENDED, "aa", NULL, NULL) == -1);
  char eb[64];
  regex_t r;
  CHECK(regcomp(&r, "(", REG_EXTENDED) == REG_EPAREN && regerror(REG_EPAREN, &r, eb, sizeof(eb)) > 1);

  // fnmatch
  CHECK(fnmatch("*.c", "main.c", 0) == 0 && fnmatch("*.c", "main.h", 0) == FNM_NOMATCH);
  CHECK(fnmatch("a/*", "a/b/c", FNM_PATHNAME) == FNM_NOMATCH && fnmatch("[a-c]?", "bz", 0) == 0);

  // wide characters
  wchar_t wc = 0;
  CHECK(mbtowc(&wc, "\xc3\xa9", 2) == 2 && wc == 0xe9 && iswalpha(wc) && towupper(wc) == 0xc9);
  char mb[4];
  CHECK(wctomb(mb, 0x20ac) == 3 && memcmp(mb, "\xe2\x82\xac", 3) == 0);
  CHECK(mblen("\xff", 1) == -1 && wcwidth(0x4e2d) == 2);
  CHECK(isblank(' ') && isblank('\t') && !isblank('x'));

  // tsearch
  void *root = NULL;
  tsearch("b", &root, cmp);
  tsearch("a", &root, cmp);
  CHECK(tfind("a", &root, cmp) != NULL && tfind("z", &root, cmp) == NULL);

  // files: errno, directories, times, *at, ferror
  snprintf(path, sizeof(path), "%s/t194dir", tmp);
  rmdir(path);
  CHECK(mkdir(path, 0755) == 0);
  CHECK(mkdir(path, 0755) == -1 && errno == EEXIST);
  snprintf(path2, sizeof(path2), "%s/f.txt", path);
  FILE *fp = fopen(path2, "w");
  CHECK(fp != NULL && fputs("hi\n", fp) >= 0 && !ferror(fp) && fclose(fp) == 0);
  CHECK(open("/no/such/file", O_RDONLY) == -1 && errno == ENOENT);
  struct stat st;
  CHECK(stat(path2, &st) == 0 && S_ISREG(st.st_mode) && st.st_size == 3 && st.st_mtime > 1000000000 &&
        (st.st_mode & 0777) == 0644);
  CHECK(stat(path, &st) == 0 && S_ISDIR(st.st_mode) && (st.st_mode & 0777) == 0755);
  CHECK(access(path2, R_OK) == 0 && access("/no/such", F_OK) == -1);
  DIR *d = opendir(path);
  int found = 0, n = 0;
  struct dirent *e;
  while (d && (e = readdir(d)) != NULL) {
    ++n;
    found |= strcmp(e->d_name, "f.txt") == 0 && e->d_type == DT_REG;
  }
  CHECK(d != NULL && found && closedir(d) == 0);
  int dfd = open(path, O_RDONLY | O_DIRECTORY);
  CHECK(dfd >= 0 && fstatat(dfd, "f.txt", &st, 0) == 0 && st.st_size == 3);
  CHECK(unlinkat(dfd, "f.txt", 0) == 0 && stat(path2, &st) == -1 && errno == ENOENT);
  close(dfd);
  CHECK(rmdir(path) == 0);
  CHECK(rmdir(path) == -1 && errno == ENOENT);
  struct stat dot;
  CHECK(stat(".", &dot) == 0 && S_ISDIR(dot.st_mode) && chdir(".") == 0);
  CHECK(fputs("", stdout) >= 0);
  char *rp = realpath(tmp, NULL);
  CHECK(rp != NULL && rp[0] == '/');

  // time: a known date, strftime, strptime, mktime round trip
  time_t t = 951782400;  // 2000-02-29 00:00:00 UTC
  struct tm tm = *gmtime(&t);
  char tb[64];
  CHECK(tm.tm_year == 100 && tm.tm_mon == 1 && tm.tm_mday == 29 && tm.tm_wday == 2 && tm.tm_yday == 59);
  CHECK(strftime(tb, sizeof(tb), "%Y-%m-%d %a %j %V", &tm) > 0 && strcmp(tb, "2000-02-29 Tue 060 09") == 0);
  struct tm tm2 = {0};
  CHECK(strptime("2024-12-31 23:59:58", "%Y-%m-%d %H:%M:%S", &tm2) != NULL && tm2.tm_mon == 11);
  CHECK(mktime(&tm2) == 1735689598 && tm2.tm_wday == 2);

  // environment, getopt, users, uname, locale
  CHECK(setenv("T194", "x", 1) == 0 && strcmp(getenv("T194"), "x") == 0);
  CHECK(unsetenv("T194") == 0 && getenv("T194") == NULL);
  char *av[] = {"prog", "-ab", "val", "-c", "rest", NULL};
  int a = 0, c = 0, opt;
  const char *b = NULL;
  optind = 1;
  while ((opt = getopt(5, av, "ab:c")) != -1)
    opt == 'a' ? ++a : opt == 'b' ? (b = optarg, 0) : opt == 'c' ? ++c : 0;
  CHECK(a == 1 && c == 1 && b && strcmp(b, "val") == 0 && optind == 4);
  struct passwd *pw = getpwuid(getuid());
  CHECK(pw != NULL && strcmp(pw->pw_name, "root") == 0 && getgrgid(0) != NULL);
  struct utsname u;
  CHECK(uname(&u) == 0 && u.sysname[0] != '\0');
  CHECK(setlocale(LC_ALL, "") != NULL && strcmp(localeconv()->decimal_point, ".") == 0);

  printf("posix_test: %d checks, %d failed\n", checks, failed);
  return failed != 0;
}
