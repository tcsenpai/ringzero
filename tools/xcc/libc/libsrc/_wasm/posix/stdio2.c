// ringzero (T194, partly from T185's Lua layer): the rest of POSIX stdio
#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include "../../stdio/_file.h"

int ferror(FILE *fp) { return (fp->flag & FF_ERROR) != 0; }
void clearerr(FILE *fp) { fp->flag &= ~(FF_ERROR | FF_EOF); }

FILE *freopen(const char *path, const char *mode, FILE *fp) {
  if (path == NULL) {  // a mode change on the same file: nothing to change here
    errno = EBADF;
    return NULL;
  }
  if (fp != NULL)
    fclose(fp);
  return fopen(path, mode);
}

// shortcut: XCC's FILE buffers by kind (a regular file fully, else by line); a requested mode is not applied
int setvbuf(FILE *fp, char *buf, int mode, size_t size) {
  (void)fp, (void)buf, (void)mode, (void)size;
  return 0;
}

void setbuf(FILE *fp, char *buf) { setvbuf(fp, buf, buf ? _IOFBF : _IONBF, BUFSIZ); }

char *tmpnam(char *s) {
  static char buf[L_tmpnam];
  static unsigned n;
  if (s == NULL)
    s = buf;
  snprintf(s, L_tmpnam, "/tmp/tmp_%lx%u", (long)time(NULL), n++);
  return s;
}

ssize_t getdelim(char **lineptr, size_t *pcapa, int delim, FILE *fp) {
  size_t capa = *lineptr ? *pcapa : 0, size = 0;
  char *top = *lineptr;
  for (;;) {
    int c = fgetc(fp);
    if (c == EOF) {
      if (size == 0)
        return -1;
      break;
    }
    if (size + 1 >= capa) {
      size_t nc = capa < 16 ? 16 : capa * 2;
      char *t = realloc(top, nc);
      if (t == NULL) {
        errno = ENOMEM;
        return -1;
      }
      *lineptr = top = t;
      *pcapa = capa = nc;
    }
    top[size++] = c;
    if (c == delim)
      break;
  }
  top[size] = '\0';
  return size;
}

int dprintf(int fd, const char *fmt, ...) {
  char buf[1024], *p = buf;
  va_list ap;
  va_start(ap, fmt);
  int n = vsnprintf(buf, sizeof(buf), fmt, ap);
  va_end(ap);
  if (n >= (int)sizeof(buf)) {
    p = malloc(n + 1);
    if (p == NULL)
      return -1;
    va_start(ap, fmt);
    vsnprintf(p, n + 1, fmt, ap);
    va_end(ap);
  }
  ssize_t w = n > 0 ? write(fd, p, n) : 0;
  if (p != buf)
    free(p);
  return w < 0 ? -1 : n;
}
