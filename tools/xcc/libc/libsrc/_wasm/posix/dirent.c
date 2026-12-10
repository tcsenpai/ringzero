// ringzero (T194): opendir/readdir on WASI fd_readdir
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "_wasi.h"

struct DIR {
  int fd;
  uint64_t cookie;   // of the next entry to read
  size_t pos, len;   // in buf
  struct dirent ent;
  char buf[4096];
};

DIR *fdopendir(int fd) {
  DIR *d = calloc(1, sizeof(*d));
  if (d == NULL)
    return NULL;
  d->fd = fd;
  return d;
}

DIR *opendir(const char *path) {
  int fd = open(path, O_RDONLY | O_DIRECTORY);
  if (fd < 0)
    return NULL;
  DIR *d = fdopendir(fd);
  if (d == NULL)
    close(fd);
  return d;
}

// a WASI dirent: d_next u64, d_ino u64, d_namlen u32, d_type u8, then the name (not terminated)
struct dirent *readdir(DIR *d) {
  for (;;) {
    if (d->len - d->pos >= 24) {
      const char *p = d->buf + d->pos;
      uint64_t next, ino;
      uint32_t namlen;
      memcpy(&next, p, 8);
      memcpy(&ino, p + 8, 8);
      memcpy(&namlen, p + 16, 4);
      if (d->len - d->pos >= 24 + namlen) {
        static const unsigned char types[] = {DT_UNKNOWN, DT_BLK, DT_CHR, DT_DIR, DT_REG, DT_SOCK, DT_SOCK, DT_LNK};
        unsigned t = (unsigned char)p[20];
        d->ent.d_ino = ino;
        d->ent.d_type = t < sizeof(types) ? types[t] : DT_UNKNOWN;
        size_t n = namlen < sizeof(d->ent.d_name) - 1 ? namlen : sizeof(d->ent.d_name) - 1;
        memcpy(d->ent.d_name, p + 24, n);
        d->ent.d_name[n] = '\0';
        d->pos += 24 + namlen;
        d->cookie = next;
        return &d->ent;
      }
      if (d->pos == 0 && d->len == sizeof(d->buf)) {  // one entry larger than the buffer
        errno = ENAMETOOLONG;
        return NULL;
      }
    }
    if (d->len != 0 && d->len < sizeof(d->buf) && d->pos >= d->len)
      return NULL;  // the last read did not fill the buffer: no more entries
    size_t used;
    int e = fd_readdir(d->fd, d->buf, sizeof(d->buf), d->cookie, &used);
    if (e != 0) {
      _wasi_ret(e);
      return NULL;
    }
    if (used == 0)
      return NULL;
    d->pos = 0;
    d->len = used;
  }
}

void rewinddir(DIR *d) {
  d->cookie = 0;
  d->pos = d->len = 0;
}

int dirfd(DIR *d) { return d->fd; }

int closedir(DIR *d) {
  int r = close(d->fd);
  free(d);
  return r;
}
