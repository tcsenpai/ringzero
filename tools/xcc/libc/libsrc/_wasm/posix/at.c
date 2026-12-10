// ringzero (T194): fstatat, faccessat, access, unlinkat, mkdirat, openat, renameat, utimensat, futimens, readlink
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include "_wasi.h"

extern void _set_stat(Filestat *fs, struct stat *st);

typedef struct { int flags; struct stat *st; } StatAt;

static bool cb_stat(int fd, const char *p, size_t n, void *data) {
  StatAt *s = data;
  Filestat fs;
  int e = path_filestat_get(fd, s->flags, p, n, &fs);
  if (e != 0) {
    __wasi_err = e;
    return false;
  }
  memset(s->st, 0, sizeof(*s->st));
  _set_stat(&fs, s->st);
  return true;
}

int fstatat(int dirfd, const char *path, struct stat *st, int flags) {
  StatAt s = {flags & AT_SYMLINK_NOFOLLOW ? 0 : LOOKUPFLAGS_SYMLINK_FOLLOW, st};
  return _at(dirfd, path, cb_stat, &s);
}

// shortcut: one user (root, as /etc/passwd says) and no permission bits on FAT: existing means accessible
int faccessat(int dirfd, const char *path, int mode, int flags) {
  (void)mode;
  struct stat st;
  return fstatat(dirfd, path, &st, flags & AT_SYMLINK_NOFOLLOW);
}

int access(const char *path, int mode) { return faccessat(AT_FDCWD, path, mode, 0); }

static bool cb_unlink(int fd, const char *p, size_t n, void *data) {
  int e = *(int *)data & AT_REMOVEDIR ? path_remove_directory(fd, p, n) : path_unlink_file(fd, p, n);
  __wasi_err = e;
  return e == 0;
}

int unlinkat(int dirfd, const char *path, int flags) { return _at(dirfd, path, cb_unlink, &flags); }

static bool cb_mkdir(int fd, const char *p, size_t n, void *data) {
  (void)data;
  int e = path_create_directory(fd, p, n);
  __wasi_err = e;
  return e == 0;
}

int mkdirat(int dirfd, const char *path, mode_t mode) {
  (void)mode;
  return _at(dirfd, path, cb_mkdir, NULL);
}

typedef struct { int oflags; uint64_t rights; int fdflags; uint32_t fd; } OpenAt;

static bool cb_open(int fd, const char *p, size_t n, void *data) {
  OpenAt *o = data;
  int e = path_open(fd, LOOKUPFLAGS_SYMLINK_FOLLOW, p, n, o->oflags, o->rights, o->rights, o->fdflags, &o->fd);
  __wasi_err = e;
  return e == 0;
}

int openat(int dirfd, const char *path, int flags, ...) {
  if (dirfd == AT_FDCWD || path[0] == '/')
    return open(path, flags, 0);
  OpenAt o = {0, ~(uint64_t)0 >> 35, 0, 0};  // every right WASI preview 1 defines (bits 0..28)
  if (flags & O_CREAT) o.oflags |= OFLAGS_CREAT;
  if (flags & O_DIRECTORY) o.oflags |= OFLAGS_DIRECTORY;
  if (flags & O_EXCL) o.oflags |= OFLAGS_EXCL;
  if (flags & O_TRUNC) o.oflags |= OFLAGS_TRUNC;
  if (flags & O_APPEND) o.fdflags |= FDFLAGS_APPEND;
  if ((flags & O_ACCMODE) == O_RDONLY)
    o.rights &= ~(uint64_t)(FD_WRITE | FD_ALLOCATE | FD_FILESTAT_SET_SIZE);
  Fdstat ds;  // no more than the directory passes on, or the runtime refuses the open (notcapable)
  if (fd_fdstat_get(dirfd, &ds) == 0)
    o.rights &= ds.fs_rights_inheriting;
  return _at(dirfd, path, cb_open, &o) == 0 ? (int)o.fd : -1;
}

// rename(), which knows the preopens, for both paths: a dirfd other than AT_FDCWD only with absolute paths
int renameat(int olddirfd, const char *oldpath, int newdirfd, const char *newpath) {
  if ((olddirfd != AT_FDCWD && oldpath[0] != '/') || (newdirfd != AT_FDCWD && newpath[0] != '/')) {
    errno = ENOSYS;
    return -1;
  }
  return rename(oldpath, newpath);
}

static Timestamp ts_ns(const struct timespec *t) { return (Timestamp)t->tv_sec * 1000000000ull + t->tv_nsec; }

static uint16_t ts_flags(const struct timespec *t) {
  uint16_t f = 0;
  if (t == NULL)
    return FSTFLAGS_ATIM_NOW | FSTFLAGS_MTIM_NOW;
  if (t[0].tv_nsec == UTIME_NOW) f |= FSTFLAGS_ATIM_NOW;
  else if (t[0].tv_nsec != UTIME_OMIT) f |= FSTFLAGS_ATIM;
  if (t[1].tv_nsec == UTIME_NOW) f |= FSTFLAGS_MTIM_NOW;
  else if (t[1].tv_nsec != UTIME_OMIT) f |= FSTFLAGS_MTIM;
  return f;
}

typedef struct { const struct timespec *t; int flags; } TimesAt;

static bool cb_times(int fd, const char *p, size_t n, void *data) {
  TimesAt *a = data;
  Timestamp at = a->t ? ts_ns(&a->t[0]) : 0, mt = a->t ? ts_ns(&a->t[1]) : 0;
  int e = path_filestat_set_times(fd, a->flags, p, n, at, mt, ts_flags(a->t));
  __wasi_err = e;
  return e == 0;
}

int utimensat(int dirfd, const char *path, const struct timespec times[2], int flags) {
  TimesAt a = {times, flags & AT_SYMLINK_NOFOLLOW ? 0 : LOOKUPFLAGS_SYMLINK_FOLLOW};
  return _at(dirfd, path, cb_times, &a);
}

int futimens(int fd, const struct timespec times[2]) {
  Timestamp at = times ? ts_ns(&times[0]) : 0, mt = times ? ts_ns(&times[1]) : 0;
  return _wasi_ret(fd_filestat_set_times(fd, at, mt, ts_flags(times)));
}

typedef struct { char *buf; size_t len, used; } LinkAt;

static bool cb_readlink(int fd, const char *p, size_t n, void *data) {
  LinkAt *l = data;
  int e = path_readlink(fd, p, n, l->buf, l->len, &l->used);
  __wasi_err = e;
  return e == 0;
}

ssize_t readlink(const char *restrict path, char *restrict buf, size_t len) {
  LinkAt l = {buf, len, 0};
  return _at(AT_FDCWD, path, cb_readlink, &l) == 0 ? (ssize_t)l.used : -1;
}

int fchmodat(int dirfd, const char *path, mode_t mode, int flags) {
  (void)mode;
  return faccessat(dirfd, path, 0, flags);  // shortcut: FAT keeps no modes; succeeds when the file exists
}
