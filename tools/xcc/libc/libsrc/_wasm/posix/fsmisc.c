// ringzero (T194): file calls with nothing behind them on ringzero's FAT volume (no owners, modes or links), or
// with a direct WASI call
#include <errno.h>
#include <limits.h>
#include <sys/random.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>
#include <utime.h>
#include <time.h>
#include "_wasi.h"

static mode_t cur_umask = 022;

mode_t umask(mode_t mask) {
  mode_t old = cur_umask;
  cur_umask = mask & 0777;
  return old;
}

// shortcut: FAT keeps no owners or modes; these succeed when the file exists, so cp -p and install work
int chmod(const char *path, mode_t mode) { (void)mode; return access(path, F_OK); }
int fchmod(int fd, mode_t mode) { (void)mode; struct stat st; return fstat(fd, &st); }
int chown(const char *path, uid_t uid, gid_t gid) { (void)uid, (void)gid; return access(path, F_OK); }
int lchown(const char *path, uid_t uid, gid_t gid) { (void)uid, (void)gid; return access(path, F_OK); }
int fchown(int fd, uid_t uid, gid_t gid) { (void)uid, (void)gid; struct stat st; return fstat(fd, &st); }

static int nosys(void) {
  errno = ENOSYS;
  return -1;
}

int symlink(const char *target, const char *path) { (void)target, (void)path; return nosys(); }
int link(const char *oldpath, const char *newpath) { (void)oldpath, (void)newpath; return nosys(); }
int mkfifo(const char *path, mode_t mode) { (void)path, (void)mode; return nosys(); }
int mknod(const char *path, mode_t mode, dev_t dev) { (void)path, (void)mode, (void)dev; return nosys(); }
int fchdir(int fd) { (void)fd; return nosys(); }

int fsync(int fd) { return _wasi_ret(fd_sync(fd)); }
void sync(void) {}
int ftruncate(int fd, off_t length) { return _wasi_ret(fd_filestat_set_size(fd, (uint64_t)length)); }

int truncate(const char *path, off_t length) {
  int fd = open(path, O_WRONLY);
  if (fd < 0)
    return -1;
  int r = ftruncate(fd, length);
  close(fd);
  return r;
}

int utime(const char *path, const struct utimbuf *t) {
  struct timespec ts[2] = {{t ? t->actime : 0, t ? 0 : UTIME_NOW}, {t ? t->modtime : 0, t ? 0 : UTIME_NOW}};
  return utimensat(AT_FDCWD, path, ts, 0);
}

int utimes(const char *path, const struct timeval tv[2]) {
  if (tv == NULL)
    return utimensat(AT_FDCWD, path, NULL, 0);
  struct timespec ts[2] = {{tv[0].tv_sec, tv[0].tv_usec * 1000}, {tv[1].tv_sec, tv[1].tv_usec * 1000}};
  return utimensat(AT_FDCWD, path, ts, 0);
}

int isatty(int fd) {
  Fdstat st;
  if (fd_fdstat_get(fd, &st) != 0) {
    errno = EBADF;
    return 0;
  }
  if (st.fs_filetype == FILETYPE_CHARACTER_DEVICE)
    return 1;
  errno = ENOTTY;
  return 0;
}

char *ttyname(int fd) { return isatty(fd) ? "/dev/console" : NULL; }

int fcntl(int fd, int cmd, ...) {
  (void)fd;
  switch (cmd) {
  case F_GETFD: case F_SETFD: case F_SETFL: return 0;  // no exec: close-on-exec means nothing
  case F_GETFL: return O_RDWR;
  default: return nosys();
  }
}

char *realpath(const char *restrict path, char *restrict resolved) {
  extern ssize_t _canonicalize_path_cwd(char *buf, ssize_t size, const char *path);
  struct stat st;
  if (stat(path, &st) != 0)
    return NULL;
  char buf[PATH_MAX];
  if (_canonicalize_path_cwd(buf, sizeof(buf), path) < 0) {
    errno = ENAMETOOLONG;
    return NULL;
  }
  if (buf[0] != '/') {  // XCC's cwd starts as ".", which is "/" on ringzero
    memmove(buf + 1, buf[0] == '.' && (buf[1] == '/' || buf[1] == '\0') ? buf + 1 : buf, strlen(buf) + 1);
    buf[0] = '/';
  }
  size_t n = strlen(buf);
  if (n > 1 && buf[n - 1] == '/')
    buf[n - 1] = '\0';
  if (resolved == NULL)
    return strdup(buf);
  return strcpy(resolved, buf);
}

char *mkdtemp(char *tmpl) {
  size_t n = strlen(tmpl);
  if (n < 6 || strcmp(tmpl + n - 6, "XXXXXX") != 0) {
    errno = EINVAL;
    return NULL;
  }
  static const char chars[] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
  for (int tries = 0; tries < 100; ++tries) {
    unsigned char r[6];
    getrandom(r, sizeof(r), 0);
    for (int i = 0; i < 6; ++i)
      tmpl[n - 6 + i] = chars[r[i] % (sizeof(chars) - 1)];
    if (mkdir(tmpl, 0700) == 0)
      return tmpl;
    if (errno != EEXIST)
      return NULL;
  }
  return NULL;
}

int fchownat(int dirfd, const char *path, uid_t uid, gid_t gid, int flags) {
  (void)uid, (void)gid;
  return faccessat(dirfd, path, F_OK, flags);
}
int symlinkat(const char *target, int dirfd, const char *path) { (void)target, (void)dirfd, (void)path; return nosys(); }
int linkat(int olddirfd, const char *oldpath, int newdirfd, const char *newpath, int flags) {
  (void)olddirfd, (void)oldpath, (void)newdirfd, (void)newpath, (void)flags;
  return nosys();
}

int creat(const char *path, mode_t mode) { return open(path, O_WRONLY | O_CREAT | O_TRUNC, mode); }

int clock_settime(clockid_t clk_id, const struct timespec *tp) {
  (void)clk_id, (void)tp;
  errno = EPERM;  // the kernel owns the clock
  return -1;
}

int sethostname(const char *name, size_t len) {
  (void)name, (void)len;
  errno = EPERM;  // ringzero's hostname is /etc/hostname: write that file instead
  return -1;
}

int ioctl(int fd, int request, ...) {
  (void)fd, (void)request;
  errno = ENOTTY;  // no terminal requests on WASI
  return -1;
}
