// ringzero (T194): the *at() calls
#include <errno.h>
#include <fcntl.h>
#include <string.h>
#include "_wasi.h"

int _at(int dirfd, const char *path, AtCallback cb, void *data) {
  __wasi_err = 44;  // noent, if no preopen matches
  if (dirfd == AT_FDCWD || path[0] == '/')
    return _search_preopen(path, data, (SearchFileCallback)cb) ? 0 : _wasi_ret(__wasi_err);
  return cb(dirfd, path, strlen(path), data) ? 0 : _wasi_ret(__wasi_err);
}
