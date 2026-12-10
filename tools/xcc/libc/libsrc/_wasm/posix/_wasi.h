// ringzero (T194): shared by the POSIX layer
#pragma once
#include "../wasi.h"
#include "../unistd/_search_preopen.h"

extern int __wasi_err;
int _wasi_errno(int e);
int _wasi_ret(int e);

// resolves (dirfd, path) to a WASI (fd, relative path): a real directory fd is used as is (WASI paths are
// relative to an fd already), AT_FDCWD or an absolute path go through the preopens like open()
typedef bool (*AtCallback)(int fd, const char *path, size_t len, void *data);
int _at(int dirfd, const char *path, AtCallback cb, void *data);
