// ringzero (T194): WASI errno values to Linux errno values (XCC set ENOENT for every failure)
#include <errno.h>

int __wasi_err;  // the last WASI error of a call that tries several preopens

int _wasi_errno(int e) {
  static const unsigned char map[] = {
    0, E2BIG, EACCES, EADDRINUSE, 99, 97, EAGAIN, EALREADY, EBADF, 74, EBUSY, ECANCELED, ECHILD, 103,
    ECONNREFUSED, ECONNRESET, EDEADLK, 89, EDOM, EDQUOT, EEXIST, EFAULT, EFBIG, 113, 43, EILSEQ, EINPROGRESS,
    EINTR, EINVAL, EIO, 106, EISDIR, ELOOP, EMFILE, EMLINK, 90, 72, ENAMETOOLONG, 100, 102, 101, ENFILE, 105,
    ENODEV, ENOENT, ENOEXEC, ENOLCK, 67, ENOMEM, ENOMSG, 92, ENOSPC, ENOSYS, 107, ENOTDIR, ENOTEMPTY, 131,
    ENOTSOCK, ENOTSUP, ENOTTY, ENXIO, EOVERFLOW, 130, EPERM, EPIPE, 71, 93, 91, ERANGE, EROFS, ESPIPE, ESRCH,
    ESTALE, ETIMEDOUT, ETXTBSY, EXDEV, EPERM,  // 76 notcapable: a path outside every preopen
  };
  return (unsigned)e < sizeof(map) ? map[e] : EIO;
}

// sets errno from a WASI result and returns -1 (or 0 for success)
int _wasi_ret(int e) {
  if (e == 0)
    return 0;
  errno = _wasi_errno(e);
  return -1;
}
