// ringzero (T194): groups from /etc/group (libsrc/_wasm/posix/pwd.c)
#pragma once
#include <sys/types.h>

struct group {
  char *gr_name;
  char *gr_passwd;
  gid_t gr_gid;
  char **gr_mem;
};

struct group *getgrgid(gid_t gid);
struct group *getgrnam(const char *name);
