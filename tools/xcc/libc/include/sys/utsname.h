// ringzero (T194): uname() reads /etc/hostname and /etc/os-release
#pragma once

struct utsname {
  char sysname[65];
  char nodename[65];
  char release[65];
  char version[65];
  char machine[65];
};

int uname(struct utsname *u);
