// ringzero (T194): uname and gethostname from /etc/hostname and /etc/os-release
#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <sys/utsname.h>
#include <unistd.h>

// the first line of a file (or the value after KEY= in it), without the newline and quotes
static void readval(const char *path, const char *key, char *out, size_t n, const char *dflt) {
  char buf[256];
  FILE *fp = fopen(path, "r");
  snprintf(out, n, "%s", dflt);
  if (fp == NULL)
    return;
  size_t kl = key ? strlen(key) : 0;
  while (fgets(buf, sizeof(buf), fp) != NULL) {
    char *v = buf;
    if (key != NULL) {
      if (strncmp(buf, key, kl) != 0 || buf[kl] != '=')
        continue;
      v += kl + 1;
    }
    v[strcspn(v, "\n")] = '\0';
    if (*v == '"') {
      ++v;
      v[strcspn(v, "\"")] = '\0';
    }
    if (*v != '\0')
      snprintf(out, n, "%s", v);
    break;
  }
  fclose(fp);
}

int gethostname(char *name, size_t len) {
  char buf[65];
  readval("/etc/hostname", NULL, buf, sizeof(buf), "ringzero");
  if (strlen(buf) >= len) {
    errno = ENAMETOOLONG;
    return -1;
  }
  strcpy(name, buf);
  return 0;
}

int uname(struct utsname *u) {
  readval("/etc/os-release", "NAME", u->sysname, sizeof(u->sysname), "ringzero");
  gethostname(u->nodename, sizeof(u->nodename));
  readval("/etc/os-release", "VERSION_ID", u->release, sizeof(u->release), "");
  readval("/etc/os-release", "VERSION", u->version, sizeof(u->version), "");
  snprintf(u->machine, sizeof(u->machine), "x86_64");  // the machine ringzero runs on; programs are wasm32
  return 0;
}
