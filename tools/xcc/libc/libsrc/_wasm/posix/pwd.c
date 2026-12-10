// ringzero (T194): users and groups from /etc/passwd and /etc/group; without an entry, uid/gid 0 is root
#include <grp.h>
#include <pwd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char line[512];

// splits line into up to n fields at ':', returns the count
static int fields(char *s, char **f, int n) {
  int i = 0;
  s[strcspn(s, "\n")] = '\0';
  while (i < n) {
    f[i++] = s;
    s = strchr(s, ':');
    if (s == NULL)
      break;
    *s++ = '\0';
  }
  return i;
}

static struct passwd *pw_find(const char *name, uid_t uid) {
  static struct passwd pw;
  static char root[] = "root", x[] = "x", slash[] = "/", sh[] = "/bin/sh";
  FILE *fp = fopen("/etc/passwd", "r");
  if (fp != NULL) {
    while (fgets(line, sizeof(line), fp) != NULL) {
      char *f[7];
      if (fields(line, f, 7) < 7)
        continue;
      if (name != NULL ? strcmp(f[0], name) != 0 : (uid_t)strtoul(f[2], NULL, 10) != uid)
        continue;
      fclose(fp);
      pw = (struct passwd){f[0], f[1], strtoul(f[2], NULL, 10), strtoul(f[3], NULL, 10), f[4], f[5], f[6]};
      return &pw;
    }
    fclose(fp);
  }
  if (name != NULL ? strcmp(name, "root") != 0 : uid != 0)
    return NULL;
  pw = (struct passwd){root, x, 0, 0, root, slash, sh};
  return &pw;
}

struct passwd *getpwuid(uid_t uid) { return pw_find(NULL, uid); }
struct passwd *getpwnam(const char *name) { return pw_find(name, 0); }

static struct group *gr_find(const char *name, gid_t gid) {
  static struct group gr;
  static char root[] = "root", x[] = "x";
  static char *nomem[] = {NULL};
  FILE *fp = fopen("/etc/group", "r");
  if (fp != NULL) {
    while (fgets(line, sizeof(line), fp) != NULL) {
      char *f[4];
      if (fields(line, f, 4) < 3)
        continue;
      if (name != NULL ? strcmp(f[0], name) != 0 : (gid_t)strtoul(f[2], NULL, 10) != gid)
        continue;
      fclose(fp);
      gr = (struct group){f[0], f[1], strtoul(f[2], NULL, 10), nomem};  // shortcut: member lists not parsed
      return &gr;
    }
    fclose(fp);
  }
  if (name != NULL ? strcmp(name, "root") != 0 : gid != 0)
    return NULL;
  gr = (struct group){root, x, 0, nomem};
  return &gr;
}

struct group *getgrgid(gid_t gid) { return gr_find(NULL, gid); }
struct group *getgrnam(const char *name) { return gr_find(name, 0); }

uid_t getuid(void) { return 0; }
uid_t geteuid(void) { return 0; }
gid_t getgid(void) { return 0; }
gid_t getegid(void) { return 0; }
