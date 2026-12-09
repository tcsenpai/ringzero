// T185: what Lua needs on top of XCC's stdio.h
#pragma once
#include_next <stdio.h>
#define BUFSIZ 1024
#define _IOFBF 0
#define _IOLBF 1
#define _IONBF 2
#define L_tmpnam 32
FILE *freopen(const char *path, const char *mode, FILE *fp);
int setvbuf(FILE *fp, char *buf, int mode, size_t size);
int ferror(FILE *fp);
void clearerr(FILE *fp);
char *tmpnam(char *s);
