// ringzero (T194): device numbers, Linux's layout
#pragma once
#define major(d)  ((unsigned)(((d) >> 8) & 0xfff))
#define minor(d)  ((unsigned)(((d) & 0xff) | (((d) >> 12) & 0xfff00)))
#define makedev(ma, mi)  ((dev_t)((((ma) & 0xfff) << 8) | ((mi) & 0xff) | (((mi) & 0xfff00) << 12)))
