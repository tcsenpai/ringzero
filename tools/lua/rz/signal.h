// T185: signals for Lua built by XCC's wcc: a WASI program gets none, signal() only records the handler
#pragma once
typedef int sig_atomic_t;
typedef void (*sighandler_t)(int);
#define SIG_DFL ((sighandler_t)0)
#define SIG_IGN ((sighandler_t)1)
#define SIG_ERR ((sighandler_t)-1)
#define SIGINT 2
sighandler_t signal(int sig, sighandler_t handler);
