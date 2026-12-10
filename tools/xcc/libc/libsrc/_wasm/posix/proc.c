// ringzero (T194): what WASI preview 1 has no way to do: processes, pipes, signals, a shell. The calls exist so
// POSIX programs link; they fail with ENOSYS (signal handlers are only recorded: a WASI program gets no signals)
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>
#include "../wasi.h"

static int nosys(void) {
  errno = ENOSYS;
  return -1;
}

pid_t fork(void) { return nosys(); }
int execv(const char *path, char *const argv[]) { (void)path, (void)argv; return nosys(); }
int execvp(const char *file, char *const argv[]) { (void)file, (void)argv; return nosys(); }
int execve(const char *path, char *const argv[], char *const envp[]) { (void)path, (void)argv, (void)envp; return nosys(); }
int pipe(int fds[2]) { (void)fds; return nosys(); }
int dup(int fd) { (void)fd; return nosys(); }
int dup2(int oldfd, int newfd) { (void)oldfd, (void)newfd; return nosys(); }
pid_t setsid(void) { return nosys(); }
pid_t getpid(void) { return 1; }
pid_t getppid(void) { return 0; }

pid_t wait(int *status) { (void)status; errno = ECHILD; return -1; }
pid_t waitpid(pid_t pid, int *status, int options) { (void)pid, (void)status, (void)options; errno = ECHILD; return -1; }

FILE *popen(const char *command, const char *mode) { (void)command, (void)mode; errno = ENOSYS; return NULL; }
int pclose(FILE *fp) { (void)fp; return nosys(); }

int system(const char *command) { return command == NULL ? 0 : 127 << 8; }  // no shell: "command not found"

_Noreturn void abort(void) {
  fflush(NULL);
  exit(134);  // 128 + SIGABRT, what a shell reports for an aborted program
}

int kill(pid_t pid, int sig) {
  if (pid == 1 && sig == 0)
    return 0;
  if (pid == 1)
    exit(128 + sig);
  errno = ESRCH;
  return -1;
}

int raise(int sig) { return kill(1, sig); }

static void (*handlers[65])(int);

void (*signal(int sig, void (*func)(int)))(int) {
  if (sig <= 0 || sig > 64) {
    errno = EINVAL;
    return SIG_ERR;
  }
  void (*old)(int) = handlers[sig];
  handlers[sig] = func;
  return old;
}

int sigaction(int sig, const struct sigaction *restrict act, struct sigaction *restrict old) {
  if (sig <= 0 || sig > 64) {
    errno = EINVAL;
    return -1;
  }
  if (old != NULL) {
    memset(old, 0, sizeof(*old));
    old->sa_handler = handlers[sig];
  }
  if (act != NULL)
    handlers[sig] = act->sa_handler;
  return 0;
}

int sigemptyset(sigset_t *set) { *set = 0; return 0; }
int sigfillset(sigset_t *set) { *set = ~(sigset_t)0; return 0; }
int sigaddset(sigset_t *set, int sig) { *set |= 1ul << ((sig - 1) & 31); return 0; }
int sigdelset(sigset_t *set, int sig) { *set &= ~(1ul << ((sig - 1) & 31)); return 0; }
int sigismember(const sigset_t *set, int sig) { return (*set >> ((sig - 1) & 31)) & 1; }
int sigprocmask(int how, const sigset_t *restrict set, sigset_t *restrict old) {
  (void)how, (void)set;
  if (old != NULL)
    *old = 0;
  return 0;
}

char *strsignal(int sig) {
  static const char *const names[] = {
    "Unknown signal", "Hangup", "Interrupt", "Quit", "Illegal instruction", "Trace/breakpoint trap", "Aborted",
    "Bus error", "Floating point exception", "Killed", "User defined signal 1", "Segmentation fault",
    "User defined signal 2", "Broken pipe", "Alarm clock", "Terminated",
  };
  return (char *)(sig > 0 && sig < (int)(sizeof(names) / sizeof(*names)) ? names[sig] : names[0]);
}

int execl(const char *path, const char *arg, ...) { (void)path, (void)arg; return nosys(); }
int execlp(const char *file, const char *arg, ...) { (void)file, (void)arg; return nosys(); }
pid_t getpgrp(void) { return 1; }

_Noreturn void _exit(int status) { proc_exit(status); }
_Noreturn void _Exit(int status) { proc_exit(status); }
