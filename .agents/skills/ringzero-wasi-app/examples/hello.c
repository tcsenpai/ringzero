/* A minimal WASI command for ringzero: args, a file round trip under /tmp, the exit status. Builds with wasi-sdk
 * and with XCC's wcc (see ../SKILL.md). */
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
    char line[64] = "";
    FILE *f = fopen("/tmp/hello-c.txt", "w");
    if (!f) { perror("/tmp/hello-c.txt"); return 1; }
    fputs("round trip ok\n", f);
    fclose(f);
    f = fopen("/tmp/hello-c.txt", "r");
    if (!f || !fgets(line, sizeof line, f)) { perror("read back"); return 1; }
    fclose(f);
    printf("hello from C, argc %d, argv[1] %s, %s", argc, argc > 1 ? argv[1] : "-", line);
    return argc == 3 && strcmp(argv[2], "b") == 0 ? 3 : 2; /* `hello a b` exits 3 */
}
