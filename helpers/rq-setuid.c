/* rq-setuid UID GID PROG [ARG...]: drop supplementary groups, set gid then uid, exec PROG (looked up on PATH).
 * Installed root-owned in every Cathedral task snapshot (busybox's setpriv cannot change ids).
 * Build: gcc -O2 -static -o rq-setuid rq-setuid.c */
#include <errno.h>
#include <grp.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

static int parse_id(const char *text, unsigned long *out) {
    char *end;
    errno = 0;
    *out = strtoul(text, &end, 10);
    return errno == 0 && end != text && *end == '\0' && *out < 0x7fffffffUL;
}

int main(int argc, char **argv) {
    unsigned long uid, gid;
    if (argc < 4 || !parse_id(argv[1], &uid) || !parse_id(argv[2], &gid)) {
        fputs("usage: rq-setuid UID GID PROG [ARG...]\n", stderr);
        return 125;
    }
    if (setgroups(0, NULL) != 0 || setgid((gid_t)gid) != 0 || setuid((uid_t)uid) != 0) {
        perror("rq-setuid");
        return 125;
    }
    if (uid != 0 && setuid(0) == 0) {  /* the drop must be irreversible */
        fputs("rq-setuid: privileges were not dropped\n", stderr);
        return 125;
    }
    execvp(argv[3], argv + 3);
    perror("rq-setuid: exec");
    return 127;
}
