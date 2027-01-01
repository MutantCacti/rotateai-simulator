#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

/* Repeater that writes 1 MiB to stderr before its first response, far past
 * a 64 KiB pipe buffer, then reports its arena on exit like a real pipeline.
 * A simulator that leaves stderr undrained until exit deadlocks on it. */
int main()
{
    float in[4];
    uint8_t flag = 0x01;
    char line[1024];
    int first = 1;

    memset(line, 'x', sizeof(line) - 1);
    line[sizeof(line) - 1] = '\n';

    while (fread(in, sizeof(float), 4, stdin) == 4) {
        if (first) {
            for (int i = 0; i < 1024; i++)
                fwrite(line, 1, sizeof(line), stderr);
            first = 0;
        }
        fwrite(&flag, 1, 1, stdout);
        fwrite(in, sizeof(float), 3, stdout);
        fflush(stdout);
    }
    fprintf(stderr, "arena_used_bytes: 4096\n");
    return 0;
}
