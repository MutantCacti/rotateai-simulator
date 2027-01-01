#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

/* Consumes every sample and never emits a correction. */
int main()
{
    float in[4];
    uint8_t flag = 0x00;

    while (fread(in, sizeof(float), 4, stdin) == 4) {
        fwrite(&flag, 1, 1, stdout);
        fflush(stdout);
    }
    return 0;
}
