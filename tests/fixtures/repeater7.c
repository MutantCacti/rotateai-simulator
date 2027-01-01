#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

/* 7-channel repeater: reads ax ay az mx my mz p and writes back mx my mz,
 * so a test can check the magnetometer reached the binary in the right slots. */
int main()
{
    float in[7];
    uint8_t flag = 0x01;

    while (fread(in, sizeof(float), 7, stdin) == 7) {
        fwrite(&flag, 1, 1, stdout);
        fwrite(&in[3], sizeof(float), 3, stdout);
        fflush(stdout);
    }
    return 0;
}
