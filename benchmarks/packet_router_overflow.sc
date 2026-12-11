#include <stdlib.h>
#include <stdint.h>
#include <verifier.h>

int route_packet(int len, int flags) {
    if (len <= 0 || len > 64) {
        return -1;
    }
    int* pkt = (int*)malloc(sizeof(int) * 8);
    if (pkt == NULL) {
        return -1;
    }
    if (flags == 42) {
        /* Symbolic branch-guarded memory leak */
        return -2;
    }
    /* Potential spatial buffer overflow when len > 8 */
    pkt[len - 1] = flags;
    free(pkt);
    return 0;
}

int main() {
    int len = __VERIFIER_nondet_int();
    int flags = __VERIFIER_nondet_int();
    return route_packet(len, flags);
}
