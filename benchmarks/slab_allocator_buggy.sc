#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>

typedef struct SlabBlock {
    int id;
    int in_use;
    void* payload;
    struct SlabBlock* next;
} SlabBlock;

SlabBlock* slab_alloc(int id, size_t payload_bytes, int fail_mode) {
    SlabBlock* blk = (SlabBlock*)malloc(sizeof(SlabBlock));
    if (blk == NULL) {
        return NULL;
    }
    blk->id = id;
    blk->in_use = 1;
    blk->next = NULL;
    blk->payload = malloc(payload_bytes);
    if (blk->payload == NULL) {
        free(blk);
        return NULL;
    }
    if (fail_mode == 1) {
        /* BUG: Early error return leaks both blk and blk->payload */
        return NULL;
    }
    return blk;
}

int slab_teardown(SlabBlock* blk, int double_release) {
    if (blk == NULL) {
        return -1;
    }
    free(blk->payload);
    free(blk);
    if (double_release) {
        /* BUG: Double free & Use-after-free */
        blk->in_use = 0;
        free(blk);
    }
    return 0;
}

int main() {
    SlabBlock* a = slab_alloc(1, 64, 1);
    SlabBlock* b = slab_alloc(2, 64, 0);
    if (b != NULL) {
        slab_teardown(b, 1);
    }
    if (a != NULL) {
        free(a->payload);
        free(a);
    }
    return 0;
}
