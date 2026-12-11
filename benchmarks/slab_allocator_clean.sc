#include <stdlib.h>
#include <stdint.h>

typedef struct SlabBlock {
    int id;
    int in_use;
    int* payload;
} SlabBlock;

SlabBlock* slab_alloc_clean(int id, size_t count) {
    if (count == 0 || count > 1024) {
        return NULL;
    }
    SlabBlock* blk = (SlabBlock*)malloc(sizeof(SlabBlock));
    if (blk == NULL) {
        return NULL;
    }
    blk->payload = (int*)calloc(count, sizeof(int));
    if (blk->payload == NULL) {
        free(blk);
        return NULL;
    }
    blk->id = id;
    blk->in_use = 1;
    blk->payload[0] = id;
    return blk;
}

void slab_free_clean(SlabBlock* blk) {
    if (blk == NULL) {
        return;
    }
    free(blk->payload);
    blk->payload = NULL;
    free(blk);
}

int main() {
    SlabBlock* b = slab_alloc_clean(7, 8);
    int res = 0;
    if (b != NULL) {
        res = b->payload[0];
        slab_free_clean(b);
    }
    return res - 7;
}
