/*
 * Dequantizes raw Q4_K / Q5_K super-blocks with neoncoder's scalar code, for
 * comparison against gguf-py (tools/verify/check_kquants.py).
 * Usage: kquant_dequant q4_k|q5_k in.bin out.bin   (out: native-endian fp32)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "kernels/qk.h"

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s q4_k|q5_k in.bin out.bin\n", argv[0]);
        return 2;
    }
    int five = !strcmp(argv[1], "q5_k");
    if (!five && strcmp(argv[1], "q4_k")) {
        fprintf(stderr, "unknown type %s\n", argv[1]);
        return 2;
    }
    size_t bsz = five ? sizeof(q5k_block_t) : sizeof(q4k_block_t);
    FILE *f = fopen(argv[2], "rb");
    if (!f) {
        perror(argv[2]);
        return 1;
    }
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (len <= 0 || len % (long)bsz) {
        fprintf(stderr, "%s: size %ld is not a multiple of %zu\n", argv[2], len, bsz);
        return 1;
    }
    size_t nb = (size_t)len / bsz;
    unsigned char *blk = malloc((size_t)len);
    float *out = malloc(sizeof(float) * nb * QK_WEIGHTS);
    if (!blk || !out || fread(blk, 1, (size_t)len, f) != (size_t)len) {
        fprintf(stderr, "read failed\n");
        return 1;
    }
    fclose(f);
    for (size_t b = 0; b < nb; b++) {
        if (five)
            q5k_dequant_row((const q5k_block_t *)(blk + b * bsz), QK_WEIGHTS, out + b * QK_WEIGHTS);
        else
            q4k_dequant_row((const q4k_block_t *)(blk + b * bsz), QK_WEIGHTS, out + b * QK_WEIGHTS);
    }
    FILE *o = fopen(argv[3], "wb");
    if (!o || fwrite(out, sizeof(float), nb * QK_WEIGHTS, o) != nb * QK_WEIGHTS) {
        perror(argv[3]);
        return 1;
    }
    fclose(o);
    free(blk);
    free(out);
    return 0;
}
