#define _POSIX_C_SOURCE 200809L

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../src/tokenizer.h"

static int failures = 0;
static int checks = 0;

#define EXPECT(cond, ...)                 \
    do {                                  \
        checks++;                         \
        if (!(cond)) {                    \
            failures++;                   \
            printf("FAIL: " __VA_ARGS__); \
            printf("\n");                 \
        }                                 \
    } while (0)

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Encodes into a freshly sized buffer; *n receives the count. */
static int32_t *encode(const tok_t *t, const char *s, size_t len, int special, size_t *n) {
    *n = tok_encode(t, s, len, special, NULL, 0);
    if (*n == SIZE_MAX) return NULL;
    int32_t *ids = malloc(sizeof(int32_t) * (*n ? *n : 1));
    size_t again = tok_encode(t, s, len, special, ids, *n);
    if (again != *n) {
        free(ids);
        return NULL;
    }
    return ids;
}

/* Concatenated decode of ids; caller frees. */
static char *decode_all(const tok_t *t, const int32_t *ids, size_t n, size_t *len) {
    size_t total = 0;
    for (size_t i = 0; i < n; i++) total += tok_decode(t, ids[i], NULL, 0);
    char *buf = malloc(total ? total : 1);
    size_t pos = 0;
    for (size_t i = 0; i < n; i++) pos += tok_decode(t, ids[i], buf + pos, total - pos);
    *len = total;
    return buf;
}

static char *nfc_all(const char *s, size_t len, size_t *out_len) {
    size_t n = tok_nfc(s, len, NULL, 0);
    char *buf = malloc(n ? n : 1);
    tok_nfc(s, len, buf, n);
    *out_len = n;
    return buf;
}

static void print_escaped(const char *s, size_t n) {
    putchar('"');
    for (size_t i = 0; i < n && i < 120; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c >= 0x20 && c < 0x7F && c != '"' && c != '\\') putchar(c);
        else printf("\\x%02x", c);
    }
    printf(n > 120 ? "...\"" : "\"");
}

/*
 * What each byte that is never valid UTF-8 (0xC0, 0xC1, 0xF5-0xFF) decodes back
 * to when encoded alone: itself when the vocabulary has a byte token for it;
 * DeepSeek-Coder instead maps those bytes to added tokens (characters U+00C0..U+00FF).
 */
static char byte_back[256][4];
static size_t byte_back_len[256];

static void learn_byte_back(const tok_t *t) {
    for (int b = 0; b < 256; b++) {
        byte_back[b][0] = (char)b;
        byte_back_len[b] = 1;
        if (!(b == 0xC0 || b == 0xC1 || b >= 0xF5)) continue;
        char c = (char)b;
        int32_t id;
        if (tok_encode(t, &c, 1, 0, &id, 1) != 1) continue;
        size_t n = tok_decode(t, id, byte_back[b], sizeof(byte_back[b]));
        byte_back_len[b] = n <= sizeof(byte_back[b]) ? n : 1;
    }
}

/* Text a plain round trip should give back: the NFC form for normalizing tokenizers, else the input with byte_back applied. */
static char *expected_plain(const tok_t *t, const char *s, size_t len, size_t *out_len) {
    if (tok_normalizes(t)) return nfc_all(s, len, out_len);
    char *o = malloc(len * 4 + 1);
    size_t k = 0;
    for (size_t i = 0; i < len; i++) {
        unsigned char b = (unsigned char)s[i];
        memcpy(o + k, byte_back[b], byte_back_len[b]);
        k += byte_back_len[b];
    }
    *out_len = k;
    return o;
}

static int contains(const int32_t *ids, size_t n, int32_t id) {
    for (size_t i = 0; ids && i < n; i++)
        if (ids[i] == id) return 1;
    return 0;
}

static void check_builtin_deepseek(const tok_t *t) {
    EXPECT(tok_bos(t) == 32013 && tok_eos(t) == 32021 && tok_add_bos(t) && !tok_normalizes(t),
           "deepseek-coder bos/eos/add_bos/no normalization");
    EXPECT(tok_special(t, "<|EOT|>") == 32021 && tok_is_special(t, 32021), "<|EOT|> is a control token");
    size_t n;
    int32_t *ids = encode(t, "sch\xc3\xb6n", 6, 0, &n);
    EXPECT(contains(ids, n, 32011), "user-defined added token (\"\xc3\xb6\") matched even without parse_special");
    free(ids);
    const char *eot = "x<|EOT|>";
    ids = encode(t, eot, strlen(eot), 0, &n);
    EXPECT(ids && !contains(ids, n, 32021), "control token not matched without parse_special");
    free(ids);
    ids = encode(t, eot, strlen(eot), 1, &n);
    EXPECT(ids && n >= 2 && ids[n - 1] == 32021, "control token matched with parse_special");
    free(ids);
}

static void check_builtin_glm4(const tok_t *t) {
    EXPECT(!tok_normalizes(t) && !tok_add_bos(t) && tok_eos(t) == 151336 && tok_special(t, "<|user|>") == 151336,
           "glm4: eos is <|user|>, no BOS, no normalization");
    EXPECT(tok_special(t, "[gMASK]") == 151331 && tok_special(t, "<sop>") == 151333 && tok_is_special(t, 151337),
           "glm4 control tokens");
    size_t n;
    const char *s = "[gMASK]<sop><|user|>\nhi<|assistant|>";
    int32_t *ids = encode(t, s, strlen(s), 1, &n);
    EXPECT(ids && n >= 5 && ids[0] == 151331 && ids[1] == 151333 && ids[n - 1] == 151337, "glm4 chat prefix parsed");
    free(ids);
    /* ignore_merges: "12345" splits as 123|45 and each group that is a vocabulary entry is one token. */
    ids = encode(t, "12345", 5, 0, &n);
    EXPECT(ids && n == 2, "digits grouped by three (got %zu tokens)", n);
    free(ids);
}

static void check_builtin(const tok_t *t) {
    if (tok_special(t, "[gMASK]") >= 0) {
        check_builtin_glm4(t);
        return;
    }
    if (!tok_normalizes(t)) {
        check_builtin_deepseek(t);
        return;
    }
    int32_t eos = tok_eos(t);
    EXPECT(tok_special(t, "<|im_end|>") == eos && eos == 151645, "eos is <|im_end|> (%d)", eos);
    EXPECT(tok_special(t, "<|endoftext|>") == 151643, "<|endoftext|> id");
    EXPECT(tok_special(t, "<tool_call>") == 151657, "user-defined added token <tool_call>");
    /* Qwen2.5 pads its vocabulary from 151665, Qwen3 from 151669 (151665-151668 are <tool_response>, </tool_response>, <think>, </think>). */
    EXPECT(tok_special(t, "[PAD151935]") == -1 && !tok_is_special(t, 151935),
           "unused [PAD] entries are not added tokens");
    if (tok_special(t, "<think>") >= 0)
        EXPECT(tok_special(t, "<think>") == 151667 && tok_special(t, "</think>") == 151668 &&
                   tok_special(t, "<tool_response>") == 151665,
               "Qwen3 added tokens <think>, </think>, <tool_response>");
    EXPECT(tok_is_special(t, 151644) && !tok_is_special(t, 100) && !tok_is_special(t, -1) &&
               !tok_is_special(t, tok_n_vocab(t)),
           "tok_is_special bounds");
    size_t len;
    EXPECT(tok_piece(t, -1, &len) == NULL && tok_piece(t, tok_n_vocab(t), &len) == NULL,
           "invalid ids have no piece");
    EXPECT(tok_encode(t, "", 0, 1, NULL, 0) == 0, "empty input gives no tokens");

    const char *chat = "<|im_start|>user\nhi<|im_end|>";
    size_t n;
    int32_t *ids = encode(t, chat, strlen(chat), 1, &n);
    EXPECT(ids && n >= 3 && ids[0] == 151644 && ids[n - 1] == 151645, "chat specials parsed");
    free(ids);
    ids = encode(t, chat, strlen(chat), 0, &n);
    int any_special = 0;
    for (size_t i = 0; ids && i < n; i++) any_special |= tok_is_special(t, ids[i]);
    size_t dl;
    char *back = ids ? decode_all(t, ids, n, &dl) : NULL;
    EXPECT(ids && !any_special && back && dl == strlen(chat) && !memcmp(back, chat, dl),
           "parse_special=0 treats added tokens as text and round-trips");
    free(back);
    free(ids);

    /* A short output buffer gets a prefix of the full result and the full count back. */
    const char *s = "int main(void) { return 0; }";
    int32_t full[64], part[3];
    size_t nf = tok_encode(t, s, strlen(s), 1, full, 64);
    size_t np = tok_encode(t, s, strlen(s), 1, part, 3);
    EXPECT(nf == np && nf > 3 && !memcmp(full, part, sizeof(part)), "truncated output buffer");
    char small[2];
    size_t pl = tok_decode(t, full[1], small, sizeof(small));
    EXPECT(pl == tok_decode(t, full[1], NULL, 0), "tok_decode reports full length past cap");

    /* tok_encode_alloc: empty input, padding, special tokens, and multi-span text. */
    size_t alen = 999;
    int32_t *empty_a = tok_encode_alloc(t, "", 0, 1, 0, 0, &alen);
    EXPECT(empty_a != NULL && alen == 0, "tok_encode_alloc empty input");
    free(empty_a);

    int32_t *empty_pad = tok_encode_alloc(t, "", 0, 1, 2, 3, &alen);
    EXPECT(empty_pad != NULL && alen == 0, "tok_encode_alloc empty input with padding");
    if (empty_pad) {
        for (size_t i = 0; i < 5; i++) empty_pad[i] = (int32_t)i;
        free(empty_pad);
    }

    const char *multi =
        "<|im_start|>system\nyou are helpful<|im_end|>\n<|im_start|>user\nint main() { return 0; }<|im_end|>";
    for (int ps = 0; ps <= 1; ps++) {
        size_t ref_n = 0;
        int32_t *ref = encode(t, multi, strlen(multi), ps, &ref_n);
        size_t pre = 1, suf = 5;
        size_t got_n = 0;
        int32_t *got = tok_encode_alloc(t, multi, strlen(multi), ps, pre, suf, &got_n);
        EXPECT(ref && got && got_n == ref_n && !memcmp(got + pre, ref, ref_n * sizeof(int32_t)),
               "tok_encode_alloc matches tok_encode on multi-span text");
        if (got) {
            got[0] = -1;
            for (size_t i = 0; i < suf; i++) got[pre + got_n + i] = -2;
            free(got);
        }
        free(ref);
    }
}

typedef struct {
    int total, ids_ok, round_ok, nfc_total, nfc_ok, ref_total;
} stats_t;

static const char *category[] = {"code", "whitespace", "numbers", "contractions", "cjk", "emoji",
                                  "combining", "rtl", "chat", "random_unicode", "random_bytes"};
#define NCAT 11

static uint32_t rd32(const unsigned char **p) {
    uint32_t v;
    memcpy(&v, *p, 4);
    *p += 4;
    return v;
}

static void check_corpus(const tok_t *t, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        printf("no corpus at %s (run tools/tokenizer_reference.py); skipping HF comparison\n", path);
        return;
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *buf = malloc((size_t)sz);
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) sz = 0;
    fclose(f);

    stats_t st[NCAT] = {{0}};
    int shown = 0;
    const unsigned char *p = buf, *end = buf + sz;
    while (p < end) {
        uint32_t cat = rd32(&p), len = rd32(&p);
        const char *text = (const char *)p;
        p += len;
        uint32_t nref = rd32(&p);
        int32_t *refc = NULL;
        if (nref != 0xFFFFFFFFu) {
            refc = malloc(sizeof(int32_t) * (nref ? nref : 1));
            memcpy(refc, p, sizeof(int32_t) * nref);
            p += 4 * (size_t)nref;
        }
        uint32_t nnfc = rd32(&p);
        const char *exp_nfc = (const char *)p;
        if (nnfc != 0xFFFFFFFFu) p += nnfc;
        stats_t *s = &st[cat < NCAT ? cat : 0];
        s->total++;

        size_t n, dl, ol;
        int32_t *ids = encode(t, text, len, 1, &n);
        char *back = ids ? decode_all(t, ids, n, &dl) : NULL;
        char *ours_nfc = nfc_all(text, len, &ol);
        /* Expected round trip: the text itself, or for normalizing tokenizers the NFC form of each non-special run. */
        size_t el;
        char *expect = expected_plain(t, text, len, &el);
        int round = back && (cat == 8 ? dl == len && !memcmp(back, text, len)
                                      : dl == el && !memcmp(back, expect, el));
        free(expect);
        s->round_ok += round;
        if (nnfc != 0xFFFFFFFFu) {
            s->nfc_total++;
            s->nfc_ok += ol == nnfc && !memcmp(ours_nfc, exp_nfc, nnfc);
        }
        if (refc) {
            s->ref_total++;
            int same = ids && n == nref && !memcmp(ids, refc, sizeof(int32_t) * n);
            s->ids_ok += same;
            if (!same && shown < 15) {
                shown++;
                printf("MISMATCH [%s] ", category[cat]);
                print_escaped(text, len);
                printf("\n  ours:");
                for (size_t i = 0; ids && i < n && i < 24; i++) printf(" %d", ids[i]);
                printf("\n  hf:  ");
                for (size_t i = 0; i < nref && i < 24; i++) printf(" %d", refc[i]);
                printf("\n");
            }
        }
        free(refc);
        free(ids);
        free(back);
        free(ours_nfc);
    }
    free(buf);

    printf("%-15s %6s %16s %14s %14s\n", "category", "cases", "ids == HF", "round-trip", "NFC == Python");
    for (int c = 0; c < NCAT; c++) {
        stats_t *s = &st[c];
        if (!s->total) continue;
        char ids_col[32], nfc_col[32];
        if (s->ref_total) snprintf(ids_col, sizeof ids_col, "%d/%d", s->ids_ok, s->ref_total);
        else snprintf(ids_col, sizeof ids_col, "n/a");
        if (s->nfc_total) snprintf(nfc_col, sizeof nfc_col, "%d/%d", s->nfc_ok, s->nfc_total);
        else snprintf(nfc_col, sizeof nfc_col, "n/a");
        printf("%-15s %6d %16s %8d/%-5d %14s\n", category[c], s->total, ids_col, s->round_ok, s->total,
               nfc_col);
        EXPECT(s->ids_ok == s->ref_total, "%s: %d of %d differ from HF", category[c],
               s->ref_total - s->ids_ok, s->ref_total);
        EXPECT(s->round_ok == s->total, "%s: %d round-trip failures", category[c], s->total - s->round_ok);
        EXPECT(s->nfc_ok == s->nfc_total, "%s: %d NFC differences", category[c], s->nfc_total - s->nfc_ok);
    }
}

/* Random bytes and damaged UTF-8: must not crash, and must decode back to the NFC of the input. */
static void check_fuzz(const tok_t *t, int rounds) {
    srand(77);
    static const char *seeds[] = {"é\xcc\x81 ﬁ 한국 \xf0\x9f\x91\xa8\xe2\x80\x8d\xf0\x9f\x91\xa9 'll\r\n\t",
                                  "<|im_start|>x<|im_end|>", "\xed\xa0\x80\xf4\x90\x80\x80\xc0\xaf\xe0\x80\x80"};
    int bad = 0;
    for (int r = 0; r < rounds; r++) {
        size_t len = (size_t)(rand() % 300);
        char *s = malloc(len ? len : 1);
        for (size_t i = 0; i < len; i++) s[i] = (char)(rand() % 256);
        if (r % 3 == 0 && len) {
            const char *seed = seeds[rand() % 3];
            size_t sl = strlen(seed);
            for (size_t i = 0; i < len; i++) if (rand() % 4) s[i] = seed[i % sl];
        }
        for (int special = 0; special < 2; special++) {
            size_t n, dl, ol;
            int32_t *ids = encode(t, s, len, special, &n);
            char *back = ids ? decode_all(t, ids, n, &dl) : NULL;
            char *nfc = expected_plain(t, s, len, &ol);
            /* With specials parsed, NFC applies between them; only check exact equality without. */
            if (!special) bad += !back || dl != ol || memcmp(back, nfc, ol);
            else bad += !ids;
            free(ids);
            free(back);
            free(nfc);
        }
        free(s);
    }
    EXPECT(bad == 0, "fuzz: %d of %d inputs failed to round-trip", bad, rounds);
    printf("fuzz: %d random/damaged inputs, both modes, %d failures\n", rounds, bad);
}

static void check_speed(const tok_t *t) {
    FILE *f = fopen("src/tokenizer.c", "rb");
    if (!f) return;
    char *src = malloc(1 << 20);
    size_t n = fread(src, 1, 1 << 20, f);
    fclose(f);
    size_t reps = (8u << 20) / (n ? n : 1);
    char *big = malloc(n * reps);
    for (size_t i = 0; i < reps; i++) memcpy(big + i * n, src, n);
    double t0 = now_sec();
    size_t count = tok_encode(t, big, n * reps, 1, NULL, 0);
    double dt = now_sec() - t0;
    printf("encode: %.1f MB of C source in %.3f s = %.1f MB/s (%.2f bytes/token)\n",
           (double)(n * reps) / 1e6, dt, (double)(n * reps) / 1e6 / dt, (double)(n * reps) / (double)count);
    free(src);
    free(big);

    /*
     * Adversarial inputs (single huge pre-tokens, long combining-mark runs) must
     * encode in linear time. Each is timed at 256 KB and at 1 MB: linear work
     * grows ~4x, quadratic ~16x. Comparing the two, not an absolute limit, keeps
     * the check meaningful on a slow or loaded machine and under sanitizers.
     */
    static const char *units[] = {"!", "a", " ", "\n", "\xcc\x81\xcc\x96", "\xe4\xbd\xa0", "\xff", "'s"};
    static const char *names[] = {"'!' x 1M", "'a' x 1M", "spaces", "newlines", "alternating marks", "CJK",
                                  "invalid bytes", "contractions"};
    for (size_t u = 0; u < sizeof(units) / sizeof(units[0]); u++) {
        size_t ul = strlen(units[u]);
        double d[2];
        size_t c = 0;
        for (int k = 0; k < 2; k++) {
            size_t total = k ? 1u << 20 : 1u << 18;
            char *s = malloc(total + 1);
            s[0] = 'e';
            for (size_t i = 1; i + ul <= total; i += ul) memcpy(s + i, units[u], ul);
            size_t len = total - (total - 1) % ul;
            /* Fastest of 3: a scheduling hiccup only ever adds time, and can't hide quadratic work. */
            d[k] = 1e30;
            for (int rep = 0; rep < 3; rep++) {
                double t1 = now_sec();
                c = tok_encode(t, s, len, 1, NULL, 0);
                double dt = now_sec() - t1;
                if (dt < d[k]) d[k] = dt;
            }
            EXPECT(c != SIZE_MAX, "adversarial input '%s' failed to encode", names[u]);
            free(s);
        }
        printf("  %-18s %8zu tokens in %.3f s (256 KB: %.3f s)\n", names[u], c, d[1], d[0]);
        EXPECT(d[1] < 8.0 * d[0] + 0.05, "adversarial input '%s' scales worse than linear: %.3f s at 256 KB, %.3f s at 1 MB",
               names[u], d[0], d[1]);
    }
}

#define CONCURRENT_THREADS 4
#define CONCURRENT_SAMPLES 3

static const char *const concurrent_samples[CONCURRENT_SAMPLES] = {
    "int main(void) { return 0; }",
    "caf\xc3\xa9 12345 \xf0\x9f\x98\x80",
    "hello\nworld\t  foo",
};

typedef struct {
    const gguf_t *g;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int go;
} concurrent_gate_t;

typedef struct {
    concurrent_gate_t *gate;
    int loaded;
    int32_t n_vocab;
    int32_t *ids[CONCURRENT_SAMPLES];
    size_t n_ids[CONCURRENT_SAMPLES];
    int round_ok[CONCURRENT_SAMPLES];
    char err[256];
} concurrent_worker_t;

static void *concurrent_load_worker(void *arg) {
    concurrent_worker_t *w = arg;
    pthread_mutex_lock(&w->gate->mu);
    while (!w->gate->go) pthread_cond_wait(&w->gate->cv, &w->gate->mu);
    pthread_mutex_unlock(&w->gate->mu);

    tok_t *t = tok_load(w->gate->g, w->err, sizeof(w->err));
    if (!t) return NULL;
    w->loaded = 1;
    w->n_vocab = tok_n_vocab(t);
    for (int s = 0; s < CONCURRENT_SAMPLES; s++) {
        const char *txt = concurrent_samples[s];
        size_t len = strlen(txt);
        w->ids[s] = encode(t, txt, len, 1, &w->n_ids[s]);
        if (w->ids[s]) {
            size_t dl;
            char *back = decode_all(t, w->ids[s], w->n_ids[s], &dl);
            w->round_ok[s] = back && dl == len && !memcmp(back, txt, len);
            free(back);
        }
    }
    tok_free(t);
    return NULL;
}

static void check_concurrent_load(const gguf_t *g) {
    concurrent_gate_t gate = {
        .g = g,
        .mu = PTHREAD_MUTEX_INITIALIZER,
        .cv = PTHREAD_COND_INITIALIZER,
        .go = 0,
    };
    pthread_t th[CONCURRENT_THREADS];
    concurrent_worker_t w[CONCURRENT_THREADS];
    memset(w, 0, sizeof(w));

    int started = 0;
    for (int i = 0; i < CONCURRENT_THREADS; i++) {
        w[i].gate = &gate;
        int rc = pthread_create(&th[i], NULL, concurrent_load_worker, &w[i]);
        EXPECT(rc == 0, "pthread_create %d failed (%d)", i, rc);
        if (rc != 0) break;
        started++;
    }

    pthread_mutex_lock(&gate.mu);
    gate.go = 1;
    pthread_cond_broadcast(&gate.cv);
    pthread_mutex_unlock(&gate.mu);

    for (int i = 0; i < started; i++) pthread_join(th[i], NULL);
    pthread_cond_destroy(&gate.cv);
    pthread_mutex_destroy(&gate.mu);

    for (int i = 0; i < started; i++) {
        EXPECT(w[i].loaded, "thread %d tok_load failed: %s", i, w[i].err);
        if (!w[i].loaded) continue;
        EXPECT(w[i].n_vocab > 0 && w[i].n_vocab == w[0].n_vocab,
               "thread %d n_vocab mismatch (%d vs %d)", i, w[i].n_vocab, w[0].n_vocab);
        for (int s = 0; s < CONCURRENT_SAMPLES; s++) {
            EXPECT(w[i].ids[s] != NULL && w[i].round_ok[s],
                   "thread %d sample %d encode/round-trip failed", i, s);
            if (w[0].ids[s] && w[i].ids[s]) {
                EXPECT(w[i].n_ids[s] == w[0].n_ids[s] &&
                           !memcmp(w[i].ids[s], w[0].ids[s], sizeof(int32_t) * w[0].n_ids[s]),
                       "thread %d sample %d tok_encode mismatch", i, s);
            }
        }
    }
    for (int i = 0; i < started; i++)
        for (int s = 0; s < CONCURRENT_SAMPLES; s++) free(w[i].ids[s]);
}

int main(int argc, char **argv) {
    const char *model = argc > 1 ? argv[1] : "models/qwen2.5-coder-0.5b-q4_0/model.gguf";
    const char *corpus = argc > 2 ? argv[2] : "tests/data/tokenizer_corpus.bin";
    int rounds = argc > 3 ? atoi(argv[3]) : 3000;
    char err[512];
    gguf_t *g = gguf_open(model, err, sizeof(err));
    if (!g) {
        printf("cannot open %s: %s\n", model, err);
        return 1;
    }
    check_concurrent_load(g);
    double t0 = now_sec();
    tok_t *t = tok_load(g, err, sizeof(err));
    double load = now_sec() - t0;
    gguf_close(g);
    if (!t) {
        printf("tok_load: %s\n", err);
        return 1;
    }
    printf("loaded %d tokens in %.1f ms\n", tok_n_vocab(t), load * 1e3);

    learn_byte_back(t);
    check_builtin(t);
    check_corpus(t, corpus);
    check_fuzz(t, rounds);
    if (rounds) check_speed(t);
    tok_free(t);
    printf("%d checks, %d failed\n", checks, failures);
    return failures ? 1 : 0;
}
