#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tokenizer.h"
#include "unicode_tables.h"

#define TOKEN_NORMAL 1
#define TOKEN_CONTROL 3
#define TOKEN_USER_DEFINED 4

/* Invalid UTF-8 bytes travel through normalization and splitting as these values. */
#define RAW_BYTE_BASE 0x110000u

#define HANGUL_S 0xAC00u
#define HANGUL_L 0x1100u
#define HANGUL_V 0x1161u
#define HANGUL_T 0x11A7u
#define HANGUL_LCOUNT 19u
#define HANGUL_VCOUNT 21u
#define HANGUL_TCOUNT 28u
#define HANGUL_NCOUNT (HANGUL_VCOUNT * HANGUL_TCOUNT)
#define HANGUL_SCOUNT (HANGUL_LCOUNT * HANGUL_NCOUNT)

typedef struct {
    uint64_t key; /* merge_key(left, right); 0 marks an empty slot */
    uint32_t rank;
    int32_t merged;
} merge_slot_t;

typedef struct {
    int32_t id;
    uint32_t len;
    const char *text;
    int control; /* control tokens are only matched when parsing special tokens */
} added_t;

enum { PRE_QWEN2, PRE_DEEPSEEK_CODER, PRE_GLM4, PRE_GPT4O };

struct tok {
    int32_t n_vocab;
    char *arena;
    uint32_t *off, *len;
    uint8_t *type;
    int32_t byte_id[256];
    merge_slot_t *merges;
    uint64_t merge_mask;
    added_t *added;
    int n_added;
    uint8_t added_first[256];
    int32_t bos, eos;
    int pre, add_bos;
    /* ignore_merges: a pre-token that is itself a vocabulary entry is emitted whole (GLM-4). */
    int32_t *word_slot;
    uint64_t word_mask;
};

__attribute__((format(printf, 3, 4)))
static void set_err(char *err, size_t errlen, const char *fmt, ...) {
    if (!err || !errlen) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, errlen, fmt, ap);
    va_end(ap);
}

/* GPT-2 byte <-> code point mapping: printable bytes map to themselves, the rest to 256+. */
static uint32_t byte_cp[256];
static int16_t cp_byte[324];
static pthread_once_t map_once = PTHREAD_ONCE_INIT;

static void init_byte_map(void) {
    int n = 0;
    for (int b = 0; b < 256; b++) {
        int printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174);
        byte_cp[b] = printable ? (uint32_t)b : (uint32_t)(256 + n++);
    }
    for (int i = 0; i < 324; i++) cp_byte[i] = -1;
    for (int b = 0; b < 256; b++) cp_byte[byte_cp[b]] = (int16_t)b;
}

static int in_ranges(const uint32_t (*r)[2], size_t n, uint32_t cp) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (cp < r[mid][0]) hi = mid;
        else if (cp > r[mid][1]) lo = mid + 1;
        else return 1;
    }
    return 0;
}

#define COUNT(a) (sizeof(a) / sizeof((a)[0]))

static int is_letter(uint32_t cp) {
    if (cp < 0x80) return (cp | 0x20) >= 'a' && (cp | 0x20) <= 'z';
    return cp < RAW_BYTE_BASE && in_ranges(uc_letter, COUNT(uc_letter), cp);
}

static int is_number(uint32_t cp) {
    if (cp < 0x80) return cp >= '0' && cp <= '9';
    return cp < RAW_BYTE_BASE && in_ranges(uc_number, COUNT(uc_number), cp);
}

static int is_punct(uint32_t cp) { return in_ranges(uc_punct, COUNT(uc_punct), cp); }

static int is_space(uint32_t cp) {
    if (cp < 0x80) return cp == ' ' || (cp >= 0x09 && cp <= 0x0D);
    return cp < RAW_BYTE_BASE && in_ranges(uc_space, COUNT(uc_space), cp);
}

static int ccc(uint32_t cp) {
    if (cp < 0x300 || cp >= RAW_BYTE_BASE) return 0;
    size_t lo = 0, hi = COUNT(uc_ccc);
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (cp < uc_ccc[mid][0]) hi = mid;
        else if (cp > uc_ccc[mid][1]) lo = mid + 1;
        else return (int)uc_ccc[mid][2];
    }
    return 0;
}

static const uint32_t *find_decomp(uint32_t cp) {
    size_t lo = 0, hi = COUNT(uc_decomp);
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (cp < uc_decomp[mid][0]) hi = mid;
        else if (cp > uc_decomp[mid][0]) lo = mid + 1;
        else return uc_decomp[mid];
    }
    return NULL;
}

static uint32_t compose_pair(uint32_t a, uint32_t b) {
    if (a >= HANGUL_L && a < HANGUL_L + HANGUL_LCOUNT && b >= HANGUL_V && b < HANGUL_V + HANGUL_VCOUNT)
        return HANGUL_S + ((a - HANGUL_L) * HANGUL_VCOUNT + (b - HANGUL_V)) * HANGUL_TCOUNT;
    if (a >= HANGUL_S && a < HANGUL_S + HANGUL_SCOUNT && (a - HANGUL_S) % HANGUL_TCOUNT == 0 &&
        b > HANGUL_T && b < HANGUL_T + HANGUL_TCOUNT)
        return a + (b - HANGUL_T);
    size_t lo = 0, hi = COUNT(uc_compose);
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        const uint32_t *e = uc_compose[mid];
        if (a < e[0] || (a == e[0] && b < e[1])) hi = mid;
        else if (a > e[0] || b > e[1]) lo = mid + 1;
        else return e[2];
    }
    return 0;
}

/* Worst case expansion of one code point under canonical decomposition. */
#define MAX_DECOMP 4

static size_t decompose(uint32_t cp, uint32_t *out) {
    if (cp >= HANGUL_S && cp < HANGUL_S + HANGUL_SCOUNT) {
        uint32_t s = cp - HANGUL_S;
        out[0] = HANGUL_L + s / HANGUL_NCOUNT;
        out[1] = HANGUL_V + (s % HANGUL_NCOUNT) / HANGUL_TCOUNT;
        if (s % HANGUL_TCOUNT == 0) return 2;
        out[2] = HANGUL_T + s % HANGUL_TCOUNT;
        return 3;
    }
    const uint32_t *d = cp >= 0xC0 && cp < RAW_BYTE_BASE ? find_decomp(cp) : NULL;
    if (!d) {
        out[0] = cp;
        return 1;
    }
    size_t n = decompose(d[1], out);
    if (d[2]) out[n++] = d[2];
    return n;
}

/* Stable sort by combining class; counting sort keeps long runs linear. */
static void sort_run(uint32_t *run, size_t n, uint32_t *scratch) {
    if (n < 2) return;
    if (n <= 16) {
        for (size_t i = 1; i < n; i++) {
            uint32_t v = run[i];
            int c = ccc(v);
            size_t j = i;
            while (j > 0 && ccc(run[j - 1]) > c) {
                run[j] = run[j - 1];
                j--;
            }
            run[j] = v;
        }
        return;
    }
    size_t start[257] = {0};
    for (size_t i = 0; i < n; i++) start[ccc(run[i]) + 1]++;
    for (int c = 0; c < 256; c++) start[c + 1] += start[c];
    for (size_t i = 0; i < n; i++) scratch[start[ccc(run[i])]++] = run[i];
    memcpy(run, scratch, n * sizeof(uint32_t));
}

/* In-place NFC over n code points (buffer must hold n * MAX_DECOMP); returns the new length. */
static size_t nfc(uint32_t *cps, size_t n, uint32_t *tmp) {
    int simple = 1;
    for (size_t i = 0; i < n && simple; i++) simple = cps[i] < 0x300 || cps[i] >= RAW_BYTE_BASE;
    if (simple) return n;

    size_t m = 0;
    for (size_t i = 0; i < n; i++) m += decompose(cps[i], tmp + m);
    /* cps is free until composition writes it back, so it serves as sort scratch. */

    /* Canonical ordering: stable sort of each run of non-starters by combining class. */
    for (size_t i = 0; i < m;) {
        if (!ccc(tmp[i])) {
            i++;
            continue;
        }
        size_t j = i;
        while (j < m && ccc(tmp[j])) j++;
        sort_run(tmp + i, j - i, cps);
        i = j;
    }

    size_t out = 0;
    long starter = -1;
    int last_cc = 0;
    for (size_t i = 0; i < m; i++) {
        uint32_t c = tmp[i];
        int cc = ccc(c);
        if (starter >= 0) {
            int adjacent = (long)out - 1 == starter;
            if (adjacent || (last_cc != 0 && last_cc < cc)) {
                uint32_t comp = compose_pair(cps[starter], c);
                if (comp) {
                    cps[starter] = comp;
                    continue;
                }
            }
        }
        if (cc == 0) starter = (long)out;
        last_cc = cc;
        cps[out++] = c;
    }
    return out;
}

/* Decodes UTF-8; bytes that don't start a valid sequence become RAW_BYTE_BASE + byte. */
static size_t utf8_decode(const uint8_t *s, size_t n, uint32_t *out) {
    size_t i = 0, k = 0;
    while (i < n) {
        uint8_t b = s[i];
        uint32_t cp;
        size_t need;
        if (b < 0x80) {
            out[k++] = b;
            i++;
            continue;
        } else if (b >= 0xC2 && b <= 0xDF) {
            cp = b & 0x1F;
            need = 1;
        } else if (b >= 0xE0 && b <= 0xEF) {
            cp = b & 0x0F;
            need = 2;
        } else if (b >= 0xF0 && b <= 0xF4) {
            cp = b & 0x07;
            need = 3;
        } else {
            out[k++] = RAW_BYTE_BASE + b;
            i++;
            continue;
        }
        int ok = i + need < n;
        for (size_t j = 1; ok && j <= need; j++) {
            if ((s[i + j] & 0xC0) != 0x80) ok = 0;
            else cp = (cp << 6) | (s[i + j] & 0x3F);
        }
        if (ok && need == 2 && (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF))) ok = 0;
        if (ok && need == 3 && (cp < 0x10000 || cp > 0x10FFFF)) ok = 0;
        if (!ok) {
            out[k++] = RAW_BYTE_BASE + b;
            i++;
            continue;
        }
        out[k++] = cp;
        i += need + 1;
    }
    return k;
}

static size_t utf8_encode(uint32_t cp, uint8_t *out) {
    if (cp >= RAW_BYTE_BASE) {
        out[0] = (uint8_t)(cp - RAW_BYTE_BASE);
        return 1;
    }
    if (cp < 0x80) {
        out[0] = (uint8_t)cp;
        return 1;
    }
    if (cp < 0x800) {
        out[0] = (uint8_t)(0xC0 | (cp >> 6));
        out[1] = (uint8_t)(0x80 | (cp & 0x3F));
        return 2;
    }
    if (cp < 0x10000) {
        out[0] = (uint8_t)(0xE0 | (cp >> 12));
        out[1] = (uint8_t)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (uint8_t)(0x80 | (cp & 0x3F));
        return 3;
    }
    out[0] = (uint8_t)(0xF0 | (cp >> 18));
    out[1] = (uint8_t)(0x80 | ((cp >> 12) & 0x3F));
    out[2] = (uint8_t)(0x80 | ((cp >> 6) & 0x3F));
    out[3] = (uint8_t)(0x80 | (cp & 0x3F));
    return 4;
}

static uint32_t fold_ascii(uint32_t cp) {
    if (cp >= 'A' && cp <= 'Z') return cp | 0x20;
    for (size_t i = 0; i < COUNT(uc_fold_extra); i++)
        if (cp == uc_fold_extra[i][0]) return uc_fold_extra[i][1];
    return cp;
}

/*
 * Length of the pre-token starting at i, following the Qwen2 split pattern
 * (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
 * with leftmost-first alternation and backtracking resolved by hand. GLM-4
 * uses the same pattern with \p{N}{1,3} (max_digits = 3).
 */
static size_t pretoken_len(const uint32_t *c, size_t n, size_t i, size_t max_digits) {
    uint32_t c0 = c[i];
    if (c0 == '\'' && i + 1 < n) {
        uint32_t a = fold_ascii(c[i + 1]);
        if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
        if (i + 2 < n) {
            uint32_t b = fold_ascii(c[i + 2]);
            if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return 3;
        }
    }
    size_t j;
    if (is_letter(c0) ||
        (c0 != '\r' && c0 != '\n' && !is_number(c0) && i + 1 < n && is_letter(c[i + 1]))) {
        j = i + 1;
        while (j < n && is_letter(c[j])) j++;
        return j - i;
    }
    if (is_number(c0)) {
        j = i + 1;
        while (j < n && j - i < max_digits && is_number(c[j])) j++;
        return j - i;
    }

    j = i + (c0 == ' ');
    if (j < n && !is_space(c[j]) && !is_letter(c[j]) && !is_number(c[j])) {
        while (j < n && !is_space(c[j]) && !is_letter(c[j]) && !is_number(c[j])) j++;
        while (j < n && (c[j] == '\r' || c[j] == '\n')) j++;
        return j - i;
    }

    size_t e = i;
    size_t last_nl = 0;
    int have_nl = 0;
    while (e < n && is_space(c[e])) {
        if (c[e] == '\r' || c[e] == '\n') {
            last_nl = e;
            have_nl = 1;
        }
        e++;
    }
    if (have_nl) return last_nl + 1 - i;
    if (e == n || e - i < 2) return e - i;
    return e - i - 1;
}

static size_t gpt4o_pretoken_len(const uint32_t *c, size_t n, size_t i) {
    uint32_t c0 = c[i];
    size_t j;
    if (is_letter(c0) ||
        (c0 != '\r' && c0 != '\n' && !is_number(c0) && i + 1 < n && is_letter(c[i + 1]))) {
        j = i + 1;
        while (j < n && is_letter(c[j])) j++;
        if (j + 1 < n && c[j] == '\'') {
            uint32_t a = fold_ascii(c[j + 1]);
            if (a == 's' || a == 't' || a == 'm' || a == 'd') {
                j += 2;
            } else if (j + 2 < n) {
                uint32_t b = fold_ascii(c[j + 2]);
                if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) j += 3;
            }
        }
        return j - i;
    }
    if (is_number(c0)) {
        j = i + 1;
        while (j < n && j - i < 3 && is_number(c[j])) j++;
        return j - i;
    }

    j = i + (c0 == ' ');
    if (j < n && !is_space(c[j]) && !is_letter(c[j]) && !is_number(c[j])) {
        while (j < n && !is_space(c[j]) && !is_letter(c[j]) && !is_number(c[j])) j++;
        while (j < n && (c[j] == '\r' || c[j] == '\n' || c[j] == '/')) j++;
        return j - i;
    }

    size_t e = i;
    size_t last_nl = 0;
    int have_nl = 0;
    while (e < n && is_space(c[e])) {
        if (c[e] == '\r' || c[e] == '\n') {
            last_nl = e;
            have_nl = 1;
        }
        e++;
    }
    if (have_nl) return last_nl + 1 - i;
    if (e == n || e - i < 2) return e - i;
    return e - i - 1;
}

static uint64_t hash64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

/* Top bit set so the pair (0, 0) can't collide with the empty-slot marker. */
static uint64_t merge_key(int32_t a, int32_t b) {
    return (1ULL << 63) | ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
}

static const merge_slot_t *find_merge(const tok_t *t, int32_t a, int32_t b) {
    uint64_t key = merge_key(a, b);
    for (uint64_t h = hash64(key) & t->merge_mask;; h = (h + 1) & t->merge_mask) {
        if (t->merges[h].key == key) return &t->merges[h];
        if (!t->merges[h].key) return NULL;
    }
}

typedef struct {
    uint32_t rank;
    int32_t pos;
    int32_t left, right;
} heap_t;

static int heap_less(const heap_t *a, const heap_t *b) {
    return a->rank < b->rank || (a->rank == b->rank && a->pos < b->pos);
}

static void heap_push(heap_t *h, size_t *n, heap_t v) {
    size_t i = (*n)++;
    while (i > 0) {
        size_t p = (i - 1) / 2;
        if (!heap_less(&v, &h[p])) break;
        h[i] = h[p];
        i = p;
    }
    h[i] = v;
}

static heap_t heap_pop(heap_t *h, size_t *n) {
    heap_t top = h[0], v = h[--*n];
    size_t i = 0;
    for (;;) {
        size_t l = 2 * i + 1, r = l + 1, m = i;
        const heap_t *best = &v;
        if (l < *n && heap_less(&h[l], best)) { m = l; best = &h[l]; }
        if (r < *n && heap_less(&h[r], best)) { m = r; best = &h[r]; }
        if (m == i) break;
        h[i] = h[m];
        i = m;
    }
    if (*n) h[i] = v;
    return top;
}

typedef struct {
    int32_t *id, *prev, *next;
    heap_t *heap;
    uint8_t *bytes;
    size_t cap;
} bpe_scratch_t;

/* Grows scratch to hold a pre-token of nb bytes; each merge pushes at most 2 heap entries. */
static int scratch_reserve(bpe_scratch_t *s, size_t nb) {
    if (nb <= s->cap) return 1;
    size_t cap = nb * 2;
    int32_t *id = realloc(s->id, sizeof(int32_t) * cap);
    if (id) s->id = id;
    int32_t *pv = realloc(s->prev, sizeof(int32_t) * cap);
    if (pv) s->prev = pv;
    int32_t *nx = realloc(s->next, sizeof(int32_t) * cap);
    if (nx) s->next = nx;
    heap_t *hp = realloc(s->heap, sizeof(heap_t) * cap * 3);
    if (hp) s->heap = hp;
    uint8_t *by = realloc(s->bytes, cap);
    if (by) s->bytes = by;
    if (!id || !pv || !nx || !hp || !by) return 0;
    s->cap = cap;
    return 1;
}

static void try_push(const tok_t *t, bpe_scratch_t *s, size_t *hn, int32_t pos) {
    int32_t nx = s->next[pos];
    if (nx < 0) return;
    const merge_slot_t *m = find_merge(t, s->id[pos], s->id[nx]);
    if (m) heap_push(s->heap, hn, (heap_t){m->rank, pos, s->id[pos], s->id[nx]});
}

/* Merges the byte tokens of one pre-token by rank (lowest first, leftmost on ties). */
static uint64_t hash_bytes(const char *p, uint64_t n);

static int32_t word_id(const tok_t *t, const uint8_t *bytes, size_t nb) {
    for (uint64_t h = hash_bytes((const char *)bytes, nb) & t->word_mask;; h = (h + 1) & t->word_mask) {
        int32_t id = t->word_slot[h];
        if (id < 0 || (t->len[id] == nb && memcmp(t->arena + t->off[id], bytes, nb) == 0)) return id;
    }
}

typedef struct {
    int32_t *buf;
    size_t cap;
    size_t count;
    size_t offset;
    int alloc;
    int oom;
} tok_out_t;

static void emit_tok(tok_out_t *o, int32_t id) {
    if (o->alloc) {
        if (o->oom) return;
        if (o->count > SIZE_MAX - o->offset) {
            o->oom = 1;
            return;
        }
        size_t idx = o->offset + o->count;
        if (idx >= o->cap) {
            size_t new_cap = o->cap ? o->cap * 2 : 64;
            if (new_cap <= idx) new_cap = idx + 64;
            if (new_cap > SIZE_MAX / sizeof(int32_t)) {
                o->oom = 1;
                return;
            }
            int32_t *nb = realloc(o->buf, sizeof(int32_t) * new_cap);
            if (!nb) {
                o->oom = 1;
                return;
            }
            o->buf = nb;
            o->cap = new_cap;
        }
        o->buf[idx] = id;
        o->count++;
    } else {
        if (o->count < o->cap) o->buf[o->count] = id;
        o->count++;
    }
}

static void bpe(const tok_t *t, const uint8_t *bytes, size_t nb, bpe_scratch_t *s,
                tok_out_t *o) {
    int32_t whole = t->word_slot && nb > 1 ? word_id(t, bytes, nb) : -1;
    if (whole >= 0) {
        emit_tok(o, whole);
        return;
    }
    if (nb == 1) {
        emit_tok(o, t->byte_id[bytes[0]]);
        return;
    }
    for (size_t i = 0; i < nb; i++) {
        s->id[i] = t->byte_id[bytes[i]];
        s->prev[i] = (int32_t)i - 1;
        s->next[i] = i + 1 < nb ? (int32_t)i + 1 : -1;
    }
    size_t hn = 0;
    for (size_t i = 0; i + 1 < nb; i++) try_push(t, s, &hn, (int32_t)i);
    while (hn) {
        heap_t top = heap_pop(s->heap, &hn);
        int32_t l = top.pos, r = s->next[l];
        if (s->id[l] < 0 || r < 0 || s->id[l] != top.left || s->id[r] != top.right) continue;
        s->id[l] = find_merge(t, top.left, top.right)->merged;
        s->id[r] = -1;
        s->next[l] = s->next[r];
        if (s->next[r] >= 0) s->prev[s->next[r]] = l;
        if (s->prev[l] >= 0) try_push(t, s, &hn, s->prev[l]);
        try_push(t, s, &hn, l);
    }
    for (int32_t i = 0; i >= 0; i = s->next[i]) {
        emit_tok(o, s->id[i]);
    }
}

static int is_cjk(uint32_t cp) {
    return (cp >= 0x4E00 && cp <= 0x9FA5) || (cp >= 0x0800 && cp <= 0x4E00) || (cp >= 0xAC00 && cp <= 0xD7FF);
}

/* Isolated split by "\s?CLASS+" inside [a, b): each match becomes its own piece. */
static void cut_runs(const uint32_t *c, size_t a, size_t b, uint8_t *cut, int (*cls)(uint32_t), int space) {
    for (size_t p = a; p < b;) {
        size_t s = p;
        if (space && is_space(c[p]) && p + 1 < b && cls(c[p + 1])) p++;
        if (!cls(c[p])) {
            p = s + 1;
            continue;
        }
        while (p < b && cls(c[p])) p++;
        cut[s] = cut[p] = 1;
    }
}

/*
 * DeepSeek-Coder pre-tokenizer: a sequence of isolated splits, each applied
 * within the pieces of the previous one: [\r\n], \s?\p{L}+, \s?\p{P}+, a
 * CJK/Hangul range run, then every numeric character on its own. Marks piece
 * boundaries in cut[0..n].
 */
static void deepseek_cuts(const uint32_t *c, size_t n, uint8_t *cut) {
    memset(cut, 0, n + 1);
    cut[0] = cut[n] = 1;
    for (int step = 0; step < 5; step++) {
        for (size_t a = 0; a < n;) {
            size_t b = a + 1;
            while (!cut[b]) b++;
            switch (step) {
            case 0:
                for (size_t p = a; p < b; p++)
                    if (c[p] == '\r' || c[p] == '\n') cut[p] = cut[p + 1] = 1;
                break;
            case 1: cut_runs(c, a, b, cut, is_letter, 1); break;
            case 2: cut_runs(c, a, b, cut, is_punct, 1); break;
            case 3: cut_runs(c, a, b, cut, is_cjk, 0); break;
            default:
                for (size_t p = a; p < b; p++)
                    if (is_number(c[p])) cut[p] = cut[p + 1] = 1;
            }
            a = b;
        }
    }
}

/* Tokenizes text with no added tokens in it. Returns 0 on allocation failure. */
static int encode_plain(const tok_t *t, const uint8_t *text, size_t len,
                        bpe_scratch_t *s, tok_out_t *o) {
    if (!len) return 1;
    uint32_t *cps = malloc(sizeof(uint32_t) * len * MAX_DECOMP);
    uint32_t *tmp = malloc(sizeof(uint32_t) * len * MAX_DECOMP);
    uint8_t *cut = t->pre == PRE_DEEPSEEK_CODER ? malloc(len + 1) : NULL;
    int ok = cps && tmp && (t->pre != PRE_DEEPSEEK_CODER || cut);
    if (ok) {
        size_t n = utf8_decode(text, len, cps);
        /* Qwen2's tokenizer NFC-normalizes; DeepSeek-Coder's has no normalizer. */
        if (t->pre == PRE_QWEN2) n = nfc(cps, n, tmp);
        else if (t->pre == PRE_DEEPSEEK_CODER) deepseek_cuts(cps, n, cut);
        for (size_t i = 0; i < n && ok;) {
            size_t k, nb = 0;
            if (t->pre != PRE_DEEPSEEK_CODER) {
                k = t->pre == PRE_GPT4O ? gpt4o_pretoken_len(cps, n, i)
                                        : pretoken_len(cps, n, i, t->pre == PRE_GLM4 ? 3 : 1);
            } else {
                k = 1;
                while (!cut[i + k]) k++;
            }
            if (!(ok = scratch_reserve(s, k * 4))) break;
            for (size_t j = i; j < i + k; j++) nb += utf8_encode(cps[j], s->bytes + nb);
            bpe(t, s->bytes, nb, s, o);
            if (o->oom) {
                ok = 0;
                break;
            }
            i += k;
        }
    }
    free(cps); free(tmp); free(cut);
    return ok;
}

static const added_t *match_added(const tok_t *t, const uint8_t *p, size_t remaining, int parse_special) {
    if (!t->added_first[p[0]]) return NULL;
    for (int i = 0; i < t->n_added; i++) {
        const added_t *a = &t->added[i];
        if ((parse_special || !a->control) && a->len <= remaining && memcmp(p, a->text, a->len) == 0) return a;
    }
    return NULL;
}

static int encode_spans(const tok_t *t, const char *text, size_t len, int parse_special,
                        tok_out_t *o) {
    const uint8_t *p = (const uint8_t *)text;
    bpe_scratch_t s = {0};
    size_t start = 0;
    int ok = 1;
    /* User-defined added tokens are always matched (as Hugging Face does); control tokens only on request. */
    for (size_t i = 0; i < len;) {
        const added_t *a = match_added(t, p + i, len - i, parse_special);
        if (!a) {
            i++;
            continue;
        }
        if (!encode_plain(t, p + start, i - start, &s, o)) {
            ok = 0;
            break;
        }
        emit_tok(o, a->id);
        if (o->oom) {
            ok = 0;
            break;
        }
        i += a->len;
        start = i;
    }
    if (ok && !encode_plain(t, p + start, len - start, &s, o)) ok = 0;
    free(s.id); free(s.prev); free(s.next); free(s.heap); free(s.bytes);
    return ok;
}

size_t tok_encode(const tok_t *t, const char *text, size_t len, int parse_special,
                  int32_t *out, size_t max_out) {
    tok_out_t o = {.buf = out, .cap = max_out};
    return encode_spans(t, text, len, parse_special, &o) ? o.count : SIZE_MAX;
}

int32_t *tok_encode_alloc(const tok_t *t, const char *text, size_t len, int parse_special,
                          size_t prefix_pad, size_t suffix_pad, size_t *out_len) {
    size_t max_ids = SIZE_MAX / sizeof(int32_t);
    if (prefix_pad > max_ids || suffix_pad > max_ids - prefix_pad) return NULL;
    tok_out_t o = {.offset = prefix_pad, .alloc = 1};
    if (!encode_spans(t, text, len, parse_special, &o) || o.oom) {
        free(o.buf);
        return NULL;
    }
    if (o.count > max_ids - prefix_pad - suffix_pad) {
        free(o.buf);
        return NULL;
    }
    size_t need = prefix_pad + o.count + suffix_pad;
    if (need == 0) need = 1;
    if (o.cap < need) {
        int32_t *nb = realloc(o.buf, sizeof(int32_t) * need);
        if (!nb) {
            free(o.buf);
            return NULL;
        }
        o.buf = nb;
    }
    if (out_len) *out_len = o.count;
    return o.buf;
}

size_t tok_nfc(const char *text, size_t len, char *out, size_t cap) {
    uint32_t *cps = malloc(sizeof(uint32_t) * (len ? len : 1) * MAX_DECOMP);
    uint32_t *tmp = malloc(sizeof(uint32_t) * (len ? len : 1) * MAX_DECOMP);
    if (!cps || !tmp) {
        free(cps); free(tmp);
        return SIZE_MAX;
    }
    size_t n = nfc(cps, utf8_decode((const uint8_t *)text, len, cps), tmp), total = 0;
    for (size_t i = 0; i < n; i++) {
        uint8_t b[4];
        size_t k = utf8_encode(cps[i], b);
        for (size_t j = 0; j < k; j++, total++)
            if (total < cap) out[total] = (char)b[j];
    }
    free(cps); free(tmp);
    return total;
}

/* Token string -> id map used only while loading (merges are given as strings). */
typedef struct {
    const gguf_str_t *strs;
    int32_t *slot;
    uint64_t mask;
} str_map_t;

static uint64_t hash_bytes(const char *p, uint64_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (uint64_t i = 0; i < n; i++) {
        h ^= (uint8_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static int32_t map_get(const str_map_t *m, const char *p, uint64_t n) {
    for (uint64_t h = hash_bytes(p, n) & m->mask;; h = (h + 1) & m->mask) {
        int32_t id = m->slot[h];
        if (id < 0) return -1;
        if (m->strs[id].len == n && memcmp(m->strs[id].ptr, p, n) == 0) return id;
    }
}

static void map_put(str_map_t *m, int32_t id) {
    uint64_t h = hash_bytes(m->strs[id].ptr, m->strs[id].len) & m->mask;
    while (m->slot[h] >= 0) h = (h + 1) & m->mask;
    m->slot[h] = id;
}

static uint64_t pow2_at_least(uint64_t n) {
    uint64_t c = 1;
    while (c < n) c <<= 1;
    return c;
}

static int cmp_added(const void *a, const void *b) {
    const added_t *x = a, *y = b;
    return x->len < y->len ? 1 : x->len > y->len ? -1 : 0;
}

tok_t *tok_load(const gguf_t *g, char *err, size_t errlen) {
    pthread_once(&map_once, init_byte_map);
    gguf_str_t model;
    if (!gguf_get_str(g, "tokenizer.ggml.model", &model) || !gguf_str_eq(model, "gpt2")) {
        set_err(err, errlen, "tokenizer.ggml.model is not \"gpt2\"");
        return NULL;
    }
    gguf_str_t pre;
    int pre_kind;
    if (gguf_get_str(g, "tokenizer.ggml.pre", &pre) && gguf_str_eq(pre, "qwen2")) pre_kind = PRE_QWEN2;
    else if (gguf_get_str(g, "tokenizer.ggml.pre", &pre) && gguf_str_eq(pre, "deepseek-coder")) pre_kind = PRE_DEEPSEEK_CODER;
    else if (gguf_get_str(g, "tokenizer.ggml.pre", &pre) && gguf_str_eq(pre, "glm4")) pre_kind = PRE_GLM4;
    else if (gguf_get_str(g, "tokenizer.ggml.pre", &pre) && gguf_str_eq(pre, "gpt-4o")) pre_kind = PRE_GPT4O;
    else {
        set_err(err, errlen, "unsupported pre-tokenizer (supported: \"qwen2\", \"deepseek-coder\", \"glm4\", \"gpt-4o\")");
        return NULL;
    }
    const gguf_kv_t *tk = gguf_find_kv(g, "tokenizer.ggml.tokens");
    const gguf_kv_t *ty = gguf_find_kv(g, "tokenizer.ggml.token_type");
    const gguf_kv_t *mg = gguf_find_kv(g, "tokenizer.ggml.merges");
    if (!tk || tk->type != GGUF_VAL_ARRAY || tk->arr_type != GGUF_VAL_STRING || !tk->count ||
        tk->count > INT32_MAX || !ty || ty->type != GGUF_VAL_ARRAY ||
        ty->arr_type != GGUF_VAL_INT32 || ty->count != tk->count || !mg ||
        mg->type != GGUF_VAL_ARRAY || mg->arr_type != GGUF_VAL_STRING) {
        set_err(err, errlen, "missing or malformed tokenizer.ggml.tokens/token_type/merges");
        return NULL;
    }

    uint32_t *cpbuf = NULL;
    tok_t *t = calloc(1, sizeof(*t));
    if (!t) goto oom;
    int32_t nv = (int32_t)tk->count;
    t->n_vocab = nv;
    t->pre = pre_kind;
    {
        const gguf_kv_t *ab = gguf_find_kv(g, "tokenizer.ggml.add_bos_token");
        t->add_bos = ab && ab->type == GGUF_VAL_BOOL && ab->data[0];
    }
    t->off = malloc(sizeof(uint32_t) * (size_t)nv);
    t->len = malloc(sizeof(uint32_t) * (size_t)nv);
    t->type = malloc((size_t)nv);
    uint64_t total = 0, longest = 1;
    for (int32_t i = 0; i < nv; i++) {
        total += tk->strs[i].len;
        if (tk->strs[i].len > longest) longest = tk->strs[i].len;
    }
    if (total > UINT32_MAX) {
        set_err(err, errlen, "vocabulary too large");
        tok_free(t);
        return NULL;
    }
    t->arena = malloc(total ? total : 1);
    cpbuf = malloc(sizeof(uint32_t) * longest);
    if (!t->off || !t->len || !t->type || !t->arena || !cpbuf) goto oom;

    uint32_t pos = 0;
    for (int32_t i = 0; i < nv; i++) {
        int32_t tv;
        memcpy(&tv, ty->data + 4 * (size_t)i, 4);
        t->type[i] = (uint8_t)(tv >= 0 && tv < 256 ? tv : 0);
        const gguf_str_t s = tk->strs[i];
        t->off[i] = pos;
        int raw = t->type[i] == TOKEN_CONTROL || t->type[i] == TOKEN_USER_DEFINED;
        uint32_t start = pos;
        if (!raw) {
            /* Byte-mapped tokens decode one output byte per mapped code point. */
            size_t ncp = utf8_decode((const uint8_t *)s.ptr, s.len, cpbuf);
            for (size_t k = 0; k < ncp && !raw; k++) raw = cpbuf[k] >= 324 || cp_byte[cpbuf[k]] < 0;
            if (!raw)
                for (size_t k = 0; k < ncp; k++) t->arena[pos++] = (char)cp_byte[cpbuf[k]];
        }
        if (raw) {
            pos = start;
            memcpy(t->arena + pos, s.ptr, s.len);
            pos += (uint32_t)s.len;
        }
        t->len[i] = pos - start;
    }
    free(cpbuf);
    cpbuf = NULL;

    str_map_t map = {tk->strs, NULL, pow2_at_least((uint64_t)nv * 2) - 1};
    map.slot = malloc(sizeof(int32_t) * (map.mask + 1));
    if (!map.slot) goto oom;
    memset(map.slot, 0xFF, sizeof(int32_t) * (map.mask + 1));
    for (int32_t i = 0; i < nv; i++)
        if (t->type[i] == TOKEN_NORMAL && map_get(&map, tk->strs[i].ptr, tk->strs[i].len) < 0)
            map_put(&map, i);

    for (int b = 0; b < 256; b++) {
        uint8_t u[4];
        size_t k = utf8_encode(byte_cp[b], u);
        t->byte_id[b] = map_get(&map, (const char *)u, k);
        /*
         * DeepSeek-Coder has no normal token for bytes that never occur in valid
         * UTF-8 (0xC0, 0xC1, 0xF5-0xFF) and instead lists their byte-mapped
         * characters as user-defined added tokens; use those.
         */
        for (int32_t i = 0; t->byte_id[b] < 0 && i < nv; i++)
            if (t->type[i] == TOKEN_USER_DEFINED && tk->strs[i].len == k && !memcmp(tk->strs[i].ptr, u, k))
                t->byte_id[b] = i;
        if (t->byte_id[b] < 0) {
            set_err(err, errlen, "vocabulary lacks the token for byte 0x%02X", b);
            free(map.slot);
            tok_free(t);
            return NULL;
        }
    }

    t->merge_mask = pow2_at_least(mg->count * 2 + 2) - 1;
    t->merges = calloc(t->merge_mask + 1, sizeof(merge_slot_t));
    char *cat = malloc(4096);
    if (!t->merges || !cat) {
        free(cat);
        free(map.slot);
        goto oom;
    }
    for (uint64_t r = 0; r < mg->count; r++) {
        const gguf_str_t m = mg->strs[r];
        const char *sp = memchr(m.ptr, ' ', m.len);
        uint64_t la = sp ? (uint64_t)(sp - m.ptr) : 0, lb = sp ? m.len - la - 1 : 0;
        int32_t a = sp ? map_get(&map, m.ptr, la) : -1;
        int32_t b = sp ? map_get(&map, sp + 1, lb) : -1;
        int32_t ab = -1;
        if (a >= 0 && b >= 0 && la + lb <= 4096) {
            memcpy(cat, m.ptr, la);
            memcpy(cat + la, sp + 1, lb);
            ab = map_get(&map, cat, la + lb);
        }
        if (ab < 0) {
            set_err(err, errlen, "merge %llu (\"%.*s\") does not resolve to vocabulary tokens",
                    (unsigned long long)r, (int)(m.len > 60 ? 60 : m.len), m.ptr);
            free(cat);
            free(map.slot);
            tok_free(t);
            return NULL;
        }
        uint64_t key = merge_key(a, b);
        uint64_t h = hash64(key) & t->merge_mask;
        while (t->merges[h].key && t->merges[h].key != key) h = (h + 1) & t->merge_mask;
        /* A repeated pair keeps its later rank, as a hash map built in order would. */
        t->merges[h] = (merge_slot_t){key, (uint32_t)r, ab};
    }
    free(cat);
    free(map.slot);

    if (t->pre == PRE_GLM4) {
        t->word_mask = pow2_at_least((uint64_t)nv * 2) - 1;
        t->word_slot = malloc(sizeof(int32_t) * (t->word_mask + 1));
        if (!t->word_slot) goto oom;
        memset(t->word_slot, 0xFF, sizeof(int32_t) * (t->word_mask + 1));
        /* First id wins for duplicate strings, as in the load-time map. */
        for (int32_t i = 0; i < nv; i++) {
            if (t->type[i] != TOKEN_NORMAL) continue;
            const uint8_t *w = (const uint8_t *)t->arena + t->off[i];
            if (word_id(t, w, t->len[i]) >= 0) continue;
            uint64_t h = hash_bytes((const char *)w, t->len[i]) & t->word_mask;
            while (t->word_slot[h] >= 0) h = (h + 1) & t->word_mask;
            t->word_slot[h] = i;
        }
    }

    for (int32_t i = 0; i < nv; i++) t->n_added += t->type[i] == TOKEN_CONTROL || t->type[i] == TOKEN_USER_DEFINED;
    t->added = malloc(sizeof(added_t) * (size_t)(t->n_added ? t->n_added : 1));
    if (!t->added) goto oom;
    int k = 0;
    for (int32_t i = 0; i < nv; i++) {
        if ((t->type[i] != TOKEN_CONTROL && t->type[i] != TOKEN_USER_DEFINED) || !t->len[i]) continue;
        t->added[k++] = (added_t){i, t->len[i], t->arena + t->off[i], t->type[i] == TOKEN_CONTROL};
        t->added_first[(uint8_t)t->arena[t->off[i]]] = 1;
    }
    t->n_added = k;
    /* Longest first gives leftmost-longest matching at each position. */
    qsort(t->added, (size_t)k, sizeof(added_t), cmp_added);

    uint64_t v;
    t->bos = gguf_get_u64(g, "tokenizer.ggml.bos_token_id", &v) && v < (uint64_t)nv ? (int32_t)v : -1;
    t->eos = gguf_get_u64(g, "tokenizer.ggml.eos_token_id", &v) && v < (uint64_t)nv ? (int32_t)v : -1;
    return t;

oom:
    set_err(err, errlen, "out of memory");
    free(cpbuf);
    tok_free(t);
    return NULL;
}

void tok_free(tok_t *t) {
    if (!t) return;
    free(t->arena);
    free(t->off);
    free(t->len);
    free(t->type);
    free(t->merges);
    free(t->added);
    free(t->word_slot);
    free(t);
}

int32_t tok_n_vocab(const tok_t *t) { return t->n_vocab; }
int32_t tok_bos(const tok_t *t) { return t->bos; }
int32_t tok_eos(const tok_t *t) { return t->eos; }
int tok_add_bos(const tok_t *t) { return t->add_bos && t->bos >= 0; }
int tok_normalizes(const tok_t *t) { return t->pre == PRE_QWEN2; }

int32_t tok_special(const tok_t *t, const char *text) {
    size_t n = strlen(text);
    for (int i = 0; i < t->n_added; i++)
        if (t->added[i].len == n && memcmp(t->added[i].text, text, n) == 0) return t->added[i].id;
    return -1;
}

int tok_is_special(const tok_t *t, int32_t id) {
    return id >= 0 && id < t->n_vocab &&
           (t->type[id] == TOKEN_CONTROL || t->type[id] == TOKEN_USER_DEFINED);
}

const char *tok_piece(const tok_t *t, int32_t id, size_t *len) {
    if (id < 0 || id >= t->n_vocab) return NULL;
    *len = t->len[id];
    return t->arena + t->off[id];
}

size_t tok_decode(const tok_t *t, int32_t id, char *buf, size_t cap) {
    size_t n;
    const char *p = tok_piece(t, id, &n);
    if (!p) return 0;
    if (cap) memcpy(buf, p, n < cap ? n : cap);
    return n;
}
