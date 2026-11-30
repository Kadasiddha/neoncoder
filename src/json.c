#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "json.h"

#define MAX_DEPTH 64
#define MAX_NUMBER_CHARS 64

typedef struct chunk {
    struct chunk *next;
    size_t used, cap;
    _Alignas(16) unsigned char data[];
} chunk_t;

struct json_doc {
    chunk_t *chunks;
    json_t root;
};

typedef struct {
    const unsigned char *p, *end;
    json_doc_t *doc;
    char *err;
    size_t errlen;
    int failed;
} parser_t;

static void *arena_alloc(json_doc_t *d, size_t n) {
    n = (n + 15) & ~(size_t)15;
    chunk_t *c = d->chunks;
    if (!c || c->cap - c->used < n) {
        size_t cap = n > 65536 ? n : 65536;
        c = malloc(sizeof(chunk_t) + cap);
        if (!c) return NULL;
        c->cap = cap;
        c->used = 0;
        c->next = d->chunks;
        d->chunks = c;
    }
    void *r = c->data + c->used;
    c->used += n;
    return r;
}

static int fail(parser_t *ps, const char *msg) {
    if (!ps->failed) {
        ps->failed = 1;
        if (ps->err && ps->errlen) snprintf(ps->err, ps->errlen, "%s", msg);
    }
    return 0;
}

static void skip_ws(parser_t *ps) {
    while (ps->p < ps->end && (*ps->p == ' ' || *ps->p == '\t' || *ps->p == '\n' || *ps->p == '\r')) ps->p++;
}

/* Decodes one UTF-8 sequence; returns its length, or 0 if invalid (overlong, surrogate, > U+10FFFF). */
static size_t utf8_decode(const unsigned char *s, size_t n, uint32_t *cp) {
    if (!n) return 0;
    unsigned char b = s[0];
    if (b < 0x80) {
        *cp = b;
        return 1;
    }
    size_t len;
    uint32_t c, min;
    if ((b & 0xE0) == 0xC0) len = 2, c = b & 0x1F, min = 0x80;
    else if ((b & 0xF0) == 0xE0) len = 3, c = b & 0x0F, min = 0x800;
    else if ((b & 0xF8) == 0xF0) len = 4, c = b & 0x07, min = 0x10000;
    else return 0;
    if (n < len) return 0;
    for (size_t i = 1; i < len; i++) {
        if ((s[i] & 0xC0) != 0x80) return 0;
        c = (c << 6) | (s[i] & 0x3F);
    }
    if (c < min || c > 0x10FFFF || (c >= 0xD800 && c <= 0xDFFF)) return 0;
    *cp = c;
    return len;
}

static size_t utf8_encode(uint32_t c, char *o) {
    if (c < 0x80) {
        o[0] = (char)c;
        return 1;
    }
    if (c < 0x800) {
        o[0] = (char)(0xC0 | (c >> 6));
        o[1] = (char)(0x80 | (c & 0x3F));
        return 2;
    }
    if (c < 0x10000) {
        o[0] = (char)(0xE0 | (c >> 12));
        o[1] = (char)(0x80 | ((c >> 6) & 0x3F));
        o[2] = (char)(0x80 | (c & 0x3F));
        return 3;
    }
    o[0] = (char)(0xF0 | (c >> 18));
    o[1] = (char)(0x80 | ((c >> 12) & 0x3F));
    o[2] = (char)(0x80 | ((c >> 6) & 0x3F));
    o[3] = (char)(0x80 | (c & 0x3F));
    return 4;
}

static int hex4(const unsigned char *p, uint32_t *v) {
    uint32_t r = 0;
    for (int i = 0; i < 4; i++) {
        unsigned char c = p[i];
        r <<= 4;
        if (c >= '0' && c <= '9') r |= (uint32_t)(c - '0');
        else if (c >= 'a' && c <= 'f') r |= (uint32_t)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') r |= (uint32_t)(c - 'A' + 10);
        else return 0;
    }
    *v = r;
    return 1;
}

/* Parses a string at ps->p (on the opening quote) into arena memory. */
static int parse_string(parser_t *ps, const char **out, size_t *out_len) {
    ps->p++;
    const unsigned char *start = ps->p;
    /* First pass: find the closing quote and validate; decoded size never exceeds raw size. */
    while (ps->p < ps->end && *ps->p != '"') {
        unsigned char c = *ps->p;
        if (c < 0x20) return fail(ps, "control character in string");
        if (c == '\\') {
            if (ps->end - ps->p < 2) return fail(ps, "unterminated string");
            unsigned char e = ps->p[1];
            if (e == 'u') {
                uint32_t v;
                if (ps->end - ps->p < 6 || !hex4(ps->p + 2, &v)) return fail(ps, "bad \\u escape");
                ps->p += 6;
            } else if (strchr("\"\\/bfnrt", e) && e) {
                ps->p += 2;
            } else {
                return fail(ps, "bad escape");
            }
        } else if (c < 0x80) {
            ps->p++;
        } else {
            uint32_t cp;
            size_t l = utf8_decode(ps->p, (size_t)(ps->end - ps->p), &cp);
            if (!l) return fail(ps, "invalid UTF-8 in string");
            ps->p += l;
        }
    }
    if (ps->p >= ps->end) return fail(ps, "unterminated string");
    const unsigned char *stop = ps->p;
    ps->p++;

    char *o = arena_alloc(ps->doc, (size_t)(stop - start) + 1);
    if (!o) return fail(ps, "out of memory");
    size_t n = 0;
    for (const unsigned char *q = start; q < stop;) {
        if (*q != '\\') {
            o[n++] = (char)*q++;
            continue;
        }
        unsigned char e = q[1];
        q += 2;
        switch (e) {
        case 'b': o[n++] = '\b'; break;
        case 'f': o[n++] = '\f'; break;
        case 'n': o[n++] = '\n'; break;
        case 'r': o[n++] = '\r'; break;
        case 't': o[n++] = '\t'; break;
        case 'u': {
            uint32_t v = 0xFFFD, lo = 0;
            if (!hex4(q, &v)) v = 0xFFFD;
            q += 4;
            if (v >= 0xD800 && v <= 0xDBFF && stop - q >= 6 && q[0] == '\\' && q[1] == 'u' &&
                hex4(q + 2, &lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
                v = 0x10000 + ((v - 0xD800) << 10) + (lo - 0xDC00);
                q += 6;
            } else if (v >= 0xD800 && v <= 0xDFFF) {
                v = 0xFFFD; /* lone surrogate has no UTF-8 encoding */
            }
            n += utf8_encode(v, o + n);
            break;
        }
        default: o[n++] = (char)e; break;
        }
    }
    o[n] = 0;
    *out = o;
    *out_len = n;
    return 1;
}

static int parse_number(parser_t *ps, double *out) {
    const unsigned char *s = ps->p;
    if (ps->p < ps->end && *ps->p == '-') ps->p++;
    if (ps->p >= ps->end) return fail(ps, "bad number");
    if (*ps->p == '0') {
        ps->p++;
    } else if (*ps->p >= '1' && *ps->p <= '9') {
        while (ps->p < ps->end && *ps->p >= '0' && *ps->p <= '9') ps->p++;
    } else {
        return fail(ps, "bad number");
    }
    if (ps->p < ps->end && *ps->p == '.') {
        ps->p++;
        if (ps->p >= ps->end || *ps->p < '0' || *ps->p > '9') return fail(ps, "bad number");
        while (ps->p < ps->end && *ps->p >= '0' && *ps->p <= '9') ps->p++;
    }
    if (ps->p < ps->end && (*ps->p == 'e' || *ps->p == 'E')) {
        ps->p++;
        if (ps->p < ps->end && (*ps->p == '+' || *ps->p == '-')) ps->p++;
        if (ps->p >= ps->end || *ps->p < '0' || *ps->p > '9') return fail(ps, "bad number");
        while (ps->p < ps->end && *ps->p >= '0' && *ps->p <= '9') ps->p++;
    }
    size_t n = (size_t)(ps->p - s);
    if (n > MAX_NUMBER_CHARS) return fail(ps, "number too long");
    char buf[MAX_NUMBER_CHARS + 1];
    memcpy(buf, s, n);
    buf[n] = 0;
    *out = strtod(buf, NULL);
    return 1;
}

static int literal(parser_t *ps, const char *word) {
    size_t n = strlen(word);
    if ((size_t)(ps->end - ps->p) < n || memcmp(ps->p, word, n) != 0) return fail(ps, "unexpected token");
    ps->p += n;
    return 1;
}

static int parse_value(parser_t *ps, json_t *v, int depth);

/* Arrays and objects collect members in a growable temp buffer, then move them into the arena. */
static int parse_container(parser_t *ps, json_t *v, int depth, int is_object) {
    if (depth >= MAX_DEPTH) return fail(ps, "nesting too deep");
    char close = is_object ? '}' : ']';
    ps->p++;
    size_t n = 0, cap = 0;
    json_t *items = NULL;
    const char **keys = NULL;
    size_t *klens = NULL;
    int ok = 1;
    skip_ws(ps);
    if (ps->p < ps->end && *ps->p == close) {
        ps->p++;
    } else {
        for (;;) {
            if (n == cap) {
                cap = cap ? cap * 2 : 8;
                json_t *ni = realloc(items, sizeof(json_t) * cap);
                const char **nk = is_object ? realloc(keys, sizeof(char *) * cap) : NULL;
                size_t *nl = is_object ? realloc(klens, sizeof(size_t) * cap) : NULL;
                if (ni) items = ni;
                if (nk) keys = nk;
                if (nl) klens = nl;
                if (!ni || (is_object && (!nk || !nl))) {
                    ok = fail(ps, "out of memory");
                    break;
                }
            }
            skip_ws(ps);
            if (is_object) {
                if (ps->p >= ps->end || *ps->p != '"') {
                    ok = fail(ps, "expected object key");
                    break;
                }
                if (!parse_string(ps, &keys[n], &klens[n])) {
                    ok = 0;
                    break;
                }
                skip_ws(ps);
                if (ps->p >= ps->end || *ps->p != ':') {
                    ok = fail(ps, "expected ':'");
                    break;
                }
                ps->p++;
            }
            if (!parse_value(ps, &items[n], depth + 1)) {
                ok = 0;
                break;
            }
            n++;
            skip_ws(ps);
            if (ps->p < ps->end && *ps->p == ',') {
                ps->p++;
                continue;
            }
            if (ps->p < ps->end && *ps->p == close) {
                ps->p++;
                break;
            }
            ok = fail(ps, is_object ? "expected ',' or '}'" : "expected ',' or ']'");
            break;
        }
    }
    if (ok) {
        v->type = is_object ? JSON_OBJECT : JSON_ARRAY;
        v->count = n;
        if (n) {
            v->items = arena_alloc(ps->doc, sizeof(json_t) * n);
            if (v->items) memcpy(v->items, items, sizeof(json_t) * n);
            if (is_object) {
                v->keys = arena_alloc(ps->doc, sizeof(char *) * n);
                v->key_lens = arena_alloc(ps->doc, sizeof(size_t) * n);
                if (v->keys) memcpy(v->keys, keys, sizeof(char *) * n);
                if (v->key_lens) memcpy(v->key_lens, klens, sizeof(size_t) * n);
            }
            if (!v->items || (is_object && (!v->keys || !v->key_lens))) ok = fail(ps, "out of memory");
        }
    }
    free(items);
    free(keys);
    free(klens);
    return ok;
}

static int parse_value(parser_t *ps, json_t *v, int depth) {
    memset(v, 0, sizeof(*v));
    skip_ws(ps);
    if (ps->p >= ps->end) return fail(ps, "unexpected end of input");
    switch (*ps->p) {
    case '{': return parse_container(ps, v, depth, 1);
    case '[': return parse_container(ps, v, depth, 0);
    case '"':
        v->type = JSON_STRING;
        return parse_string(ps, &v->str, &v->len);
    case 't':
        v->type = JSON_BOOL;
        v->boolean = 1;
        return literal(ps, "true");
    case 'f':
        v->type = JSON_BOOL;
        return literal(ps, "false");
    case 'n':
        v->type = JSON_NULL;
        return literal(ps, "null");
    default:
        v->type = JSON_NUMBER;
        return parse_number(ps, &v->number);
    }
}

json_doc_t *json_parse(const char *text, size_t len, char *err, size_t errlen) {
    json_doc_t *d = calloc(1, sizeof(*d));
    if (!d) {
        if (err && errlen) snprintf(err, errlen, "out of memory");
        return NULL;
    }
    parser_t ps = {(const unsigned char *)text, (const unsigned char *)text + len, d, err, errlen, 0};
    if (parse_value(&ps, &d->root, 0)) {
        skip_ws(&ps);
        if (ps.p != ps.end) fail(&ps, "trailing characters after JSON value");
    }
    if (ps.failed) {
        json_free(d);
        return NULL;
    }
    return d;
}

const json_t *json_root(const json_doc_t *d) { return &d->root; }

void json_free(json_doc_t *d) {
    if (!d) return;
    for (chunk_t *c = d->chunks; c;) {
        chunk_t *next = c->next;
        free(c);
        c = next;
    }
    free(d);
}

const json_t *json_get(const json_t *o, const char *key) {
    if (!o || o->type != JSON_OBJECT) return NULL;
    size_t kl = strlen(key);
    for (size_t i = 0; i < o->count; i++)
        if (o->key_lens[i] == kl && memcmp(o->keys[i], key, kl) == 0) return &o->items[i];
    return NULL;
}

void sb_free(sb_t *b) {
    free(b->p);
    memset(b, 0, sizeof(*b));
}

void sb_put(sb_t *b, const char *s, size_t n) {
    if (b->oom) return;
    if (b->len + n + 1 > b->cap) {
        size_t cap = b->cap ? b->cap : 256;
        while (cap < b->len + n + 1) cap *= 2;
        char *p = realloc(b->p, cap);
        if (!p) {
            b->oom = 1;
            return;
        }
        b->p = p;
        b->cap = cap;
    }
    memcpy(b->p + b->len, s, n);
    b->len += n;
    b->p[b->len] = 0;
}

void sb_puts(sb_t *b, const char *s) { sb_put(b, s, strlen(s)); }

void sb_printf(sb_t *b, const char *fmt, ...) {
    char tmp[512];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    if (n < 0) return;
    if ((size_t)n < sizeof(tmp)) {
        sb_put(b, tmp, (size_t)n);
        return;
    }
    char *big = malloc((size_t)n + 1);
    if (!big) {
        b->oom = 1;
        return;
    }
    va_start(ap, fmt);
    vsnprintf(big, (size_t)n + 1, fmt, ap);
    va_end(ap);
    sb_put(b, big, (size_t)n);
    free(big);
}

void sb_json_str(sb_t *b, const char *s, size_t n) {
    const unsigned char *p = (const unsigned char *)s, *end = p + n;
    sb_put(b, "\"", 1);
    while (p < end) {
        const unsigned char *run = p;
        while (p < end && *p >= 0x20 && *p < 0x80 && *p != '"' && *p != '\\') p++;
        if (p > run) sb_put(b, (const char *)run, (size_t)(p - run));
        if (p >= end) break;
        unsigned char c = *p;
        if (c == '"') sb_put(b, "\\\"", 2), p++;
        else if (c == '\\') sb_put(b, "\\\\", 2), p++;
        else if (c == '\n') sb_put(b, "\\n", 2), p++;
        else if (c == '\r') sb_put(b, "\\r", 2), p++;
        else if (c == '\t') sb_put(b, "\\t", 2), p++;
        else if (c < 0x20) sb_printf(b, "\\u%04x", c), p++;
        else {
            uint32_t cp;
            size_t l = utf8_decode(p, (size_t)(end - p), &cp);
            if (l) {
                sb_put(b, (const char *)p, l);
                p += l;
            } else {
                sb_put(b, "\\ufffd", 6);
                p++;
            }
        }
    }
    sb_put(b, "\"", 1);
}

size_t utf8_complete_prefix(const char *s, size_t n) {
    const unsigned char *u = (const unsigned char *)s;
    size_t trail = 0;
    while (trail < 3 && trail < n && (u[n - 1 - trail] & 0xC0) == 0x80) trail++;
    if (trail == n) return n;
    size_t lead = n - 1 - trail;
    unsigned char b = u[lead];
    size_t need = b < 0x80 ? 1 : (b & 0xE0) == 0xC0 ? 2 : (b & 0xF0) == 0xE0 ? 3 : (b & 0xF8) == 0xF0 ? 4 : 1;
    return lead + need > n ? lead : n;
}
