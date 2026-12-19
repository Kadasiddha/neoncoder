#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/chat.h"
#include "../src/http.h"
#include "../src/json.h"
#include "../src/sample.h"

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

static json_doc_t *parse(const char *s) {
    char err[128];
    return json_parse(s, strlen(s), err, sizeof(err));
}

static void check_json_valid(void) {
    json_doc_t *d = parse(" {\"a\": [1, -0, 2.5e3, -12.25e-2, true, false, null], \"b\": {\"c\": \"x\"}, \"e\": [], \"f\": {}} ");
    EXPECT(d, "valid document rejected");
    if (d) {
        const json_t *r = json_root(d), *a = json_get(r, "a");
        EXPECT(r->type == JSON_OBJECT && r->count == 4, "root object");
        EXPECT(a && a->type == JSON_ARRAY && a->count == 7, "array");
        if (a && a->count == 7) {
            EXPECT(a->items[0].number == 1 && a->items[2].number == 2500 && a->items[3].number == -0.1225, "numbers");
            EXPECT(a->items[4].type == JSON_BOOL && a->items[4].boolean && !a->items[5].boolean, "bools");
            EXPECT(a->items[6].type == JSON_NULL, "null");
        }
        const json_t *c = json_get(json_get(r, "b"), "c");
        EXPECT(c && c->type == JSON_STRING && !strcmp(c->str, "x"), "nested lookup");
        EXPECT(json_get(r, "e")->count == 0 && json_get(r, "f")->type == JSON_OBJECT, "empty containers");
        EXPECT(!json_get(r, "zz") && !json_get(NULL, "a") && !json_get(a, "a"), "missing / non-object lookup");
        json_free(d);
    }

    struct { const char *in; const char *out; size_t len; } strs[] = {
        {"\"\\\"\\\\\\/\\b\\f\\n\\r\\t\"", "\"\\/\b\f\n\r\t", 8},
        {"\"\\u0041\\u00e9\\u4e2d\"", "A\xC3\xA9\xE4\xB8\xAD", 6},
        {"\"\\ud83d\\ude00\"", "\xF0\x9F\x98\x80", 4},
        {"\"\\ud83d\"", "\xEF\xBF\xBD", 3},
        {"\"\\ude00x\"", "\xEF\xBF\xBDx", 4},
        {"\"\\ud83dA\"", "\xEF\xBF\xBD" "A", 4},
        {"\"a\\u0000b\"", "a\0b", 3},
        {"\"caf\xC3\xA9 \xE4\xB8\xAD \xF0\x9F\x98\x80\"", "caf\xC3\xA9 \xE4\xB8\xAD \xF0\x9F\x98\x80", 14},
    };
    for (size_t i = 0; i < sizeof(strs) / sizeof(*strs); i++) {
        d = parse(strs[i].in);
        const json_t *r = d ? json_root(d) : NULL;
        EXPECT(r && r->type == JSON_STRING && r->len == strs[i].len && !memcmp(r->str, strs[i].out, strs[i].len),
               "string case %zu decoded wrong", i);
        json_free(d);
    }
}

static void check_json_invalid(void) {
    const char *bad[] = {
        "", " ", "{", "}", "[1,]", "{\"a\":1,}", "{\"a\" 1}", "{a:1}", "[1 2]", "01", "1.", ".5", "+1", "--1",
        "1e", "1e+", "-", "\"abc", "\"a\nb\"", "\"\\x\"", "\"\\u12\"", "\"\\u12G4\"", "tru", "nul", "NaN",
        "Infinity", "'a'", "[1] 2", "{\"a\":1}}", "// c\n1", "\"\xC0\x80\"", "\"\xED\xA0\x80\"",
        "\"\xF5\x80\x80\x80\"", "\"\xE4\xB8\"", "\"\x80\"", "[\"\\", "123456789012345678901234567890123456789012345678901234567890123456789",
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(*bad); i++) {
        json_doc_t *d = parse(bad[i]);
        EXPECT(!d, "invalid JSON accepted: case %zu", i);
        json_free(d);
    }
    char deep[200];
    for (int depth = 63; depth <= 65; depth++) {
        memset(deep, '[', (size_t)depth);
        memset(deep + depth, ']', (size_t)depth);
        deep[2 * depth] = 0;
        json_doc_t *d = parse(deep);
        EXPECT((d != NULL) == (depth <= 64), "nesting depth %d %s", depth, d ? "accepted" : "rejected");
        json_free(d);
    }
}

/*
 * Valid UTF-8 must survive encode -> decode exactly; arbitrary bytes must
 * decode to the same string after re-encoding (invalid bytes become U+FFFD once).
 */
static int decode_one(const char *enc, size_t n, char **out, size_t *len) {
    char err[64];
    json_doc_t *d = json_parse(enc, n, err, sizeof(err));
    if (!d || json_root(d)->type != JSON_STRING) {
        json_free(d);
        return 0;
    }
    *len = json_root(d)->len;
    *out = malloc(*len + 1);
    memcpy(*out, json_root(d)->str, *len);
    json_free(d);
    return 1;
}

static void check_roundtrip(void) {
    srand(5);
    const char *pieces[] = {"a", "Z", " ", "\\", "\"", "\n", "\t", "\x01", "\x1f", "\x7f", "/", "\xC3\xA9",
                            "\xE4\xB8\xAD", "\xF0\x9F\x98\x80", "\xEF\xBF\xBD", "\xE2\x80\xA8", "\0"};
    int bad_valid = 0, bad_any = 0;
    for (int r = 0; r < 20000; r++) {
        char in[256];
        size_t n = 0;
        if (r % 2 == 0) {
            for (int k = rand() % 24; k > 0; k--) {
                const char *pc = pieces[rand() % (int)(sizeof(pieces) / sizeof(*pieces))];
                size_t pl = pc[0] ? strlen(pc) : 1; /* the "\0" piece is one NUL byte */
                memcpy(in + n, pc, pl);
                n += pl;
            }
        } else {
            n = (size_t)(rand() % 64);
            for (size_t i = 0; i < n; i++) in[i] = (char)(rand() % 256);
        }
        sb_t e1 = {0};
        sb_json_str(&e1, in, n);
        char *d1 = NULL, *d2 = NULL;
        size_t l1 = 0, l2 = 0;
        int ok = decode_one(e1.p, e1.len, &d1, &l1);
        if (r % 2 == 0) {
            bad_valid += !ok || l1 != n || memcmp(d1, in, n);
        } else if (ok) {
            sb_t e2 = {0};
            sb_json_str(&e2, d1, l1);
            ok = decode_one(e2.p, e2.len, &d2, &l2) && l2 == l1 && !memcmp(d1, d2, l1);
            sb_t e3 = {0};
            if (ok) sb_json_str(&e3, d2, l2);
            ok = ok && e3.len == e2.len && !memcmp(e3.p, e2.p, e2.len);
            sb_free(&e2);
            sb_free(&e3);
        }
        bad_any += !ok;
        free(d1);
        free(d2);
        sb_free(&e1);
    }
    EXPECT(bad_valid == 0, "valid UTF-8 round-trip: %d of 10000 failed", bad_valid);
    EXPECT(bad_any == 0, "arbitrary-byte round-trip: %d of 20000 failed", bad_any);

    sb_t b = {0};
    sb_json_str(&b, "a\xE4\xB8\xADz\xFF", 6);
    EXPECT(!strcmp(b.p, "\"a\xE4\xB8\xADz\\ufffd\""), "invalid byte replaced: %s", b.p);
    sb_free(&b);
}

static void check_utf8_prefix(void) {
    EXPECT(utf8_complete_prefix("abc", 3) == 3, "ascii");
    EXPECT(utf8_complete_prefix("a\xE4\xB8", 3) == 1, "partial 3-byte");
    EXPECT(utf8_complete_prefix("a\xE4\xB8\xAD", 4) == 4, "complete 3-byte");
    EXPECT(utf8_complete_prefix("\xF0\x9F\x98", 3) == 0, "partial 4-byte");
    EXPECT(utf8_complete_prefix("a\xC3", 2) == 1, "partial 2-byte");
    EXPECT(utf8_complete_prefix("\x80\x80", 2) == 2, "stray continuations pass through");
    EXPECT(utf8_complete_prefix("", 0) == 0, "empty");
}

static int head(const char *s, http_req_t *r) { return http_parse_head(s, strlen(s), r); }

static void check_http(void) {
    http_req_t r;
    int st = head("POST /v1/chat/completions?x=1 HTTP/1.1\r\nHost: localhost:8080\r\ncontent-TYPE: application/json; charset=utf-8\r\nContent-Length: 42\r\nExpect: 100-continue\r\n\r\nBODY", &r);
    EXPECT(st == 1 && !strcmp(r.method, "POST") && !strcmp(r.path, "/v1/chat/completions") && r.json &&
               r.content_length == 42 && r.has_length && r.expect_continue && !strcmp(r.host, "localhost:8080"),
           "valid request parsed (st=%d)", st);
    EXPECT(r.head_len == strlen("POST /v1/chat/completions?x=1 HTTP/1.1\r\nHost: localhost:8080\r\ncontent-TYPE: application/json; charset=utf-8\r\nContent-Length: 42\r\nExpect: 100-continue\r\n\r\n"), "head_len");
    EXPECT(head("GET /health HTTP/1.0\r\n\r\n", &r) == 1 && !r.has_length, "HTTP/1.0 no headers");
    EXPECT(head("GET /health HTTP/1.1\r\nHost: x", &r) == 0, "incomplete");
    EXPECT(head("", &r) == 0, "empty");

    struct { const char *req; int status; } cases[] = {
        {"GET /x HTTP/2.0\r\n\r\n", 505},
        {"GET /x\r\n\r\n", 400},
        {"GET  /x HTTP/1.1\r\n\r\n", 400},
        {"G(T /x HTTP/1.1\r\n\r\n", 400},
        {"GETTINGLONG /x HTTP/1.1\r\n\r\n", 501},
        {"GET x HTTP/1.1\r\n\r\n", 400},
        {"GET /a b HTTP/1.1\r\n\r\n", 400},
        {"POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n", 411},
        {"POST /x HTTP/1.1\r\nContent-Length: 1048577\r\n\r\n", 413},
        {"POST /x HTTP/1.1\r\nContent-Length: 99999999999\r\n\r\n", 413},
        {"POST /x HTTP/1.1\r\nContent-Length: 1\r\nContent-Length: 2\r\n\r\n", 400},
        {"POST /x HTTP/1.1\r\nContent-Length: -1\r\n\r\n", 400},
        {"POST /x HTTP/1.1\r\nContent-Length: \r\n\r\n", 400},
        {"GET /x HTTP/1.1\r\nNoColon\r\n\r\n", 400},
        {"GET /x HTTP/1.1\r\n folded: x\r\n\r\n", 400},
        {"GET /x HTTP/1.1\r\nBad Name: x\r\n\r\n", 400},
        {"GET /x HTTP/1.1\r\nExpect: something\r\n\r\n", 400},
        {"GET /x HTTP/1.1\r\nX: a\x01" "b\r\n\r\n", 400},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(*cases); i++) {
        st = head(cases[i].req, &r);
        EXPECT(st == cases[i].status, "http case %zu: got %d, want %d", i, st, cases[i].status);
    }
    char nul[] = "GET /x HTTP/1.1\r\nA: b\0c\r\n\r\n";
    EXPECT(http_parse_head(nul, sizeof(nul) - 1, &r) == 400, "NUL in head");

    char big[HTTP_MAX_HEAD + 64];
    memset(big, 'a', sizeof(big));
    memcpy(big, "GET /x HTTP/1.1\r\nX: ", 20);
    EXPECT(http_parse_head(big, sizeof(big), &r) == 431, "oversized head");
    char path[700] = "GET /";
    memset(path + 5, 'p', 600);
    strcpy(path + 605, " HTTP/1.1\r\n\r\n");
    EXPECT(head(path, &r) == 414, "long path");
    sb_t many = {0};
    sb_puts(&many, "GET /x HTTP/1.1\r\n");
    for (int i = 0; i < HTTP_MAX_HEADERS + 1; i++) sb_printf(&many, "H%d: v\r\n", i);
    sb_puts(&many, "\r\n");
    EXPECT(http_parse_head(many.p, many.len, &r) == 431, "too many headers");
    sb_free(&many);

    const char *loop_ok[] = {"localhost", "localhost:8080", "LOCALHOST", "127.0.0.1", "127.0.0.1:1", "[::1]", "[::1]:8080"};
    const char *loop_bad[] = {"evil.com", "localhost.evil.com", "127.0.0.1.evil.com", "[::1]x", "[::2]:80", "", "127.0.0.2"};
    for (size_t i = 0; i < sizeof(loop_ok) / sizeof(*loop_ok); i++)
        EXPECT(http_host_is_loopback(loop_ok[i]), "loopback host rejected: %s", loop_ok[i]);
    for (size_t i = 0; i < sizeof(loop_bad) / sizeof(*loop_bad); i++)
        EXPECT(!http_host_is_loopback(loop_bad[i]), "non-loopback host accepted: '%s'", loop_bad[i]);

    EXPECT(!strcmp(http_reason(401), "Unauthorized"), "http_reason(401)");
    EXPECT(head("GET /v1/models HTTP/1.1\r\n\r\n", &r) == 1 && !r.auth[0] && !r.auth_too_long, "no Authorization header");
    EXPECT(head("GET /v1/models HTTP/1.1\r\nAuthorization: Bearer secret-123\r\n\r\n", &r) == 1 &&
               !strcmp(r.auth, "Bearer secret-123") && !r.auth_too_long,
           "Authorization Bearer header parsed");
    EXPECT(head("GET /v1/models HTTP/1.1\r\nauthorization:   Bearer abc  \r\n\r\n", &r) == 1 &&
               !strcmp(r.auth, "Bearer abc") && !r.auth_too_long,
           "case-insensitive Authorization trimmed");
    EXPECT(head("GET /v1/models HTTP/1.1\r\nAuthorization: Bearer a\r\nAuthorization: Bearer b\r\n\r\n", &r) == 1 &&
               r.auth_too_long && !r.auth[0],
           "duplicate Authorization flagged");
    char long_auth[sizeof(r.auth) + 64];
    size_t pos = 0;
    memcpy(long_auth, "GET /v1/models HTTP/1.1\r\nAuthorization: Bearer ", 47);
    pos = 47;
    memset(long_auth + pos, 'x', sizeof(r.auth));
    pos += sizeof(r.auth);
    memcpy(long_auth + pos, "\r\n\r\n", 5);
    EXPECT(head(long_auth, &r) == 1 && r.auth_too_long && !r.auth[0], "oversized Authorization flagged, not 400");
}

/* Random damage to valid inputs: parsers must never crash or read out of bounds (run under ASan). */
static void fuzz(int rounds) {
    const char *seeds_json[] = {
        "{\"model\":\"x\",\"messages\":[{\"role\":\"user\",\"content\":\"hi \\u00e9 \\ud83d\\ude00\"}],\"stream\":true,\"stop\":[\"a\",\"b\"],\"temperature\":0.5e0}",
        "[1,[2,[3,{\"a\":null,\"b\":false}]],\"x\\n\\t\\\"\"]",
    };
    const char *seed_http = "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1:8080\r\nContent-Type: application/json\r\nContent-Length: 12\r\n\r\n{\"prompt\":1}";
    srand(11);
    int ok_json = 0, ok_http = 0;
    for (int r = 0; r < rounds; r++) {
        const char *src = r % 3 == 2 ? seed_http : seeds_json[r % 2];
        size_t n = strlen(src);
        char *m = malloc(n);
        memcpy(m, src, n);
        for (int e = 0, k = 1 + rand() % 4; e < k && n; e++) {
            size_t at = (size_t)rand() % n;
            switch (rand() % 4) {
            case 0: m[at] = (char)rand(); break;
            case 1: m[at] ^= (char)(1 << (rand() % 8)); break;
            case 2: m[at] = "{}[]\",:\\\r\n 0e-"[rand() % 15]; break;
            default: n = at; break;
            }
        }
        if (r % 3 == 2) {
            http_req_t req;
            ok_http += http_parse_head(m, n, &req) == 1;
        } else {
            char err[64];
            json_doc_t *d = json_parse(m, n, err, sizeof(err));
            if (d) {
                ok_json++;
                sb_t b = {0};
                const json_t *root = json_root(d);
                if (root->type == JSON_OBJECT)
                    for (size_t i = 0; i < root->count; i++) sb_json_str(&b, root->keys[i], root->key_lens[i]);
                sb_free(&b);
            }
            json_free(d);
        }
        free(m);
    }
    printf("fuzz: %d rounds, %d damaged JSON docs and %d damaged requests still parsed\n", rounds, ok_json, ok_http);
}

static void check_chat(void) {
    chat_msg_t single[] = {{"user", "hi", 2}};
    sb_t def = {0}, think_on = {0}, think_off = {0};
    chat_render(CHAT_QWEN3, single, 1, &def);
    chat_render_opts(CHAT_QWEN3, single, 1, 0, &think_on);
    chat_render_opts(CHAT_QWEN3, single, 1, 1, &think_off);
    const char *want_on = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n";
    const char *want_off = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    EXPECT(def.len == strlen(want_on) && !memcmp(def.p, want_on, def.len), "qwen3 default");
    EXPECT(think_on.len == strlen(want_on) && !memcmp(think_on.p, want_on, think_on.len), "qwen3 no_think=0");
    EXPECT(think_off.len == strlen(want_off) && !memcmp(think_off.p, want_off, think_off.len), "qwen3 no_think=1");
    sb_free(&def);
    sb_free(&think_on);
    sb_free(&think_off);

    const char *m_sys = "be terse", *m_u1 = "2+2?", *m_a1 = "<think>\n2+2 is 4\n</think>\n\n4", *m_u2 = "3+3?";
    chat_msg_t multi[] = {
        {"system", m_sys, strlen(m_sys)},
        {"user", m_u1, strlen(m_u1)},
        {"assistant", m_a1, strlen(m_a1)},
        {"user", m_u2, strlen(m_u2)},
    };
    sb_t m_on = {0}, m_off = {0};
    chat_render_opts(CHAT_QWEN3, multi, 4, 0, &m_on);
    chat_render_opts(CHAT_QWEN3, multi, 4, 1, &m_off);
    const char *want_m_on =
        "<|im_start|>system\nbe terse<|im_end|>\n"
        "<|im_start|>user\n2+2?<|im_end|>\n"
        "<|im_start|>assistant\n4<|im_end|>\n"
        "<|im_start|>user\n3+3?<|im_end|>\n"
        "<|im_start|>assistant\n";
    const char *want_m_off =
        "<|im_start|>system\nbe terse<|im_end|>\n"
        "<|im_start|>user\n2+2?<|im_end|>\n"
        "<|im_start|>assistant\n4<|im_end|>\n"
        "<|im_start|>user\n3+3?<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    EXPECT(m_on.len == strlen(want_m_on) && !memcmp(m_on.p, want_m_on, m_on.len), "qwen3 multi no_think=0");
    EXPECT(m_off.len == strlen(want_m_off) && !memcmp(m_off.p, want_m_off, m_off.len), "qwen3 multi no_think=1");
    sb_free(&m_on);
    sb_free(&m_off);

    sb_t e_on = {0}, e_off = {0};
    chat_render_opts(CHAT_QWEN3, NULL, 0, 0, &e_on);
    chat_render_opts(CHAT_QWEN3, NULL, 0, 1, &e_off);
    EXPECT(!strcmp(e_on.p, "<|im_start|>assistant\n"), "qwen3 empty no_think=0");
    EXPECT(!strcmp(e_off.p, "<|im_start|>assistant\n<think>\n\n</think>\n\n"), "qwen3 empty no_think=1");
    sb_free(&e_on);
    sb_free(&e_off);

    {
        sb_t p = {0};
        chat_render(CHAT_PHI3, multi, 4, &p);
        EXPECT(!strcmp(p.p, "<|system|>be terse<|end|><|user|>2+2?<|end|>"
                            "<|assistant|><think>\n2+2 is 4\n</think>\n\n4<|end|>"
                            "<|user|>3+3?<|end|><|assistant|>"),
               "phi3 multi-turn render");
        sb_free(&p);
    }

    chat_format_t others[] = {CHAT_CHATML, CHAT_DEEPSEEK, CHAT_GLM4, CHAT_PHI3};
    for (size_t i = 0; i < sizeof(others) / sizeof(*others); i++) {
        sb_t a = {0}, b = {0};
        chat_render_opts(others[i], single, 1, 0, &a);
        chat_render_opts(others[i], single, 1, 1, &b);
        EXPECT(a.len == b.len && !memcmp(a.p, b.p, a.len), "format %d unaffected by no_think", (int)others[i]);
        sb_free(&a);
        sb_free(&b);
    }
}

static void check_sample(void) {
    /* Greedy (temp <= 0) returns argmax, including negative/extreme/tied logits. */
    {
        float logits[] = {-1e30f, -50.0f, -3.5f, -3.5f, -100.0f};
        nc_sampler_t *s = nc_sampler_create(5);
        EXPECT(s != NULL, "sampler create");
        EXPECT(nc_sample(s, logits, 0.0f, 3, 0.9f) == 2, "greedy negative tie picks first max");
        EXPECT(nc_sample(s, logits, -1.0f, 1, 0.1f) == 2, "negative temp is greedy");
        float ext[] = {-1e30f, 1e30f, 0.0f, 1e30f - 1.0f};
        nc_sampler_t *s4 = nc_sampler_create(4);
        EXPECT(nc_sample(s4, ext, 0.0f, 2, 0.5f) == 1, "greedy extreme logits");
        nc_sampler_free(s);
        nc_sampler_free(s4);
    }

    /* Single-token vocab (n_vocab == 1) works across temp/top_k/top_p. */
    {
        float one[] = {-42.0f};
        nc_sampler_t *s = nc_sampler_create(1);
        EXPECT(nc_sample(s, one, 0.0f, 1, 0.5f) == 0, "n_vocab=1 greedy");
        EXPECT(nc_sample(s, one, 1.0f, 1, 0.5f) == 0, "n_vocab=1 top_k=1");
        EXPECT(nc_sample(s, one, 1.0f, 0, 0.9f) == 0, "n_vocab=1 top_k=0");
        nc_sampler_free(s);
    }

    /* top_k = 1 with temp > 0 always returns argmax regardless of seed or top_p. */
    {
        float logits[] = {-10.0f, 2.0f, 2.5f, 2.49f, 100.0f, 99.9f, -100.0f};
        nc_sampler_t *s = nc_sampler_create(7);
        int ok = 1;
        uint64_t seeds[] = {0, 1, 42, 123456789ull, 0xdeadbeefcafebabeull};
        for (size_t i = 0; i < sizeof(seeds) / sizeof(*seeds); i++) {
            nc_sampler_seed(s, seeds[i]);
            for (int r = 0; r < 20; r++) {
                if (nc_sample(s, logits, 1.5f, 1, 0.9f) != 4) ok = 0;
                if (nc_sample(s, logits, 0.8f, 1, 0.1f) != 4) ok = 0;
            }
        }
        EXPECT(ok, "top_k=1 always returns argmax");
        nc_sampler_free(s);
    }

    /* top_k restricts sampled tokens to the exact top-k set (unsorted, negative, extreme, large V). */
    {
        enum { V = 1000, K = 40 };
        float logits[V];
        for (int i = 0; i < V; i++) {
            /* Deterministic pseudo-shuffled negative/extreme background logits <= -50. */
            logits[i] = (i % 7 == 0) ? -1e30f : -50.0f - (float)((i * 37) % 100);
        }
        /* Place exact top-K values at scattered positions across [0..V-1], including < K and near V-1. */
        int top_idx[K];
        int in_top[V];
        memset(in_top, 0, sizeof(in_top));
        for (int r = 0; r < K; r++) {
            int idx = (r * 251 + 13) % V;
            while (in_top[idx]) idx = (idx + 1) % V;
            top_idx[r] = idx;
            in_top[idx] = 1;
            /* Negative but close together so every top-K token gets non-trivial probability. */
            logits[idx] = -2.0f - 0.01f * (float)r;
        }

        nc_sampler_t *s = nc_sampler_create(V);
        nc_sampler_seed(s, 777);
        int seen[V];
        memset(seen, 0, sizeof(seen));
        int outside = 0;
        for (int draw = 0; draw < 4000; draw++) {
            int32_t tok = nc_sample(s, logits, 1.0f, K, 1.0f);
            if (tok < 0 || tok >= V || !in_top[tok]) outside++;
            else seen[tok]++;
        }
        int distinct_hit = 0;
        for (int r = 0; r < K; r++) distinct_hit += seen[top_idx[r]] > 0;
        EXPECT(outside == 0, "top_k=%d sampled outside top-k (%d times)", K, outside);
        EXPECT(distinct_hit == K, "top_k=%d hit %d/%d top tokens", K, distinct_hit, K);

        /* With top_k=0 and top_k=V+50 (k == n_vocab fast path), non-top-40 near-ties become reachable. */
        logits[998] = -2.0f;
        logits[999] = -2.0f;
        int hit_extra_0 = 0, hit_extra_big = 0;
        for (int draw = 0; draw < 600; draw++) {
            int32_t t0 = nc_sample(s, logits, 1.0f, 0, 1.0f);
            if (t0 == 998 || t0 == 999) hit_extra_0++;
            int32_t tb = nc_sample(s, logits, 1.0f, V + 50, 1.0f);
            if (tb == 998 || tb == 999) hit_extra_big++;
        }
        EXPECT(hit_extra_0 > 0 && hit_extra_big > 0, "top_k<=0 and top_k>=V include full vocab");
        nc_sampler_free(s);
    }

    /* Small-k heap edge cases: ascending, descending, ties at boundary, k=2,3,4. */
    {
        float asc[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
        float desc[] = {8.0f, 7.0f, 6.0f, 5.0f, 4.0f, 3.0f, 2.0f, 1.0f};
        float ties[] = {5.0f, 5.0f, 5.0f, 6.0f, 5.0f, 7.0f, 5.0f, 4.0f};
        nc_sampler_t *s = nc_sampler_create(8);
        nc_sampler_seed(s, 99);
        int bad_asc = 0, bad_desc = 0, bad_ties = 0;
        for (int d = 0; d < 200; d++) {
            if (nc_sample(s, asc, 1.0f, 3, 1.0f) < 5) bad_asc++;
            if (nc_sample(s, desc, 1.0f, 3, 1.0f) > 2) bad_desc++;
            int32_t t = nc_sample(s, ties, 1.0f, 3, 1.0f);
            if (ties[t] < 5.0f) bad_ties++;
        }
        EXPECT(bad_asc == 0 && bad_desc == 0 && bad_ties == 0,
               "small-k heap edge cases (asc=%d desc=%d ties=%d)", bad_asc, bad_desc, bad_ties);
        nc_sampler_free(s);
    }

    /* top_p restricts to the nucleus. */
    {
        /* Exact weights 6 : 3 : 1 at temp=1.0 -> probs 0.6, 0.3, 0.1; token 3 has ~0 weight. */
        float logits[] = {logf(3.0f), -100.0f, logf(6.0f), logf(1.0f)};
        nc_sampler_t *s = nc_sampler_create(4);
        nc_sampler_seed(s, 31415);

        int only_max = 1;
        for (int d = 0; d < 200; d++)
            if (nc_sample(s, logits, 1.0f, 0, 0.5f) != 2) only_max = 0;
        EXPECT(only_max, "top_p=0.5 keeps only top token (prob 0.6)");

        int seen[4] = {0};
        for (int d = 0; d < 500; d++) seen[nc_sample(s, logits, 1.0f, 4, 0.85f)]++;
        EXPECT(seen[2] > 0 && seen[0] > 0 && seen[3] == 0 && seen[1] == 0,
               "top_p=0.85 keeps exact nucleus {2,0} (got %d,%d,%d,%d)", seen[0], seen[1], seen[2], seen[3]);

        memset(seen, 0, sizeof(seen));
        for (int d = 0; d < 500; d++) seen[nc_sample(s, logits, 1.0f, 4, 1.0f)]++;
        EXPECT(seen[2] > 0 && seen[0] > 0 && seen[3] > 0 && seen[1] == 0,
               "top_p=1.0 hits all 3 active tokens");
        nc_sampler_free(s);
    }

    /* nc_sampler_seed is reproducible (including seed=0 fallback). */
    {
        float logits[16];
        for (int i = 0; i < 16; i++) logits[i] = (float)(i % 5) * 0.2f;
        nc_sampler_t *a = nc_sampler_create(16);
        nc_sampler_t *b = nc_sampler_create(16);
        uint64_t seeds[] = {0, 1, 42, 0x123456789abcdef0ull};
        int match = 1;
        for (size_t si = 0; si < sizeof(seeds) / sizeof(*seeds); si++) {
            nc_sampler_seed(a, seeds[si]);
            nc_sampler_seed(b, seeds[si]);
            for (int r = 0; r < 100; r++) {
                if (nc_sample(a, logits, 0.9f, 8, 0.95f) != nc_sample(b, logits, 0.9f, 8, 0.95f)) match = 0;
            }
        }
        nc_sampler_seed(a, 100);
        nc_sampler_seed(b, 200);
        int diff = 0;
        for (int r = 0; r < 50; r++) {
            if (nc_sample(a, logits, 0.9f, 8, 0.95f) != nc_sample(b, logits, 0.9f, 8, 0.95f)) diff++;
        }
        EXPECT(match && diff > 0, "nc_sampler_seed reproducibility");
        nc_sampler_free(a);
        nc_sampler_free(b);
    }
}

int main(int argc, char **argv) {
    check_json_valid();
    check_json_invalid();
    check_roundtrip();
    check_utf8_prefix();
    check_http();
    check_chat();
    check_sample();
    fuzz(argc > 1 ? atoi(argv[1]) : 30000);
    printf("%d checks, %d failed\n", checks, failures);
    return failures ? 1 : 0;
}
