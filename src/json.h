#ifndef NEONCODER_JSON_H
#define NEONCODER_JSON_H

#include <stddef.h>
#include <stdint.h>

/*
 * Strict RFC 8259 JSON parser into a tree, plus a string builder for output.
 * All nodes and decoded strings live in one arena owned by json_doc_t.
 */
typedef enum { JSON_NULL, JSON_BOOL, JSON_NUMBER, JSON_STRING, JSON_ARRAY, JSON_OBJECT } json_type_t;

typedef struct json json_t;
struct json {
    json_type_t type;
    int boolean;
    double number;
    const char *str; /* JSON_STRING: decoded UTF-8, NUL-terminated (may contain NUL) */
    size_t len;
    json_t *items;      /* JSON_ARRAY / JSON_OBJECT values */
    const char **keys;  /* JSON_OBJECT keys, decoded, NUL-terminated */
    size_t *key_lens;
    size_t count;
};

typedef struct json_doc json_doc_t;

/* Parses len bytes; returns NULL with a message in err on any syntax error. */
json_doc_t *json_parse(const char *text, size_t len, char *err, size_t errlen);
const json_t *json_root(const json_doc_t *d);
void json_free(json_doc_t *d);

/* Object member by key (first match), or NULL. NULL-safe on o. */
const json_t *json_get(const json_t *o, const char *key);

typedef struct {
    char *p;
    size_t len, cap;
    int oom;
} sb_t;

void sb_free(sb_t *b);
void sb_put(sb_t *b, const char *s, size_t n);
void sb_puts(sb_t *b, const char *s);
void sb_printf(sb_t *b, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
/* Appends a quoted JSON string; invalid UTF-8 bytes become U+FFFD. */
void sb_json_str(sb_t *b, const char *s, size_t n);

/* Length of the longest prefix of s[0..n) that does not end inside a UTF-8 sequence. */
size_t utf8_complete_prefix(const char *s, size_t n);

#endif
