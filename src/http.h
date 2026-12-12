#ifndef NEONCODER_HTTP_H
#define NEONCODER_HTTP_H

#include <stddef.h>

#define HTTP_MAX_HEAD 16384
#define HTTP_MAX_HEADERS 64
#define HTTP_MAX_BODY (1u << 20)

typedef struct {
    char method[8];
    char path[512]; /* without query string */
    char host[256];
    char auth[512];
    size_t head_len;       /* bytes up to and including the blank line */
    size_t content_length; /* 0 when absent */
    int has_length;
    int expect_continue;
    int json;              /* Content-Type is application/json */
    int auth_too_long;
} http_req_t;

/*
 * Parses the request head in buf[0..len). Returns 1 when complete (req
 * filled), 0 when more bytes are needed, or an HTTP error status (400, 411,
 * 413, 414, 431, 501, 505) for a request that must be rejected.
 */
int http_parse_head(const char *buf, size_t len, http_req_t *req);

/* 1 if a Host header value names this machine's loopback interface (DNS-rebinding guard). */
int http_host_is_loopback(const char *host);

const char *http_reason(int status);

#endif
