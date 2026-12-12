#include <ctype.h>
#include <string.h>

#include "http.h"

static int ieq(const char *a, size_t an, const char *b) {
    size_t bn = strlen(b);
    if (an != bn) return 0;
    for (size_t i = 0; i < an; i++)
        if (tolower((unsigned char)a[i]) != tolower((unsigned char)b[i])) return 0;
    return 1;
}

static int is_tchar(unsigned char c) {
    return isalnum(c) || (c && strchr("!#$%&'*+-.^_`|~", c));
}

static const char *find_crlf(const char *p, const char *end) {
    for (; p + 1 < end; p++)
        if (p[0] == '\r' && p[1] == '\n') return p;
    return NULL;
}

int http_parse_head(const char *buf, size_t len, http_req_t *req) {
    memset(req, 0, sizeof(*req));
    size_t scan = len < HTTP_MAX_HEAD ? len : HTTP_MAX_HEAD;
    const char *end = NULL;
    for (size_t i = 0; i + 3 < scan; i++)
        if (!memcmp(buf + i, "\r\n\r\n", 4)) {
            end = buf + i + 4;
            break;
        }
    if (!end) return len >= HTTP_MAX_HEAD ? 431 : 0;
    req->head_len = (size_t)(end - buf);
    if (memchr(buf, 0, req->head_len)) return 400;

    const char *p = buf, *eol = find_crlf(p, end);
    /* Request line: METHOD SP target SP HTTP/1.x */
    const char *sp1 = memchr(p, ' ', (size_t)(eol - p));
    if (!sp1 || sp1 == p) return 400;
    size_t ml = (size_t)(sp1 - p);
    for (size_t i = 0; i < ml; i++)
        if (!is_tchar((unsigned char)p[i])) return 400;
    if (ml >= sizeof(req->method)) return 501;
    memcpy(req->method, p, ml);
    const char *t = sp1 + 1;
    const char *sp2 = memchr(t, ' ', (size_t)(eol - t));
    if (!sp2 || sp2 == t) return 400;
    if ((size_t)(eol - sp2 - 1) != 8 || memcmp(sp2 + 1, "HTTP/1.", 7) || (sp2[8] != '0' && sp2[8] != '1')) {
        return memcmp(sp2 + 1, "HTTP/", 5) ? 400 : 505;
    }
    size_t tl = (size_t)(sp2 - t);
    const char *q = memchr(t, '?', tl);
    size_t pl = q ? (size_t)(q - t) : tl;
    if (t[0] != '/') return 400;
    if (pl >= sizeof(req->path)) return 414;
    for (size_t i = 0; i < tl; i++)
        if ((unsigned char)t[i] <= 0x20 || (unsigned char)t[i] >= 0x7F) return 400;
    memcpy(req->path, t, pl);

    int headers = 0, te = 0, has_auth = 0;
    for (p = eol + 2; p < end - 2; p = eol + 2) {
        eol = find_crlf(p, end);
        if (++headers > HTTP_MAX_HEADERS) return 431;
        const char *colon = memchr(p, ':', (size_t)(eol - p));
        if (!colon || colon == p) return 400;
        for (const char *c = p; c < colon; c++)
            if (!is_tchar((unsigned char)*c)) return 400;
        const char *v = colon + 1, *ve = eol;
        while (v < ve && (*v == ' ' || *v == '\t')) v++;
        while (ve > v && (ve[-1] == ' ' || ve[-1] == '\t')) ve--;
        for (const char *c = v; c < ve; c++)
            if ((unsigned char)*c < 0x20 && *c != '\t') return 400;
        size_t nl = (size_t)(colon - p), vl = (size_t)(ve - v);

        if (ieq(p, nl, "content-length")) {
            if (!vl || vl > 9) return vl ? 413 : 400;
            size_t n = 0;
            for (size_t i = 0; i < vl; i++) {
                if (v[i] < '0' || v[i] > '9') return 400;
                n = n * 10 + (size_t)(v[i] - '0');
            }
            if (req->has_length && n != req->content_length) return 400;
            req->content_length = n;
            req->has_length = 1;
        } else if (ieq(p, nl, "transfer-encoding")) {
            te = 1;
        } else if (ieq(p, nl, "expect")) {
            if (!ieq(v, vl, "100-continue")) return 400;
            req->expect_continue = 1;
        } else if (ieq(p, nl, "host")) {
            if (vl >= sizeof(req->host)) return 400;
            memcpy(req->host, v, vl);
            req->host[vl] = 0;
        } else if (ieq(p, nl, "authorization")) {
            if (has_auth || vl >= sizeof(req->auth)) {
                req->auth_too_long = 1;
                req->auth[0] = 0;
            } else {
                memcpy(req->auth, v, vl);
                req->auth[vl] = 0;
            }
            has_auth = 1;
        } else if (ieq(p, nl, "content-type")) {
            const char *semi = memchr(v, ';', vl);
            size_t tl2 = semi ? (size_t)(semi - v) : vl;
            while (tl2 && (v[tl2 - 1] == ' ' || v[tl2 - 1] == '\t')) tl2--;
            req->json = ieq(v, tl2, "application/json");
        }
    }
    /* Chunked uploads aren't supported; clients sending JSON bodies use Content-Length. */
    if (te) return 411;
    if (req->content_length > HTTP_MAX_BODY) return 413;
    return 1;
}

int http_host_is_loopback(const char *host) {
    size_t n = strlen(host);
    const char *colon = NULL;
    if (host[0] == '[') {
        const char *rb = strchr(host, ']');
        if (!rb) return 0;
        n = (size_t)(rb - host) + 1;
        if (rb[1] && rb[1] != ':') return 0;
        return n == 5 && !memcmp(host, "[::1]", 5);
    }
    colon = strchr(host, ':');
    if (colon) n = (size_t)(colon - host);
    return ieq(host, n, "localhost") || ieq(host, n, "127.0.0.1");
}

const char *http_reason(int status) {
    switch (status) {
    case 100: return "Continue";
    case 200: return "OK";
    case 400: return "Bad Request";
    case 401: return "Unauthorized";
    case 403: return "Forbidden";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 408: return "Request Timeout";
    case 411: return "Length Required";
    case 413: return "Payload Too Large";
    case 414: return "URI Too Long";
    case 415: return "Unsupported Media Type";
    case 431: return "Request Header Fields Too Large";
    case 500: return "Internal Server Error";
    case 501: return "Not Implemented";
    case 503: return "Service Unavailable";
    case 505: return "HTTP Version Not Supported";
    default: return "Error";
    }
}
