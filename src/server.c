#define _POSIX_C_SOURCE 200809L
#define _DARWIN_C_SOURCE
#define _DEFAULT_SOURCE

#include <arpa/inet.h>
#include <errno.h>
#include <netdb.h>
#include <netinet/in.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

#include "chat.h"
#include "http.h"
#include "json.h"
#include "model.h"
#include "sample.h"
#include "server.h"
#include "spec.h"
#include "tokenizer.h"

#define MAX_STOPS 4
#define READ_TIMEOUT_SEC 10
#define REQUEST_DEADLINE_SEC 30
#define QUEUE_CAP 16

static volatile sig_atomic_t g_stop = 0;

static void on_signal(int sig) {
    (void)sig;
    g_stop = 1;
}

typedef struct {
    nc_model_t *m, *dm;
    tok_t *tok;
    nc_ctx_t *ctx, *dctx;
    nc_sampler_t *sampler;
    int n_ctx, loopback, no_think, draft_n;
    float draft_p;
    const char *api_key;
    char model_id[128];
    int32_t *cache, *dcache; /* tokens whose K/V are in ctx / dctx, in order */
    int n_cache, n_dcache;
    int32_t stop_ids[8];
    int n_stop;
    chat_format_t fmt;
    unsigned long long req_counter;
    char *buf;
} server_t;

typedef struct {
    float temp, top_p;
    int top_k, max_tokens, stream, include_usage, no_think;
    uint64_t seed;
    const char *stop[MAX_STOPS];
    size_t stop_len[MAX_STOPS];
    int n_stop;
} params_t;

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int send_all(int fd, const char *p, size_t n) {
#ifdef MSG_NOSIGNAL
    int flags = MSG_NOSIGNAL;
#else
    int flags = 0;
#endif
    while (n) {
        ssize_t w = send(fd, p, n, flags);
        if (w < 0 && errno == EINTR && !g_stop) continue;
        if (w <= 0) return -1;
        p += w;
        n -= (size_t)w;
    }
    return 0;
}

static void send_response(int fd, int status, const char *type, const char *body, size_t len) {
    char head[256];
    int n = snprintf(head, sizeof(head),
                     "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
                     status, http_reason(status), type, len);
    if (send_all(fd, head, (size_t)n) == 0 && len) send_all(fd, body, len);
}

static void send_error(int fd, int status, const char *message) {
    sb_t b = {0};
    sb_puts(&b, "{\"error\":{\"message\":");
    sb_json_str(&b, message, strlen(message));
    sb_printf(&b, ",\"type\":\"%s\",\"param\":null,\"code\":null}}",
              status >= 500 ? "server_error" : "invalid_request_error");
    if (!b.oom) send_response(fd, status, "application/json", b.p, b.len);
    sb_free(&b);
}

static void send_json(int fd, sb_t *b) {
    if (b->oom) send_error(fd, 500, "out of memory");
    else send_response(fd, 200, "application/json", b->p, b->len);
}

/* ---- request parameters ---- */

static int get_number(const json_t *body, const char *key, double lo, double hi, double *out, char *err, size_t errlen) {
    const json_t *v = json_get(body, key);
    if (!v || v->type == JSON_NULL) return 1;
    if (v->type != JSON_NUMBER || v->number < lo || v->number > hi) {
        snprintf(err, errlen, "'%s' must be a number between %g and %g", key, lo, hi);
        return 0;
    }
    *out = v->number;
    return 1;
}

static int get_int(const json_t *body, const char *key, double lo, double hi, double *out, char *err, size_t errlen) {
    double v = *out;
    if (!get_number(body, key, lo, hi, &v, err, errlen)) return 0;
    if (v != (double)(long long)v) {
        snprintf(err, errlen, "'%s' must be an integer", key);
        return 0;
    }
    *out = v;
    return 1;
}

static int parse_params(const json_t *body, int default_no_think, params_t *p, char *err, size_t errlen) {
    memset(p, 0, sizeof(*p));
    p->no_think = default_no_think;
    double temp = 1.0, top_p = 1.0, top_k = 40, max_tokens = -1, seed = -1, n = 1;
    if (!get_number(body, "temperature", 0, 2, &temp, err, errlen) ||
        !get_number(body, "top_p", 0, 1, &top_p, err, errlen) ||
        !get_int(body, "top_k", 0, 1e9, &top_k, err, errlen) ||
        !get_int(body, "max_tokens", 1, 1e9, &max_tokens, err, errlen) ||
        !get_int(body, "max_completion_tokens", 1, 1e9, &max_tokens, err, errlen) ||
        !get_int(body, "seed", -9.2e18, 9.2e18, &seed, err, errlen) ||
        !get_int(body, "n", 1, 1e9, &n, err, errlen))
        return 0;
    if (n != 1) {
        snprintf(err, errlen, "only n=1 is supported");
        return 0;
    }
    if (top_p <= 0) {
        snprintf(err, errlen, "'top_p' must be greater than 0");
        return 0;
    }
    const json_t *mod = json_get(body, "model");
    if (mod && mod->type != JSON_NULL && mod->type != JSON_STRING) {
        snprintf(err, errlen, "'model' must be a string");
        return 0;
    }
    const json_t *v = json_get(body, "stream");
    if (v && v->type != JSON_NULL && v->type != JSON_BOOL) {
        snprintf(err, errlen, "'stream' must be a boolean");
        return 0;
    }
    p->stream = v && v->type == JSON_BOOL && v->boolean;
    const json_t *so = json_get(body, "stream_options");
    if (so && so->type != JSON_NULL) {
        if (so->type != JSON_OBJECT) {
            snprintf(err, errlen, "'stream_options' must be an object");
            return 0;
        }
        const json_t *iu = json_get(so, "include_usage");
        if (iu && iu->type != JSON_NULL) {
            if (iu->type != JSON_BOOL) {
                snprintf(err, errlen, "'stream_options.include_usage' must be a boolean");
                return 0;
            }
            p->include_usage = iu->boolean;
        }
    }

    const json_t *stop = json_get(body, "stop");
    if (stop && stop->type == JSON_STRING) {
        if (stop->len) {
            p->stop[0] = stop->str;
            p->stop_len[0] = stop->len;
            p->n_stop = 1;
        }
    } else if (stop && stop->type == JSON_ARRAY) {
        if (stop->count > MAX_STOPS) {
            snprintf(err, errlen, "at most %d stop sequences are supported", MAX_STOPS);
            return 0;
        }
        for (size_t i = 0; i < stop->count; i++) {
            if (stop->items[i].type != JSON_STRING) {
                snprintf(err, errlen, "'stop' entries must be strings");
                return 0;
            }
            if (!stop->items[i].len) continue;
            p->stop[p->n_stop] = stop->items[i].str;
            p->stop_len[p->n_stop++] = stop->items[i].len;
        }
    } else if (stop && stop->type != JSON_NULL) {
        snprintf(err, errlen, "'stop' must be a string or an array of strings");
        return 0;
    }

    const char *unsupported[] = {"tools", "functions", "tool_choice", "function_call"};
    for (size_t i = 0; i < sizeof(unsupported) / sizeof(*unsupported); i++) {
        const json_t *u = json_get(body, unsupported[i]);
        if (u && u->type != JSON_NULL && !(u->type == JSON_ARRAY && u->count == 0)) {
            snprintf(err, errlen, "'%s' is not supported (tool calling is not implemented)", unsupported[i]);
            return 0;
        }
    }
    const json_t *lp = json_get(body, "logprobs");
    if (lp && ((lp->type == JSON_BOOL && lp->boolean) || lp->type == JSON_NUMBER)) {
        snprintf(err, errlen, "'logprobs' is not supported");
        return 0;
    }
    const json_t *rf = json_get(body, "response_format");
    const json_t *rft = json_get(rf, "type");
    if (rf && rf->type != JSON_NULL && !(rft && rft->type == JSON_STRING && !strcmp(rft->str, "text"))) {
        snprintf(err, errlen, "'response_format' other than text is not supported");
        return 0;
    }
    const char *penalties[] = {"presence_penalty", "frequency_penalty"};
    for (size_t i = 0; i < sizeof(penalties) / sizeof(*penalties); i++) {
        const json_t *pv = json_get(body, penalties[i]);
        if (pv && pv->type != JSON_NULL && (pv->type != JSON_NUMBER || pv->number != 0.0)) {
            snprintf(err, errlen, "'%s' other than 0 is not supported", penalties[i]);
            return 0;
        }
    }
    const json_t *lb = json_get(body, "logit_bias");
    if (lb && lb->type != JSON_NULL && (lb->type != JSON_OBJECT || lb->count != 0)) {
        snprintf(err, errlen, "'logit_bias' is not supported");
        return 0;
    }
    const json_t *bo = json_get(body, "best_of");
    if (bo && bo->type != JSON_NULL && (bo->type != JSON_NUMBER || bo->number != 1.0)) {
        snprintf(err, errlen, "only best_of=1 is supported");
        return 0;
    }
    const json_t *ec = json_get(body, "echo");
    if (ec && ec->type != JSON_NULL && (ec->type != JSON_BOOL || ec->boolean)) {
        snprintf(err, errlen, "'echo' is not supported");
        return 0;
    }
    const json_t *sf = json_get(body, "suffix");
    if (sf && sf->type != JSON_NULL && (sf->type != JSON_STRING || sf->len != 0)) {
        snprintf(err, errlen, "'suffix' is not supported");
        return 0;
    }
    const json_t *ctk = json_get(body, "chat_template_kwargs");
    if (ctk && ctk->type != JSON_NULL) {
        if (ctk->type != JSON_OBJECT) {
            snprintf(err, errlen, "'chat_template_kwargs' must be an object");
            return 0;
        }
        const json_t *etk = json_get(ctk, "enable_thinking");
        if (etk && etk->type != JSON_NULL) {
            if (etk->type != JSON_BOOL) {
                snprintf(err, errlen, "'chat_template_kwargs.enable_thinking' must be a boolean");
                return 0;
            }
            p->no_think = !etk->boolean;
        }
    }
    const json_t *et = json_get(body, "enable_thinking");
    if (et && et->type != JSON_NULL) {
        if (et->type != JSON_BOOL) {
            snprintf(err, errlen, "'enable_thinking' must be a boolean");
            return 0;
        }
        p->no_think = !et->boolean;
    }

    p->temp = (float)temp;
    p->top_p = (float)top_p;
    p->top_k = (int)top_k;
    p->max_tokens = (int)max_tokens;
    p->seed = seed >= 0 ? (uint64_t)seed : (uint64_t)time(NULL) ^ ((uint64_t)clock() << 20);
    return 1;
}

/* Validates the messages and renders them in the model's chat format. */
static int render_chat(chat_format_t fmt, const json_t *messages, int no_think, sb_t *out, char *err, size_t errlen) {
    if (!messages || messages->type != JSON_ARRAY || messages->count == 0) {
        snprintf(err, errlen, "'messages' must be a non-empty array");
        return 0;
    }
    size_t n = messages->count;
    chat_msg_t *msgs = calloc(n, sizeof(chat_msg_t));
    sb_t *bodies = calloc(n, sizeof(sb_t));
    int ok = msgs && bodies;
    if (!ok) snprintf(err, errlen, "out of memory");
    for (size_t i = 0; ok && i < n; i++) {
        const json_t *msg = &messages->items[i];
        const json_t *role = json_get(msg, "role"), *content = json_get(msg, "content");
        if (!role || role->type != JSON_STRING) {
            snprintf(err, errlen, "messages[%zu].role must be a string", i);
            ok = 0;
            break;
        }
        const char *r = role->str;
        if (!strcmp(r, "developer")) r = "system";
        if (strcmp(r, "system") && strcmp(r, "user") && strcmp(r, "assistant")) {
            snprintf(err, errlen, "messages[%zu].role '%.32s' is not supported (use system, user or assistant)", i, role->str);
            ok = 0;
            break;
        }
        if (content && content->type == JSON_STRING) {
            sb_put(&bodies[i], content->str, content->len);
        } else if (content && content->type == JSON_ARRAY) {
            for (size_t k = 0; k < content->count && ok; k++) {
                const json_t *part = &content->items[k];
                const json_t *type = json_get(part, "type"), *text = json_get(part, "text");
                if (!type || type->type != JSON_STRING || strcmp(type->str, "text") || !text ||
                    text->type != JSON_STRING) {
                    snprintf(err, errlen, "messages[%zu].content: only text parts are supported", i);
                    ok = 0;
                } else {
                    sb_put(&bodies[i], text->str, text->len);
                }
            }
        } else if (!(content && content->type == JSON_NULL && !strcmp(r, "assistant"))) {
            snprintf(err, errlen, "messages[%zu].content must be a string or an array of text parts", i);
            ok = 0;
        }
        if (ok) msgs[i] = (chat_msg_t){r, bodies[i].p ? bodies[i].p : "", bodies[i].len};
    }
    if (ok) chat_render_opts(fmt, msgs, (int)n, no_think, out);
    for (size_t i = 0; bodies && i < n; i++) sb_free(&bodies[i]);
    free(bodies);
    free(msgs);
    return ok;
}

/* ---- generation ---- */

typedef int (*emit_fn)(void *user, const char *text, size_t len);

typedef struct {
    int prompt_tokens, completion_tokens, reused_tokens;
    const char *finish; /* "stop", "length", or NULL if aborted */
} gen_result_t;

static int find_bytes(const char *h, size_t hn, size_t from, const char *n, size_t nn, size_t *at) {
    for (size_t i = from; i + nn <= hn; i++)
        if (!memcmp(h + i, n, nn)) {
            *at = i;
            return 1;
        }
    return 0;
}

static int eval_prompt(server_t *s, const int32_t *ids, int n, int want_draft, int *reused, int *draft_synced) {
    *draft_synced = 0;
    int keep = 0;
    if (nc_pos(s->ctx) == s->n_cache) {
        /* Always evaluate at least one token so logits are populated for the prompt's end. */
        int limit = s->n_cache < n - 1 ? s->n_cache : n - 1;
        while (keep < limit && ids[keep] == s->cache[keep]) keep++;
    }
    if (keep == 0) {
        nc_reset(s->ctx);
        s->n_cache = 0;
    } else if (keep < s->n_cache) {
        nc_truncate(s->ctx, keep);
        s->n_cache = keep;
    }
    if (nc_eval(s->ctx, ids + keep, n - keep, 0)) {
        nc_reset(s->ctx);
        s->n_cache = 0;
        *reused = 0;
        return -1;
    }
    memcpy(s->cache + keep, ids + keep, sizeof(int32_t) * (size_t)(n - keep));
    s->n_cache = n;
    *reused = keep;

    if (!want_draft || !s->dctx) return 0;
    for (int i = 0; i < n; i++)
        if (ids[i] < 0 || ids[i] >= s->dm->n_vocab) return 0;

    int dkeep = 0;
    if (nc_pos(s->dctx) == s->n_dcache) {
        int limit = s->n_dcache < n ? s->n_dcache : n;
        while (dkeep < limit && ids[dkeep] == s->dcache[dkeep]) dkeep++;
    }
    if (dkeep == 0) {
        nc_reset(s->dctx);
        s->n_dcache = 0;
    } else if (dkeep < s->n_dcache) {
        nc_truncate(s->dctx, dkeep);
        s->n_dcache = dkeep;
    }
    if (dkeep < n) {
        if (nc_eval(s->dctx, ids + dkeep, n - dkeep, 0)) {
            nc_reset(s->dctx);
            s->n_dcache = 0;
            return 0;
        }
        memcpy(s->dcache + dkeep, ids + dkeep, sizeof(int32_t) * (size_t)(n - dkeep));
        s->n_dcache = n;
    }
    *draft_synced = 1;
    return 0;
}

typedef struct {
    server_t *s;
    const params_t *p;
    emit_fn emit;
    void *user;
    gen_result_t *res;
    sb_t text;
    size_t emitted, max_stop;
    int hit_stop, aborted, oom;
} stream_buf_t;

/* Appends `id`'s piece, checks text stop sequences, and flushes UTF-8-safe bytes. Returns nonzero to stop. */
static int push_token(stream_buf_t *b, int32_t id) {
    size_t plen;
    const char *piece = tok_piece(b->s->tok, id, &plen);
    if (piece) sb_put(&b->text, piece, plen);
    if (b->text.oom) {
        b->oom = 1;
        b->aborted = 1;
        return 1;
    }

    size_t at, cut = b->text.len;
    int hit = 0;
    /* Emitted bytes never start a stop match (they were held back), so searching from there suffices. */
    for (int k = 0; k < b->p->n_stop; k++) {
        if (find_bytes(b->text.p, b->text.len, b->emitted, b->p->stop[k], b->p->stop_len[k], &at) && at < cut) {
            cut = at;
            hit = 1;
        }
    }
    if (hit) {
        if (cut > b->emitted && b->emit(b->user, b->text.p + b->emitted, cut - b->emitted)) b->aborted = 1;
        else b->hit_stop = 1;
        b->emitted = cut;
        b->text.len = cut;
        return 1;
    }
    /* Hold back bytes that could still begin a stop sequence or finish a UTF-8 character. */
    size_t hold = b->max_stop ? b->max_stop - 1 : 0;
    size_t safe = utf8_complete_prefix(b->text.p, b->text.len > hold ? b->text.len - hold : 0);
    if (safe > b->emitted) {
        if (b->emit(b->user, b->text.p + b->emitted, safe - b->emitted)) {
            b->aborted = 1;
            return 1;
        }
        b->emitted = safe;
    }
    return 0;
}

static int spec_emit(void *user, int32_t id) {
    stream_buf_t *b = user;
    /* Record token id for KV cache sync; nc_spec_generate may keep batch[i] in ctx even if g_stop fires. */
    b->s->cache[b->s->n_cache + b->res->completion_tokens] = id;
    if (g_stop) {
        b->aborted = 1;
        return 1;
    }
    b->res->completion_tokens++;
    return push_token(b, id);
}

static int generate(server_t *s, const int32_t *ids, int n_ids, const params_t *p, emit_fn emit, void *user,
                    gen_result_t *res) {
    memset(res, 0, sizeof(*res));
    res->prompt_tokens = n_ids;
    int draft_synced = 0;
    if (eval_prompt(s, ids, n_ids, p->temp <= 0.0f, &res->reused_tokens, &draft_synced)) return -1;
    nc_sampler_seed(s->sampler, p->seed);

    int room = s->n_ctx - n_ids;
    int max_tokens = p->max_tokens > 0 && p->max_tokens < room ? p->max_tokens : room;
    size_t max_stop = 0;
    for (int i = 0; i < p->n_stop; i++)
        if (p->stop_len[i] > max_stop) max_stop = p->stop_len[i];

    stream_buf_t sb = {s, p, emit, user, res, {0}, 0, max_stop, 0, 0, 0};
    int rc = 0;
    if (draft_synced) {
        int n_gen = nc_spec_generate(s->ctx, s->dctx, s->draft_n, s->draft_p, max_tokens, s->stop_ids, s->n_stop,
                                     spec_emit, &sb, NULL);
        if (n_gen < 0 || sb.oom) {
            nc_reset(s->ctx);
            s->n_cache = 0;
            nc_reset(s->dctx);
            s->n_dcache = 0;
            sb_free(&sb.text);
            return -1;
        }
        s->n_cache = nc_pos(s->ctx);
        s->n_dcache = nc_pos(s->dctx);
        if (s->n_dcache > n_ids)
            memcpy(s->dcache + n_ids, s->cache + n_ids, sizeof(int32_t) * (size_t)(s->n_dcache - n_ids));

        if (sb.aborted || g_stop) res->finish = NULL;
        else if (sb.hit_stop) res->finish = "stop";
        else if (n_gen < max_tokens && nc_pos(s->ctx) < nc_ctx_size(s->ctx)) res->finish = "stop";
        else res->finish = "length";
    } else {
        res->finish = "length";
        for (int i = 0; i < max_tokens; i++) {
            if (g_stop) {
                sb.aborted = 1;
                break;
            }
            int32_t id = nc_sample(s->sampler, nc_logits(s->ctx), p->temp, p->top_k, p->top_p);
            int is_stop = 0;
            for (int k = 0; k < s->n_stop; k++) is_stop |= id == s->stop_ids[k];
            if (is_stop) {
                res->finish = "stop";
                break;
            }
            res->completion_tokens++;
            if (push_token(&sb, id)) break;
            if (i + 1 == max_tokens) break;
            if (nc_eval(s->ctx, &id, 1, 0)) break;
            s->cache[s->n_cache++] = id;
        }
        if (sb.oom) rc = -1;
        else if (sb.aborted || g_stop) res->finish = NULL;
        else if (sb.hit_stop) res->finish = "stop";
    }
    if (rc == 0 && res->finish && sb.text.len > sb.emitted &&
        emit(user, sb.text.p + sb.emitted, sb.text.len - sb.emitted))
        res->finish = NULL;
    sb_free(&sb.text);
    return rc;
}

/* ---- responses ---- */

typedef struct {
    server_t *s;
    int fd, chat;
    char id[48];
    long created;
    sb_t out; /* non-streaming: accumulated text */
} reply_t;

static int emit_buffer(void *user, const char *t, size_t n) {
    reply_t *r = user;
    sb_put(&r->out, t, n);
    return r->out.oom ? -1 : 0;
}

static int send_sse(reply_t *r, sb_t *chunk) {
    if (chunk->oom) return -1;
    if (send_all(r->fd, "data: ", 6) || send_all(r->fd, chunk->p, chunk->len) || send_all(r->fd, "\n\n", 2))
        return -1;
    return 0;
}

static void chunk_head(reply_t *r, sb_t *b) {
    sb_puts(b, "{\"id\":");
    sb_json_str(b, r->id, strlen(r->id));
    sb_printf(b, ",\"object\":\"%s\",\"created\":%ld,\"model\":", r->chat ? "chat.completion.chunk" : "text_completion",
              r->created);
    sb_json_str(b, r->s->model_id, strlen(r->s->model_id));
}

static int emit_stream(void *user, const char *t, size_t n) {
    reply_t *r = user;
    sb_t b = {0};
    chunk_head(r, &b);
    if (r->chat) {
        sb_puts(&b, ",\"choices\":[{\"index\":0,\"delta\":{\"content\":");
        sb_json_str(&b, t, n);
        sb_puts(&b, "},\"finish_reason\":null}]}");
    } else {
        sb_puts(&b, ",\"choices\":[{\"text\":");
        sb_json_str(&b, t, n);
        sb_puts(&b, ",\"index\":0,\"logprobs\":null,\"finish_reason\":null}]}");
    }
    int rc = send_sse(r, &b);
    sb_free(&b);
    return rc;
}

static void usage_json(sb_t *b, const gen_result_t *g) {
    sb_printf(b, "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}", g->prompt_tokens,
              g->completion_tokens, g->prompt_tokens + g->completion_tokens);
}

static void handle_generation(server_t *s, int fd, const json_t *body, int chat, gen_result_t *log) {
    char err[256] = "";
    params_t p;
    if (!parse_params(body, s->no_think, &p, err, sizeof(err))) {
        send_error(fd, 400, err);
        return;
    }
    sb_t prompt = {0};
    if (chat) {
        if (!render_chat(s->fmt, json_get(body, "messages"), p.no_think, &prompt, err, sizeof(err))) {
            send_error(fd, 400, err);
            sb_free(&prompt);
            return;
        }
    } else {
        const json_t *pr = json_get(body, "prompt");
        if (pr && pr->type == JSON_ARRAY && pr->count == 1) pr = &pr->items[0];
        if (!pr || pr->type != JSON_STRING) {
            send_error(fd, 400, "'prompt' must be a string (arrays of one string are accepted)");
            return;
        }
        sb_put(&prompt, pr->str, pr->len);
    }
    if (prompt.oom) {
        send_error(fd, 500, "out of memory");
        sb_free(&prompt);
        return;
    }
    /* Chat templates carry special tokens (and BOS); raw completion prompts are plain text, like the CLI. */
    size_t bos = !chat && tok_add_bos(s->tok) && prompt.len ? 1 : 0;
    size_t nt = 0;
    int32_t *ids = tok_encode_alloc(s->tok, prompt.p ? prompt.p : "", prompt.len, chat, bos, 0, &nt);
    if (!ids) {
        send_error(fd, 500, "tokenization failed");
        sb_free(&prompt);
        return;
    }
    size_t n = nt + bos;
    if (bos) ids[0] = tok_bos(s->tok);
    sb_free(&prompt);
    if (n == 0) {
        send_error(fd, 400, "prompt is empty");
        free(ids);
        return;
    }
    if (n >= (size_t)s->n_ctx) {
        snprintf(err, sizeof(err), "prompt is %zu tokens; the context holds %d (start the server with a larger -c)", n,
                 s->n_ctx);
        send_error(fd, 400, err);
        free(ids);
        return;
    }

    reply_t r = {s, fd, chat, "", (long)time(NULL), {0}};
    snprintf(r.id, sizeof(r.id), "%s-%llx%08llx", chat ? "chatcmpl" : "cmpl", ++s->req_counter,
             (unsigned long long)r.created & 0xFFFFFFFFull);
    gen_result_t g;
    if (p.stream) {
        const char *head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                           "Connection: close\r\n\r\n";
        if (send_all(fd, head, strlen(head))) {
            free(ids);
            return;
        }
        if (chat) {
            sb_t b = {0};
            chunk_head(&r, &b);
            sb_puts(&b, ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}");
            int bad = send_sse(&r, &b);
            sb_free(&b);
            if (bad) {
                free(ids);
                return;
            }
        }
        if (generate(s, ids, (int)n, &p, emit_stream, &r, &g) == 0 && g.finish) {
            sb_t b = {0};
            chunk_head(&r, &b);
            if (chat) sb_printf(&b, ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}]}", g.finish);
            else sb_printf(&b, ",\"choices\":[{\"text\":\"\",\"index\":0,\"logprobs\":null,\"finish_reason\":\"%s\"}]}", g.finish);
            int bad = send_sse(&r, &b);
            if (!bad && p.include_usage) {
                b.len = 0;
                chunk_head(&r, &b);
                sb_puts(&b, ",\"choices\":[],");
                usage_json(&b, &g);
                sb_puts(&b, "}");
                bad = send_sse(&r, &b);
            }
            if (!bad) send_all(fd, "data: [DONE]\n\n", 14);
            sb_free(&b);
        }
    } else {
        if (generate(s, ids, (int)n, &p, emit_buffer, &r, &g) || !g.finish) {
            if (!g_stop) send_error(fd, 500, "generation failed");
        } else {
            sb_t b = {0};
            sb_puts(&b, "{\"id\":");
            sb_json_str(&b, r.id, strlen(r.id));
            sb_printf(&b, ",\"object\":\"%s\",\"created\":%ld,\"model\":", chat ? "chat.completion" : "text_completion",
                      r.created);
            sb_json_str(&b, s->model_id, strlen(s->model_id));
            sb_puts(&b, ",\"choices\":[{\"index\":0,");
            if (chat) {
                sb_puts(&b, "\"message\":{\"role\":\"assistant\",\"content\":");
                sb_json_str(&b, r.out.p ? r.out.p : "", r.out.len);
                sb_puts(&b, "},");
            } else {
                sb_puts(&b, "\"text\":");
                sb_json_str(&b, r.out.p ? r.out.p : "", r.out.len);
                sb_puts(&b, ",\"logprobs\":null,");
            }
            sb_printf(&b, "\"finish_reason\":\"%s\"}],", g.finish);
            usage_json(&b, &g);
            sb_puts(&b, "}");
            send_json(fd, &b);
            sb_free(&b);
        }
    }
    *log = g;
    sb_free(&r.out);
    free(ids);
}

/* ---- connection handling ---- */

static int read_more(int fd, char *buf, size_t cap, size_t *got, double deadline) {
    if (*got >= cap) return -1;
    while (!g_stop && now_sec() < deadline) {
        ssize_t r = recv(fd, buf + *got, cap - *got, 0);
        if (r > 0) {
            *got += (size_t)r;
            return 0;
        }
        if (r == 0) return -1;
        if (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) return -1;
    }
    return -2;
}

static int check_bearer_auth(const http_req_t *req, const char *api_key) {
    if (req->auth_too_long) return 0;
    const char *a = req->auth;
    if ((a[0] != 'B' && a[0] != 'b') || (a[1] != 'e' && a[1] != 'E') ||
        (a[2] != 'a' && a[2] != 'A') || (a[3] != 'r' && a[3] != 'R') ||
        (a[4] != 'e' && a[4] != 'E') || (a[5] != 'r' && a[5] != 'R') ||
        a[6] != ' ') {
        return 0;
    }
    const char *tok = a + 7;
    while (*tok == ' ') tok++;
    size_t tlen = strlen(tok);
    size_t klen = strlen(api_key);
    /* Fixed-work comparison up to klen without reading past tok's NUL. */
    volatile unsigned char diff = (unsigned char)(tlen != klen);
    for (size_t i = 0, j = 0; i < klen; i++) {
        unsigned char tc = j < tlen ? (unsigned char)tok[j++] : 0;
        diff |= tc ^ (unsigned char)api_key[i];
    }
    return diff == 0;
}

static void handle_connection(server_t *s, int fd) {
    double t0 = now_sec(), deadline = t0 + REQUEST_DEADLINE_SEC;
    char *buf = s->buf;
    size_t cap = HTTP_MAX_HEAD + HTTP_MAX_BODY, got = 0;
    http_req_t req;
    int st;
    while ((st = http_parse_head(buf, got, &req)) == 0) {
        int r = read_more(fd, buf, HTTP_MAX_HEAD < cap ? HTTP_MAX_HEAD : cap, &got, deadline);
        if (r == -2) {
            if (got) send_error(fd, 408, "request timed out");
            return;
        }
        if (r < 0) return;
    }
    if (st != 1) {
        send_error(fd, st, "malformed or unsupported HTTP request");
        fprintf(stderr, "[serve] rejected request: %d %s\n", st, http_reason(st));
        return;
    }
    if (s->loopback && req.host[0] && !http_host_is_loopback(req.host)) {
        send_error(fd, 403, "Host header does not name this loopback server");
        return;
    }
    int is_get = !strcmp(req.method, "GET"), is_post = !strcmp(req.method, "POST");
    if (s->api_key && !(is_get && !strcmp(req.path, "/health")) && !check_bearer_auth(&req, s->api_key)) {
        send_error(fd, 401, "invalid or missing API key");
        return;
    }
    const char *path = req.path;
    if (!strncmp(path, "/v1/", 4)) path += 3;

    if (!strcmp(path, "/health") || !strcmp(path, "/models")) {
        if (!is_get) {
            send_error(fd, 405, "use GET");
            return;
        }
        sb_t b = {0};
        if (!strcmp(path, "/health")) {
            sb_puts(&b, "{\"status\":\"ok\"}");
        } else {
            sb_puts(&b, "{\"object\":\"list\",\"data\":[{\"id\":");
            sb_json_str(&b, s->model_id, strlen(s->model_id));
            sb_printf(&b, ",\"object\":\"model\",\"created\":%ld,\"owned_by\":\"neoncoder\"}]}", (long)time(NULL));
        }
        send_json(fd, &b);
        sb_free(&b);
        return;
    }
    int chat = !strcmp(path, "/chat/completions");
    if (!chat && strcmp(path, "/completions")) {
        send_error(fd, 404, "unknown endpoint");
        return;
    }
    if (!is_post) {
        send_error(fd, 405, "use POST");
        return;
    }
    if (!req.json) {
        send_error(fd, 415, "Content-Type must be application/json");
        return;
    }
    if (!req.has_length) {
        send_error(fd, 411, "Content-Length is required");
        return;
    }
    if (req.expect_continue && send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n", 25)) return;
    while (got < req.head_len + req.content_length) {
        int r = read_more(fd, buf, req.head_len + req.content_length, &got, deadline);
        if (r == -2) {
            send_error(fd, 408, "request body timed out");
            return;
        }
        if (r < 0) return;
    }
    char err[128];
    json_doc_t *doc = json_parse(buf + req.head_len, req.content_length, err, sizeof(err));
    if (!doc || json_root(doc)->type != JSON_OBJECT) {
        char msg[192];
        snprintf(msg, sizeof(msg), "invalid JSON body: %s", doc ? "expected an object" : err);
        send_error(fd, 400, msg);
        json_free(doc);
        return;
    }
    gen_result_t g = {0};
    double tg = now_sec();
    handle_generation(s, fd, json_root(doc), chat, &g);
    json_free(doc);
    double dt = now_sec() - tg;
    if (g.prompt_tokens)
        fprintf(stderr, "[serve] %s %d prompt tokens (%d reused), %d generated in %.2f s (%.1f tok/s), finish=%s\n",
                req.path, g.prompt_tokens, g.reused_tokens, g.completion_tokens, dt,
                dt > 0 ? g.completion_tokens / dt : 0.0, g.finish ? g.finish : "aborted");
}

/*
 * Closing with unread input makes the kernel send RST, which can destroy an
 * error response the client hasn't read yet. Half-close, then briefly drain.
 */
static void linger_close(int fd) {
    shutdown(fd, SHUT_WR);
    struct timeval tv = {1, 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    char sink[16384];
    size_t total = 0;
    double deadline = now_sec() + 2.0;
    while (total < 2 * (HTTP_MAX_HEAD + HTTP_MAX_BODY) && now_sec() < deadline) {
        ssize_t r = recv(fd, sink, sizeof(sink), 0);
        if (r <= 0) break;
        total += (size_t)r;
    }
    close(fd);
}

/* ---- bounded FIFO request queue ---- */

typedef struct {
    int fds[QUEUE_CAP];
    int head, tail, count;
    int stop;
    pthread_mutex_t mu;
    pthread_cond_t cv;
} fd_queue_t;

typedef struct {
    server_t *s;
    fd_queue_t *q;
} worker_arg_t;

static void *serve_worker(void *arg) {
    worker_arg_t *w = (worker_arg_t *)arg;
    for (;;) {
        pthread_mutex_lock(&w->q->mu);
        while (w->q->count == 0 && !w->q->stop)
            pthread_cond_wait(&w->q->cv, &w->q->mu);
        if (w->q->stop) {
            pthread_mutex_unlock(&w->q->mu);
            break;
        }
        int fd = w->q->fds[w->q->head];
        w->q->head = (w->q->head + 1) % QUEUE_CAP;
        w->q->count--;
        pthread_mutex_unlock(&w->q->mu);

        handle_connection(w->s, fd);
        linger_close(fd);
    }
    return NULL;
}

/* ---- setup ---- */

static void serve_usage(const char *argv0) {
    fprintf(stderr,
            "usage: %s serve -m model.gguf [options]\n"
            "  --host ADDR     address to listen on (default 127.0.0.1; anything else exposes the model on your network)\n"
            "  --port N        port (default 8080; 0 picks a free one)\n"
            "  -t N            threads\n"
            "  -c N            context size (default 4096)\n"
            "  --precise       fp32 activations in every matmul\n"
            "  --no-think      default Qwen3 thinking off (overridable via enable_thinking)\n"
            "  --api-key KEY   require Authorization: Bearer KEY on /v1/* endpoints\n"
            "  --draft PATH    speculative decoding with this smaller model of the same family (greedy requests)\n"
            "  --draft-n N     most tokens the draft proposes per step (default 4)\n"
            "  --draft-p P     the draft stops proposing when its top token's probability < P (default 0.7)\n"
            "Endpoints: GET /v1/models, POST /v1/chat/completions, POST /v1/completions, GET /health\n",
            argv0);
}

int nc_default_threads(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
#ifdef __APPLE__
    /* Efficiency cores slow memory-bound matvec down; use performance cores when known. */
    int perf = 0;
    size_t sz = sizeof(perf);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &perf, &sz, NULL, 0) == 0 && perf > 0) n = perf;
#endif
    return n > 0 ? (int)n : 4;
}

int serve_main(int argc, char **argv) {
    const char *model_path = NULL, *host = "127.0.0.1", *api_key = NULL, *draft_path = NULL;
    int port = 8080, n_threads = 0, n_ctx = 4096, precise = 0, no_think = 0, draft_n = 4;
    float draft_p = 0.7f;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        int more = i + 1 < argc;
        if (!strcmp(a, "-m") && more) model_path = argv[++i];
        else if (!strcmp(a, "--host") && more) host = argv[++i];
        else if (!strcmp(a, "--port") && more) port = atoi(argv[++i]);
        else if (!strcmp(a, "-t") && more) n_threads = atoi(argv[++i]);
        else if (!strcmp(a, "-c") && more) n_ctx = atoi(argv[++i]);
        else if (!strcmp(a, "--precise")) precise = 1;
        else if (!strcmp(a, "--no-think")) no_think = 1;
        else if (!strcmp(a, "--api-key") && more) api_key = argv[++i];
        else if (!strcmp(a, "--draft") && more) draft_path = argv[++i];
        else if (!strcmp(a, "--draft-n") && more) draft_n = atoi(argv[++i]);
        else if (!strcmp(a, "--draft-p") && more) draft_p = strtof(argv[++i], NULL);
        else {
            serve_usage("neoncoder");
            return 2;
        }
    }
    if (!model_path || port < 0 || port > 65535 || n_ctx < 16 || (api_key && !api_key[0])) {
        serve_usage("neoncoder");
        return 2;
    }
    if (n_threads <= 0) n_threads = nc_default_threads();

    int rc = 1, lfd = -1;
    struct addrinfo *ai = NULL;
    server_t s = {0};
    char err[512];
    s.m = nc_model_load(model_path, err, sizeof(err));
    if (!s.m) {
        fprintf(stderr, "error: %s\n", err);
        goto cleanup;
    }
    s.tok = tok_load(s.m->gguf, err, sizeof(err));
    s.ctx = s.tok ? nc_ctx_create(s.m, n_ctx, n_threads, precise, err, sizeof(err)) : NULL;
    s.sampler = nc_sampler_create(s.m->n_vocab);
    s.cache = malloc(sizeof(int32_t) * (size_t)n_ctx);
    s.buf = malloc(HTTP_MAX_HEAD + HTTP_MAX_BODY);
    if (!s.tok || !s.ctx || !s.sampler || !s.cache || !s.buf) {
        fprintf(stderr, "error: %s\n", s.tok && s.ctx ? "out of memory" : err);
        goto cleanup;
    }
    if (draft_path) {
        s.dm = nc_model_load(draft_path, err, sizeof(err));
        if (!s.dm) {
            fprintf(stderr, "error: draft: %s\n", err);
            goto cleanup;
        }
        if (!nc_same_vocab(s.m, s.dm)) {
            fprintf(stderr, "error: the draft model's vocabulary differs from the target's\n");
            goto cleanup;
        }
        s.dctx = nc_ctx_create(s.dm, n_ctx, n_threads, precise, err, sizeof(err));
        s.dcache = malloc(sizeof(int32_t) * (size_t)n_ctx);
        if (!s.dctx || !s.dcache) {
            fprintf(stderr, "error: draft: %s\n", s.dctx ? "out of memory" : err);
            goto cleanup;
        }
    }
    s.n_ctx = n_ctx;
    s.no_think = no_think;
    s.draft_n = draft_n;
    s.draft_p = draft_p;
    s.api_key = api_key;
    s.n_stop = chat_stop_ids(s.tok, s.stop_ids, 8);
    s.fmt = chat_format(s.m->gguf);
    gguf_str_t name;
    if (gguf_get_str(s.m->gguf, "general.name", &name) && name.len) {
        snprintf(s.model_id, sizeof(s.model_id), "%.*s", (int)(name.len < 100 ? name.len : 100), name.ptr);
    } else {
        const char *base = strrchr(model_path, '/');
        snprintf(s.model_id, sizeof(s.model_id), "%s", base ? base + 1 : model_path);
    }

    struct addrinfo hints = {0};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE | AI_NUMERICSERV;
    char port_s[8];
    snprintf(port_s, sizeof(port_s), "%d", port);
    int gai = getaddrinfo(host, port_s, &hints, &ai);
    if (gai) {
        fprintf(stderr, "error: cannot resolve %s: %s\n", host, gai_strerror(gai));
        goto cleanup;
    }
    struct addrinfo *a;
    for (a = ai; a; a = a->ai_next) {
        lfd = socket(a->ai_family, a->ai_socktype, a->ai_protocol);
        if (lfd < 0) continue;
        int one = 1;
        setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        if (bind(lfd, a->ai_addr, a->ai_addrlen) == 0 && listen(lfd, 16) == 0) break;
        close(lfd);
        lfd = -1;
    }
    if (lfd < 0) {
        fprintf(stderr, "error: cannot listen on %s:%d: %s\n", host, port, strerror(errno));
        goto cleanup;
    }
    struct sockaddr_storage ss;
    socklen_t sl = sizeof(ss);
    getsockname(lfd, (struct sockaddr *)&ss, &sl);
    char addr[INET6_ADDRSTRLEN] = "?";
    int bound_port = 0;
    if (ss.ss_family == AF_INET) {
        struct sockaddr_in *in = (struct sockaddr_in *)&ss;
        inet_ntop(AF_INET, &in->sin_addr, addr, sizeof(addr));
        bound_port = ntohs(in->sin_port);
        s.loopback = (ntohl(in->sin_addr.s_addr) >> 24) == 127;
    } else if (ss.ss_family == AF_INET6) {
        struct sockaddr_in6 *in6 = (struct sockaddr_in6 *)&ss;
        inet_ntop(AF_INET6, &in6->sin6_addr, addr, sizeof(addr));
        bound_port = ntohs(in6->sin6_port);
        s.loopback = IN6_IS_ADDR_LOOPBACK(&in6->sin6_addr);
    }
    freeaddrinfo(ai);
    ai = NULL;

    struct sigaction sa = {0};
    sa.sa_handler = on_signal;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    signal(SIGPIPE, SIG_IGN);

    fprintf(stderr, "neoncoder serve: model \"%s\", %d threads, context %d%s%s%s%s\n", s.model_id, n_threads, n_ctx,
            precise ? ", precise" : "", no_think ? ", no-think" : "", api_key ? ", api-key" : "",
            s.dctx ? ", draft" : "");
    fprintf(stderr, "neoncoder serve: listening on http://%s%s%s:%d/v1 (one request at a time; Ctrl-C to stop)\n",
            ss.ss_family == AF_INET6 ? "[" : "", addr, ss.ss_family == AF_INET6 ? "]" : "", bound_port);
    if (!s.loopback) fprintf(stderr, "neoncoder serve: warning: not bound to loopback; anyone who can reach this address can use the model\n");

    fd_queue_t q = { .mu = PTHREAD_MUTEX_INITIALIZER, .cv = PTHREAD_COND_INITIALIZER };
    worker_arg_t warg = { .s = &s, .q = &q };
    pthread_t worker;
    if (pthread_create(&worker, NULL, serve_worker, &warg) != 0) {
        fprintf(stderr, "error: cannot start worker thread\n");
        pthread_cond_destroy(&q.cv);
        pthread_mutex_destroy(&q.mu);
        goto cleanup;
    }

    while (!g_stop) {
        int fd = accept(lfd, NULL, NULL);
        if (fd < 0) {
            if (errno == EINTR || errno == ECONNABORTED) continue;
            fprintf(stderr, "[serve] accept failed: %s\n", strerror(errno));
            break;
        }
        struct timeval tv = {READ_TIMEOUT_SEC, 0};
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#ifdef SO_NOSIGPIPE
        int one = 1;
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
        pthread_mutex_lock(&q.mu);
        if (q.count < QUEUE_CAP) {
            q.fds[q.tail] = fd;
            q.tail = (q.tail + 1) % QUEUE_CAP;
            q.count++;
            pthread_cond_signal(&q.cv);
            pthread_mutex_unlock(&q.mu);
        } else {
            pthread_mutex_unlock(&q.mu);
            send_error(fd, 503, "server busy");
            linger_close(fd);
        }
    }
    fprintf(stderr, "\nneoncoder serve: shutting down\n");
    pthread_mutex_lock(&q.mu);
    q.stop = 1;
    pthread_cond_broadcast(&q.cv);
    pthread_mutex_unlock(&q.mu);
    pthread_join(worker, NULL);
    while (q.count > 0) {
        int fd = q.fds[q.head];
        q.head = (q.head + 1) % QUEUE_CAP;
        q.count--;
        close(fd);
    }
    pthread_cond_destroy(&q.cv);
    pthread_mutex_destroy(&q.mu);
    rc = 0;

cleanup:
    if (lfd >= 0) close(lfd);
    if (ai) freeaddrinfo(ai);
    free(s.buf);
    free(s.dcache);
    free(s.cache);
    nc_sampler_free(s.sampler);
    nc_ctx_free(s.dctx);
    nc_ctx_free(s.ctx);
    tok_free(s.tok);
    nc_model_free(s.dm);
    nc_model_free(s.m);
    return rc;
}
