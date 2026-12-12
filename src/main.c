#define _POSIX_C_SOURCE 200809L

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "chat.h"
#include "model.h"
#include "sample.h"
#include "server.h"
#include "spec.h"
#include "tokenizer.h"

#define NEONCODER_VERSION "1.1.0"

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void print_version(void) {
#if defined(__clang__)
    const char *cc = "clang " __clang_version__;
#elif defined(__GNUC__)
    const char *cc = "gcc " __VERSION__;
#else
    const char *cc = "unknown compiler";
#endif
#if defined(__ARM_FEATURE_DOTPROD)
    const char *sdot = "on";
#else
    const char *sdot = "off (widening-multiply fallback)";
#endif
    printf("neoncoder %s\nbuilt with %s, SDOT %s\n", NEONCODER_VERSION, cc, sdot);
}

static void usage(const char *argv0) {
    fprintf(stderr,
            "usage: %s -m model.gguf -p prompt [options]\n"
            "       %s serve -m model.gguf [--host ADDR] [--port N] [-t N] [-c N] [--precise] [--no-think] [--api-key KEY]\n"
            "       %s --version\n"
            "  -m PATH      GGUF model (qwen2, llama or glm4 architecture)\n"
            "  -p TEXT      prompt (use -f to read it from a file)\n"
            "  -f PATH      read the prompt from a file\n"
            "  -n N         max tokens to generate (default 256)\n"
            "  -t N         threads (default: performance cores, or all cores)\n"
            "  -c N         context size (default 4096)\n"
            "  --chat       wrap the prompt in the model's chat format\n"
            "  --no-think   skip Qwen3's <think> block (with --chat)\n"
            "  --system T   system message for --chat (default: the model's own)\n"
            "  --temp X     temperature; 0 = greedy (default 0)\n"
            "  --top-k N    sample from the N most likely tokens (default 40)\n"
            "  --top-p X    nucleus sampling threshold (default 0.95)\n"
            "  --seed N     RNG seed (default 42)\n"
            "  --precise    fp32 activations in every matmul (slower, more exact)\n"
            "  --ids        print generated token ids instead of text (prompt ids go to stderr)\n"
            "  --draft PATH speculative decoding with this smaller model of the same family\n"
            "               (greedy only; output is identical to decoding without it)\n"
            "  --draft-n N  most tokens the draft proposes per step (default 4)\n"
            "  --draft-p P  the draft stops proposing when unsure: its top token's probability < P\n"
            "               (default 0.7; 0 always proposes N)\n",
            argv0, argv0, argv0);
}

static char *read_file(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    size_t cap = 1 << 16, n = 0;
    char *buf = malloc(cap);
    size_t r;
    while (buf && (r = fread(buf + n, 1, cap - n, f)) > 0) {
        n += r;
        if (n == cap) {
            if (cap > SIZE_MAX / 2) {
                free(buf);
                buf = NULL;
                break;
            }
            cap *= 2;
            char *nb = realloc(buf, cap);
            if (!nb) { free(buf); buf = NULL; }
            else buf = nb;
        }
    }
    if (buf && ferror(f)) {
        free(buf);
        buf = NULL;
    }
    fclose(f);
    if (buf) *len = n;
    return buf;
}

typedef struct {
    const tok_t *tok;
    int print_ids;
} out_t;

static int emit_token(void *user, int32_t id) {
    const out_t *o = user;
    if (o->print_ids) {
        printf("%d ", id);
    } else {
        size_t len;
        const char *piece = tok_piece(o->tok, id, &len);
        if (piece) fwrite(piece, 1, len, stdout);
    }
    fflush(stdout);
    return 0;
}

/* Same token strings for every id the draft can produce (the target may have extra padding entries). */
static int same_vocab(const nc_model_t *target, const nc_model_t *draft) {
    const gguf_kv_t *a = gguf_find_kv(target->gguf, "tokenizer.ggml.tokens");
    const gguf_kv_t *b = gguf_find_kv(draft->gguf, "tokenizer.ggml.tokens");
    if (!a || !b || !a->strs || !b->strs || b->count > a->count || draft->n_vocab > target->n_vocab) return 0;
    for (uint64_t i = 0; i < b->count; i++)
        if (a->strs[i].len != b->strs[i].len || memcmp(a->strs[i].ptr, b->strs[i].ptr, a->strs[i].len)) return 0;
    return 1;
}

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "serve")) return serve_main(argc - 1, argv + 1);
    if (argc > 1 && (!strcmp(argv[1], "--version") || !strcmp(argv[1], "-v"))) {
        print_version();
        return 0;
    }

    const char *model_path = NULL, *prompt = NULL, *prompt_file = NULL, *draft_path = NULL;
    int draft_n = 4;
    float draft_p = 0.7f;
    const char *system_msg = NULL;
    int n_predict = 256, n_threads = 0, n_ctx = 4096, chat = 0, no_think = 0, precise = 0, print_ids = 0;
    int top_k = 40;
    float temp = 0.0f, top_p = 0.95f;
    unsigned long long seed = 42;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        int more = i + 1 < argc;
        if (!strcmp(a, "-m") && more) model_path = argv[++i];
        else if (!strcmp(a, "-p") && more) prompt = argv[++i];
        else if (!strcmp(a, "-f") && more) prompt_file = argv[++i];
        else if (!strcmp(a, "-n") && more) n_predict = atoi(argv[++i]);
        else if (!strcmp(a, "-t") && more) n_threads = atoi(argv[++i]);
        else if (!strcmp(a, "-c") && more) n_ctx = atoi(argv[++i]);
        else if (!strcmp(a, "--chat")) chat = 1;
        else if (!strcmp(a, "--no-think")) no_think = 1;
        else if (!strcmp(a, "--system") && more) system_msg = argv[++i];
        else if (!strcmp(a, "--temp") && more) temp = (float)atof(argv[++i]);
        else if (!strcmp(a, "--top-k") && more) top_k = atoi(argv[++i]);
        else if (!strcmp(a, "--top-p") && more) top_p = (float)atof(argv[++i]);
        else if (!strcmp(a, "--seed") && more) seed = strtoull(argv[++i], NULL, 10);
        else if (!strcmp(a, "--precise")) precise = 1;
        else if (!strcmp(a, "--ids")) print_ids = 1;
        else if (!strcmp(a, "--draft") && more) draft_path = argv[++i];
        else if (!strcmp(a, "--draft-n") && more) draft_n = atoi(argv[++i]);
        else if (!strcmp(a, "--draft-p") && more) draft_p = strtof(argv[++i], NULL);
        else {
            usage(argv[0]);
            return 2;
        }
    }
    if (!model_path || (!prompt && !prompt_file) || n_predict < 0 || n_ctx < 1) {
        usage(argv[0]);
        return 2;
    }
    if (n_threads <= 0) n_threads = nc_default_threads();

    size_t prompt_len = 0;
    char *prompt_buf = NULL;
    int rc = 1;
    nc_model_t *m = NULL;
    tok_t *tok = NULL;
    nc_ctx_t *ctx = NULL;
    nc_sampler_t *sampler = NULL;
    sb_t chat_text = {0};
    int32_t *ids = NULL;
    nc_model_t *dm = NULL;
    nc_ctx_t *dctx = NULL;

    if (prompt_file) {
        prompt_buf = read_file(prompt_file, &prompt_len);
        if (!prompt_buf) {
            fprintf(stderr, "error: cannot read %s\n", prompt_file);
            goto cleanup;
        }
    } else {
        prompt_len = strlen(prompt);
        prompt_buf = malloc(prompt_len + 1);
        if (!prompt_buf) {
            fprintf(stderr, "error: out of memory\n");
            goto cleanup;
        }
        memcpy(prompt_buf, prompt, prompt_len + 1);
    }

    char err[512];
    double t_load = now_sec();
    m = nc_model_load(model_path, err, sizeof(err));
    if (!m) {
        fprintf(stderr, "error: %s\n", err);
        goto cleanup;
    }
    tok = tok_load(m->gguf, err, sizeof(err));
    if (!tok) {
        fprintf(stderr, "error: tokenizer: %s\n", err);
        goto cleanup;
    }
    ctx = nc_ctx_create(m, n_ctx, n_threads, precise, err, sizeof(err));
    sampler = nc_sampler_create(m->n_vocab);
    if (!ctx || !sampler) {
        fprintf(stderr, "error: %s\n", ctx ? "out of memory" : err);
        goto cleanup;
    }
    nc_sampler_seed(sampler, seed);
    t_load = now_sec() - t_load;

    /* Chat prompts use the model's own format, which includes its BOS token as text; special tokens are parsed. */
    char *text = prompt_buf;
    size_t text_len = prompt_len;
    size_t bos = 0;
    if (chat) {
        chat_msg_t msgs[2];
        int nm = 0;
        if (system_msg) msgs[nm++] = (chat_msg_t){"system", system_msg, strlen(system_msg)};
        msgs[nm++] = (chat_msg_t){"user", prompt_buf, prompt_len};
        chat_render_opts(chat_format(m->gguf), msgs, nm, no_think, &chat_text);
        if (chat_text.oom) {
            fprintf(stderr, "error: out of memory\n");
            goto cleanup;
        }
        text = chat_text.p;
        text_len = chat_text.len;
    } else {
        bos = tok_add_bos(tok) ? 1 : 0;
    }
    size_t n_text = tok_encode(tok, text, text_len, chat, NULL, 0);
    if (n_text == SIZE_MAX || n_text > SIZE_MAX - bos) {
        fprintf(stderr, "error: tokenization failed\n");
        goto cleanup;
    }
    size_t n_prompt = n_text + bos;
    size_t max_ids = SIZE_MAX / sizeof(int32_t);
    if ((size_t)n_predict > max_ids - 1 || n_prompt > max_ids - 1 - (size_t)n_predict) {
        fprintf(stderr, "error: out of memory\n");
        goto cleanup;
    }
    ids = malloc(sizeof(int32_t) * (n_prompt + (size_t)n_predict + 1));
    if (!ids) {
        fprintf(stderr, "error: out of memory\n");
        goto cleanup;
    }
    if (tok_encode(tok, text, text_len, chat, ids + bos, n_text) != n_text) {
        fprintf(stderr, "error: tokenization failed\n");
        goto cleanup;
    }
    if (bos) ids[0] = tok_bos(tok);
    if (n_prompt == 0 || n_prompt > (size_t)n_ctx || (size_t)n_predict > (size_t)n_ctx - n_prompt) {
        fprintf(stderr, "error: prompt is %zu tokens; with -n %d it must fit in -c %d\n", n_prompt,
                n_predict, n_ctx);
        goto cleanup;
    }

    int32_t stop[8];
    int n_stop = chat_stop_ids(tok, stop, 8);
    if (print_ids) {
        fprintf(stderr, "prompt_ids");
        for (size_t i = 0; i < n_prompt; i++) fprintf(stderr, " %d", ids[i]);
        fprintf(stderr, "\n");
    }

    /*
     * The draft is loaded and fed the prompt before the target's prompt, so
     * the target's first decode step runs right after its own prompt (loading
     * in between stalled that step by most of a second).
     */
    if (draft_path && temp > 0.0f) {
        fprintf(stderr, "warning: --draft needs greedy decoding (--temp 0); generating without it\n");
    } else if (draft_path) {
        dm = nc_model_load(draft_path, err, sizeof(err));
        if (!dm) {
            fprintf(stderr, "error: draft: %s\n", err);
            goto cleanup;
        }
        if (!same_vocab(m, dm)) {
            fprintf(stderr, "error: the draft model's vocabulary differs from the target's\n");
            goto cleanup;
        }
        dctx = nc_ctx_create(dm, n_ctx, n_threads, precise, err, sizeof(err));
        if (!dctx || nc_eval(dctx, ids, (int)n_prompt, 0)) {
            fprintf(stderr, "error: draft: %s\n", dctx ? "evaluation failed" : err);
            goto cleanup;
        }
    }

    double t0 = now_sec();
    if (nc_eval(ctx, ids, (int)n_prompt, 0)) {
        fprintf(stderr, "error: evaluation failed\n");
        goto cleanup;
    }
    double t_prompt = now_sec() - t0;

    out_t out = {tok, print_ids};
    int n_gen = 0;
    nc_spec_stats_t spec = {0, 0, 0};
    double t1 = now_sec();
    if (dctx) {
        n_gen = nc_spec_generate(ctx, dctx, draft_n, draft_p, n_predict, stop, n_stop, emit_token, &out, &spec);
        if (n_gen < 0) {
            fprintf(stderr, "\nerror: evaluation failed\n");
            goto cleanup;
        }
    } else {
        for (; n_gen < n_predict; n_gen++) {
            int32_t id = nc_sample(sampler, nc_logits(ctx), temp, top_k, top_p);
            int is_stop = 0;
            for (int k = 0; k < n_stop; k++) is_stop |= id == stop[k];
            if (is_stop) break;
            emit_token(&out, id);
            if (n_gen + 1 == n_predict) {
                n_gen++;
                break;
            }
            if (nc_eval(ctx, &id, 1, 0)) {
                fprintf(stderr, "\nerror: evaluation failed\n");
                goto cleanup;
            }
        }
    }
    double t_gen = now_sec() - t1;
    printf("\n");
    fprintf(stderr,
            "\n[load %.2f s | prompt %zu tokens, %.1f tok/s | generated %d tokens, %.1f tok/s | %d threads, %s]\n",
            t_load, n_prompt, (double)n_prompt / t_prompt, n_gen,
            n_gen ? (double)n_gen / t_gen : 0.0, n_threads, precise ? "precise" : "int8");
    if (dctx)
        fprintf(stderr, "[draft: %d rounds, %d of %d proposed tokens accepted (%.0f%%)]\n", spec.rounds,
                spec.accepted, spec.proposed, spec.proposed ? 100.0 * spec.accepted / spec.proposed : 0.0);
    rc = 0;

cleanup:
    nc_ctx_free(dctx);
    nc_model_free(dm);

    nc_sampler_free(sampler);
    free(ids);
    sb_free(&chat_text);
    free(prompt_buf);
    nc_ctx_free(ctx);
    tok_free(tok);
    nc_model_free(m);
    return rc;
}
