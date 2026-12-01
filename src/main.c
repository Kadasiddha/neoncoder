#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "chat.h"
#include "model.h"
#include "sample.h"
#include "server.h"
#include "tokenizer.h"

#define NEONCODER_VERSION "1.0.0"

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
            "       %s serve -m model.gguf [--host ADDR] [--port N] [-t N] [-c N] [--precise]\n"
            "       %s --version\n"
            "  -m PATH      GGUF model (qwen2 architecture)\n"
            "  -p TEXT      prompt (use -f to read it from a file)\n"
            "  -f PATH      read the prompt from a file\n"
            "  -n N         max tokens to generate (default 256)\n"
            "  -t N         threads (default: performance cores, or all cores)\n"
            "  -c N         context size (default 4096)\n"
            "  --chat       wrap the prompt in the model's chat format\n"
            "  --system T   system message for --chat (default: the model's own)\n"
            "  --temp X     temperature; 0 = greedy (default 0)\n"
            "  --top-k N    sample from the N most likely tokens (default 40)\n"
            "  --top-p X    nucleus sampling threshold (default 0.95)\n"
            "  --seed N     RNG seed (default 42)\n"
            "  --precise    fp32 activations in every matmul (slower, more exact)\n"
            "  --ids        print generated token ids instead of text (prompt ids go to stderr)\n",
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
            char *nb = realloc(buf, cap *= 2);
            if (!nb) { free(buf); buf = NULL; }
            else buf = nb;
        }
    }
    fclose(f);
    if (buf) *len = n;
    return buf;
}

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "serve")) return serve_main(argc - 1, argv + 1);
    if (argc > 1 && (!strcmp(argv[1], "--version") || !strcmp(argv[1], "-v"))) {
        print_version();
        return 0;
    }

    const char *model_path = NULL, *prompt = NULL, *prompt_file = NULL;
    const char *system_msg = NULL;
    int n_predict = 256, n_threads = 0, n_ctx = 4096, chat = 0, precise = 0, print_ids = 0;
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
        else if (!strcmp(a, "--system") && more) system_msg = argv[++i];
        else if (!strcmp(a, "--temp") && more) temp = (float)atof(argv[++i]);
        else if (!strcmp(a, "--top-k") && more) top_k = atoi(argv[++i]);
        else if (!strcmp(a, "--top-p") && more) top_p = (float)atof(argv[++i]);
        else if (!strcmp(a, "--seed") && more) seed = strtoull(argv[++i], NULL, 10);
        else if (!strcmp(a, "--precise")) precise = 1;
        else if (!strcmp(a, "--ids")) print_ids = 1;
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
    if (prompt_file) {
        prompt_buf = read_file(prompt_file, &prompt_len);
        if (!prompt_buf) {
            fprintf(stderr, "error: cannot read %s\n", prompt_file);
            return 1;
        }
    } else {
        prompt_len = strlen(prompt);
        prompt_buf = malloc(prompt_len + 1);
        memcpy(prompt_buf, prompt, prompt_len + 1);
    }

    char err[512];
    double t_load = now_sec();
    nc_model_t *m = nc_model_load(model_path, err, sizeof(err));
    if (!m) {
        fprintf(stderr, "error: %s\n", err);
        return 1;
    }
    tok_t *tok = tok_load(m->gguf, err, sizeof(err));
    if (!tok) {
        fprintf(stderr, "error: tokenizer: %s\n", err);
        return 1;
    }
    nc_ctx_t *ctx = nc_ctx_create(m, n_ctx, n_threads, precise, err, sizeof(err));
    nc_sampler_t *sampler = nc_sampler_create(m->n_vocab);
    if (!ctx || !sampler) {
        fprintf(stderr, "error: %s\n", ctx ? "out of memory" : err);
        return 1;
    }
    nc_sampler_seed(sampler, seed);
    t_load = now_sec() - t_load;

    /* Chat prompts use the model's own format, which includes its BOS token as text; special tokens are parsed. */
    sb_t chat_text = {0};
    char *text = prompt_buf;
    size_t text_len = prompt_len;
    size_t bos = 0;
    if (chat) {
        chat_msg_t msgs[2];
        int nm = 0;
        if (system_msg) msgs[nm++] = (chat_msg_t){"system", system_msg, strlen(system_msg)};
        msgs[nm++] = (chat_msg_t){"user", prompt_buf, prompt_len};
        chat_render(chat_format(m->gguf), msgs, nm, &chat_text);
        if (chat_text.oom) {
            fprintf(stderr, "error: out of memory\n");
            return 1;
        }
        text = chat_text.p;
        text_len = chat_text.len;
    } else {
        bos = tok_add_bos(tok) ? 1 : 0;
    }
    size_t n_text = tok_encode(tok, text, text_len, chat, NULL, 0);
    size_t n_prompt = n_text == SIZE_MAX ? SIZE_MAX : n_text + bos;
    int32_t *ids = n_prompt == SIZE_MAX ? NULL : malloc(sizeof(int32_t) * (n_prompt + (size_t)n_predict + 1));
    if (!ids || tok_encode(tok, text, text_len, chat, ids + bos, n_text) != n_text) {
        fprintf(stderr, "error: tokenization failed\n");
        return 1;
    }
    if (bos) ids[0] = tok_bos(tok);
    if (n_prompt == 0 || n_prompt + (size_t)n_predict > (size_t)n_ctx) {
        fprintf(stderr, "error: prompt is %zu tokens; with -n %d it must fit in -c %d\n", n_prompt,
                n_predict, n_ctx);
        return 1;
    }

    int32_t stop[8];
    int n_stop = chat_stop_ids(tok, stop, 8);
    if (print_ids) {
        fprintf(stderr, "prompt_ids");
        for (size_t i = 0; i < n_prompt; i++) fprintf(stderr, " %d", ids[i]);
        fprintf(stderr, "\n");
    }

    double t0 = now_sec();
    if (nc_eval(ctx, ids, (int)n_prompt, 0)) {
        fprintf(stderr, "error: evaluation failed\n");
        return 1;
    }
    double t_prompt = now_sec() - t0;

    int n_gen = 0;
    double t1 = now_sec();
    for (; n_gen < n_predict; n_gen++) {
        int32_t id = nc_sample(sampler, nc_logits(ctx), temp, top_k, top_p);
        int is_stop = 0;
        for (int k = 0; k < n_stop; k++) is_stop |= id == stop[k];
        if (is_stop) break;
        if (print_ids) {
            printf("%d ", id);
        } else {
            size_t len;
            const char *piece = tok_piece(tok, id, &len);
            if (piece) fwrite(piece, 1, len, stdout);
        }
        fflush(stdout);
        if (n_gen + 1 == n_predict) {
            n_gen++;
            break;
        }
        if (nc_eval(ctx, &id, 1, 0)) {
            fprintf(stderr, "\nerror: evaluation failed\n");
            return 1;
        }
    }
    double t_gen = now_sec() - t1;
    printf("\n");
    fprintf(stderr,
            "\n[load %.2f s | prompt %zu tokens, %.1f tok/s | generated %d tokens, %.1f tok/s | %d threads, %s]\n",
            t_load, n_prompt, (double)n_prompt / t_prompt, n_gen,
            n_gen ? (double)n_gen / t_gen : 0.0, n_threads, precise ? "precise" : "int8");

    nc_sampler_free(sampler);
    free(ids);
    sb_free(&chat_text);
    free(prompt_buf);
    nc_ctx_free(ctx);
    tok_free(tok);
    nc_model_free(m);
    return 0;
}
