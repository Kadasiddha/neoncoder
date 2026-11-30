#define _POSIX_C_SOURCE 200809L
#define _DARWIN_C_SOURCE
#define _DEFAULT_SOURCE

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

#include "model.h"
#include "tokenizer.h"

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void usage(const char *argv0) {
    fprintf(stderr,
            "usage: %s -m model.gguf -p prompt [options]\n"
            "  -m PATH      GGUF model (qwen2 architecture)\n"
            "  -p TEXT      prompt (use -f to read it from a file)\n"
            "  -f PATH      read the prompt from a file\n"
            "  -n N         max tokens to generate (default 256)\n"
            "  -t N         threads (default: performance cores, or all cores)\n"
            "  -c N         context size (default 4096)\n"
            "  --chat       wrap the prompt in the model's chat format\n"
            "  --system T   system message for --chat\n"
            "  --temp X     temperature; 0 = greedy (default 0)\n"
            "  --top-k N    sample from the N most likely tokens (default 40)\n"
            "  --top-p X    nucleus sampling threshold (default 0.95)\n"
            "  --seed N     RNG seed (default 42)\n"
            "  --precise    fp32 activations in every matmul (slower, more exact)\n"
            "  --ids        print generated token ids instead of text\n",
            argv0);
}

static int default_threads(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
#ifdef __APPLE__
    /* Efficiency cores slow memory-bound matvec down; use performance cores when known. */
    int perf = 0;
    size_t sz = sizeof(perf);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &perf, &sz, NULL, 0) == 0 && perf > 0) n = perf;
#endif
    return n > 0 ? (int)n : 4;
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

static uint64_t rng_state;

static double rng_uniform(void) {
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    return (double)((rng_state * 0x2545F4914F6CDD1Dull) >> 11) / 9007199254740992.0;
}

typedef struct {
    float p;
    int32_t id;
} cand_t;

static int cand_desc(const void *a, const void *b) {
    float x = ((const cand_t *)a)->p, y = ((const cand_t *)b)->p;
    return (x < y) - (x > y);
}

static int32_t sample(const float *logits, int n_vocab, float temp, int top_k, float top_p,
                      cand_t *cand) {
    int32_t best = 0;
    for (int i = 1; i < n_vocab; i++)
        if (logits[i] > logits[best]) best = i;
    if (temp <= 0.0f) return best;

    /* Keep the top_k logits (partial selection is enough), then softmax and nucleus-cut. */
    int k = top_k > 0 && top_k < n_vocab ? top_k : n_vocab;
    int n = 0;
    for (int i = 0; i < n_vocab; i++) {
        if (n < k) {
            cand[n++] = (cand_t){logits[i], i};
            if (n == k) qsort(cand, (size_t)n, sizeof(cand_t), cand_desc);
        } else if (logits[i] > cand[k - 1].p) {
            int j = k - 1;
            while (j > 0 && cand[j - 1].p < logits[i]) {
                cand[j] = cand[j - 1];
                j--;
            }
            cand[j] = (cand_t){logits[i], i};
        }
    }
    if (n < k) qsort(cand, (size_t)n, sizeof(cand_t), cand_desc);
    double sum = 0.0, mx = cand[0].p;
    for (int i = 0; i < n; i++) sum += (cand[i].p = (float)exp((cand[i].p - mx) / temp));
    double cum = 0.0;
    int keep = n;
    for (int i = 0; i < n; i++) {
        cum += cand[i].p / sum;
        if (cum >= top_p) {
            keep = i + 1;
            break;
        }
    }
    double total = 0.0;
    for (int i = 0; i < keep; i++) total += cand[i].p;
    double r = rng_uniform() * total;
    for (int i = 0; i < keep; i++) {
        r -= cand[i].p;
        if (r <= 0.0) return cand[i].id;
    }
    return cand[keep - 1].id;
}

int main(int argc, char **argv) {
    const char *model_path = NULL, *prompt = NULL, *prompt_file = NULL;
    const char *system_msg = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";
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
    if (n_threads <= 0) n_threads = default_threads();
    rng_state = seed ? seed : 0x9E3779B97F4A7C15ull;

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
    if (!ctx) {
        fprintf(stderr, "error: %s\n", err);
        return 1;
    }
    t_load = now_sec() - t_load;

    /* Chat format used by Qwen2.5 (ChatML); special tokens are parsed from the text. */
    char *text = prompt_buf;
    size_t text_len = prompt_len;
    if (chat) {
        const char *fmt = "<|im_start|>system\n%s<|im_end|>\n<|im_start|>user\n%.*s<|im_end|>\n<|im_start|>assistant\n";
        size_t cap = strlen(fmt) + strlen(system_msg) + prompt_len + 1;
        text = malloc(cap);
        text_len = (size_t)snprintf(text, cap, fmt, system_msg, (int)prompt_len, prompt_buf);
    }
    size_t n_prompt = tok_encode(tok, text, text_len, chat, NULL, 0);
    int32_t *ids = n_prompt == SIZE_MAX ? NULL : malloc(sizeof(int32_t) * (n_prompt + (size_t)n_predict + 1));
    if (!ids || tok_encode(tok, text, text_len, chat, ids, n_prompt) != n_prompt) {
        fprintf(stderr, "error: tokenization failed\n");
        return 1;
    }
    if (n_prompt == 0 || n_prompt + (size_t)n_predict > (size_t)n_ctx) {
        fprintf(stderr, "error: prompt is %zu tokens; with -n %d it must fit in -c %d\n", n_prompt,
                n_predict, n_ctx);
        return 1;
    }

    int32_t eos = tok_eos(tok), im_end = tok_special(tok, "<|im_end|>"),
            eot = tok_special(tok, "<|endoftext|>");
    cand_t *cand = malloc(sizeof(cand_t) * (size_t)m->n_vocab);

    double t0 = now_sec();
    if (nc_eval(ctx, ids, (int)n_prompt, 0)) {
        fprintf(stderr, "error: evaluation failed\n");
        return 1;
    }
    double t_prompt = now_sec() - t0;

    int n_gen = 0;
    double t1 = now_sec();
    for (; n_gen < n_predict; n_gen++) {
        int32_t id = sample(nc_logits(ctx), m->n_vocab, temp, top_k, top_p, cand);
        if (id == eos || id == im_end || id == eot) break;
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

    free(cand);
    free(ids);
    if (text != prompt_buf) free(text);
    free(prompt_buf);
    nc_ctx_free(ctx);
    tok_free(tok);
    nc_model_free(m);
    return 0;
}
