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
            "       %s -m model.gguf --repl [options]\n"
            "       %s serve -m model.gguf [--host ADDR] [--port N] [-t N] [-c N] [--precise] [--no-think] [--api-key KEY] [--draft PATH] [--draft-n N] [--draft-p P]\n"
            "       %s --version\n"
            "  -m PATH      GGUF model (qwen2, llama or glm4 architecture)\n"
            "  -p TEXT      prompt (use -f to read it from a file)\n"
            "  -f PATH      read the prompt from a file\n"
            "  -n N         max tokens to generate (default 256)\n"
            "  -t N         threads (default: performance cores, or all cores)\n"
            "  -c N         context size (default 4096)\n"
            "  --chat       wrap the prompt in the model's chat format\n"
            "  --repl       interactive multi-turn REPL (works with --chat, --system, --no-think,\n"
            "               --temp, --top-k, --top-p, --seed, --precise, --draft, --draft-n, --draft-p)\n"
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
            argv0, argv0, argv0, argv0);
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
    char *reply;
    size_t reply_len;
    size_t reply_cap;
    int reply_oom;
} out_t;

static int emit_token(void *user, int32_t id) {
    out_t *o = user;
    size_t len = 0;
    const char *piece = tok_piece(o->tok, id, &len);
    if (o->print_ids) {
        printf("%d ", id);
    } else if (piece) {
        fwrite(piece, 1, len, stdout);
    }
    fflush(stdout);
    if (o->reply_cap > 0 && piece && len > 0 && !o->reply_oom) {
        if (o->reply_len + len + 1 > o->reply_cap) {
            size_t ncap = o->reply_cap;
            while (ncap < o->reply_len + len + 1) ncap *= 2;
            char *nb = realloc(o->reply, ncap);
            if (!nb) {
                o->reply_oom = 1;
            } else {
                o->reply = nb;
                o->reply_cap = ncap;
            }
        }
        if (!o->reply_oom) {
            memcpy(o->reply + o->reply_len, piece, len);
            o->reply_len += len;
            o->reply[o->reply_len] = '\0';
        }
    }
    return 0;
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
    int n_predict = 256, n_threads = 0, n_ctx = 4096, chat = 0, repl = 0, no_think = 0, precise = 0, print_ids = 0;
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
        else if (!strcmp(a, "--repl")) repl = 1;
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
    if (!model_path || (!repl && !prompt && !prompt_file) || n_predict < 0 || n_ctx < 1) {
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
    chat_msg_t *msgs = NULL;
    int n_msgs = 0, cap_msgs = 0;
    int32_t *prev_ids = NULL;
    size_t n_prev = 0;
    char *raw_hist = NULL;
    size_t raw_len = 0, raw_cap = 0;
    char *line_buf = NULL;

    if (prompt_file) {
        prompt_buf = read_file(prompt_file, &prompt_len);
        if (!prompt_buf) {
            fprintf(stderr, "error: cannot read %s\n", prompt_file);
            goto cleanup;
        }
    } else if (prompt) {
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

    int32_t stop[8];
    int n_stop = chat_stop_ids(tok, stop, 8);
    chat_format_t cfmt = chat ? chat_format(m->gguf) : CHAT_CHATML;

    if (draft_path && temp > 0.0f) {
        fprintf(stderr, "warning: --draft needs greedy decoding (--temp 0); generating without it\n");
    } else if (draft_path) {
        dm = nc_model_load(draft_path, err, sizeof(err));
        if (!dm) {
            fprintf(stderr, "error: draft: %s\n", err);
            goto cleanup;
        }
        if (!nc_same_vocab(m, dm)) {
            fprintf(stderr, "error: the draft model's vocabulary differs from the target's\n");
            goto cleanup;
        }
        dctx = nc_ctx_create(dm, n_ctx, n_threads, precise, err, sizeof(err));
        if (!dctx) {
            fprintf(stderr, "error: draft: %s\n", err);
            goto cleanup;
        }
    }

    if (!repl) {
        /* Single-turn mode */
        char *text = prompt_buf;
        size_t text_len = prompt_len;
        size_t bos = 0;
        if (chat) {
            chat_msg_t single_msgs[2];
            int nm = 0;
            if (system_msg) single_msgs[nm++] = (chat_msg_t){"system", system_msg, strlen(system_msg)};
            single_msgs[nm++] = (chat_msg_t){"user", prompt_buf, prompt_len};
            chat_render_opts(cfmt, single_msgs, nm, no_think, &chat_text);
            if (chat_text.oom) {
                fprintf(stderr, "error: out of memory\n");
                goto cleanup;
            }
            text = chat_text.p;
            text_len = chat_text.len;
        } else {
            bos = tok_add_bos(tok) ? 1 : 0;
        }
        size_t n_text = 0;
        ids = tok_encode_alloc(tok, text, text_len, chat, bos, (size_t)n_predict + 1, &n_text);
        if (!ids) {
            fprintf(stderr, "error: tokenization failed\n");
            goto cleanup;
        }
        size_t n_prompt = n_text + bos;
        if (bos) ids[0] = tok_bos(tok);
        if (n_prompt == 0 || n_prompt > (size_t)n_ctx || (size_t)n_predict > (size_t)n_ctx - n_prompt) {
            fprintf(stderr, "error: prompt is %zu tokens; with -n %d it must fit in -c %d\n", n_prompt,
                    n_predict, n_ctx);
            goto cleanup;
        }
        if (print_ids) {
            fprintf(stderr, "prompt_ids");
            for (size_t i = 0; i < n_prompt; i++) fprintf(stderr, " %d", ids[i]);
            fprintf(stderr, "\n");
        }
        if (dctx && nc_eval(dctx, ids, (int)n_prompt, 0)) {
            fprintf(stderr, "error: draft: evaluation failed\n");
            goto cleanup;
        }
        double t0 = now_sec();
        if (nc_eval(ctx, ids, (int)n_prompt, 0)) {
            fprintf(stderr, "error: evaluation failed\n");
            goto cleanup;
        }
        double t_prompt = now_sec() - t0;

        out_t out = {tok, print_ids, NULL, 0, 0, 0};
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
        goto cleanup;
    }

    /* Interactive multi-turn REPL mode */
    fprintf(stderr, "[loaded in %.2f s | %d threads, %s | /reset to clear, /exit to quit]\n",
            t_load, n_threads, precise ? "precise" : "int8");
    if (chat && system_msg) {
        cap_msgs = 8;
        msgs = malloc((size_t)cap_msgs * sizeof(*msgs));
        if (!msgs) {
            fprintf(stderr, "error: out of memory\n");
            goto cleanup;
        }
        msgs[n_msgs++] = (chat_msg_t){"system", system_msg, strlen(system_msg)};
    }

    size_t line_cap = 4096;
    line_buf = malloc(line_cap);
    if (!line_buf) {
        fprintf(stderr, "error: out of memory\n");
        goto cleanup;
    }

    int first_turn_from_arg = (prompt_buf != NULL);
    for (;;) {
        const char *turn_text = NULL;
        size_t turn_len = 0;

        if (first_turn_from_arg) {
            first_turn_from_arg = 0;
            turn_text = prompt_buf;
            turn_len = prompt_len;
        } else {
            printf("> ");
            fflush(stdout);
            if (!fgets(line_buf, (int)line_cap, stdin)) {
                printf("\n");
                break;
            }
            turn_len = strlen(line_buf);
            while (turn_len > 0 && (line_buf[turn_len - 1] == '\n' || line_buf[turn_len - 1] == '\r')) {
                line_buf[--turn_len] = '\0';
            }
            if (turn_len == 0) continue;
            if (!strcmp(line_buf, "/exit") || !strcmp(line_buf, "/quit")) break;
            if (!strcmp(line_buf, "/reset")) {
                int start = (chat && system_msg) ? 1 : 0;
                for (int i = start; i < n_msgs; i++) free((void *)msgs[i].text);
                n_msgs = start;
                raw_len = 0;
                if (raw_hist) raw_hist[0] = '\0';
                free(prev_ids);
                prev_ids = NULL;
                n_prev = 0;
                nc_reset(ctx);
                if (dctx) nc_reset(dctx);
                fprintf(stderr, "[conversation reset]\n");
                continue;
            }
            turn_text = line_buf;
        }

        if (chat) {
            if (n_msgs + 2 > cap_msgs) {
                int ncap = cap_msgs ? cap_msgs * 2 : 8;
                chat_msg_t *nm = realloc(msgs, (size_t)ncap * sizeof(*msgs));
                if (!nm) {
                    fprintf(stderr, "error: out of memory\n");
                    goto cleanup;
                }
                msgs = nm;
                cap_msgs = ncap;
            }
            char *ucopy = malloc(turn_len + 1);
            if (!ucopy) {
                fprintf(stderr, "error: out of memory\n");
                goto cleanup;
            }
            memcpy(ucopy, turn_text, turn_len);
            ucopy[turn_len] = '\0';
            msgs[n_msgs++] = (chat_msg_t){"user", ucopy, turn_len};

            chat_text.len = 0;
            chat_text.oom = 0;
            chat_render_opts(cfmt, msgs, n_msgs, no_think, &chat_text);
            if (chat_text.oom) {
                fprintf(stderr, "error: out of memory\n");
                goto cleanup;
            }
        } else {
            size_t need = raw_len + turn_len + 2;
            if (need > raw_cap) {
                size_t ncap = raw_cap ? raw_cap : 4096;
                while (ncap < need) ncap *= 2;
                char *nr = realloc(raw_hist, ncap);
                if (!nr) {
                    fprintf(stderr, "error: out of memory\n");
                    goto cleanup;
                }
                raw_hist = nr;
                raw_cap = ncap;
            }
            memcpy(raw_hist + raw_len, turn_text, turn_len);
            raw_len += turn_len;
            raw_hist[raw_len++] = '\n';
            raw_hist[raw_len] = '\0';
        }

        const char *enc_text = chat ? chat_text.p : raw_hist;
        size_t enc_len = chat ? chat_text.len : raw_len;
        size_t bos = (!chat && tok_add_bos(tok)) ? 1 : 0;

        free(ids);
        ids = NULL;
        size_t n_text = 0;
        ids = tok_encode_alloc(tok, enc_text, enc_len, chat, bos, (size_t)n_predict + 1, &n_text);
        if (!ids) {
            fprintf(stderr, "error: tokenization failed\n");
            goto cleanup;
        }
        size_t n_prompt = n_text + bos;
        if (bos) ids[0] = tok_bos(tok);

        if (n_prompt == 0 || n_prompt >= (size_t)n_ctx) {
            fprintf(stderr, "error: context limit (%d tokens) reached; use /reset to start a new conversation\n",
                    n_ctx);
            if (chat) {
                free((void *)msgs[--n_msgs].text);
            }
            continue;
        }

        int turn_predict = n_predict;
        if ((size_t)turn_predict > (size_t)n_ctx - n_prompt) {
            turn_predict = (int)((size_t)n_ctx - n_prompt);
        }

        size_t lcp = 0;
        size_t min_len = n_prompt < n_prev ? n_prompt : n_prev;
        while (lcp < min_len && ids[lcp] == prev_ids[lcp]) lcp++;
        if (lcp == n_prompt && lcp > 0) lcp--;

        if (lcp == 0) {
            nc_reset(ctx);
            if (dctx) nc_reset(dctx);
        } else {
            nc_truncate(ctx, (int)lcp);
            if (dctx) nc_truncate(dctx, (int)lcp);
        }

        size_t n_new = n_prompt - lcp;
        if (dctx && nc_eval(dctx, ids + lcp, (int)n_new, 0)) {
            fprintf(stderr, "error: draft: evaluation failed\n");
            goto cleanup;
        }
        double t0 = now_sec();
        if (nc_eval(ctx, ids + lcp, (int)n_new, 0)) {
            fprintf(stderr, "error: evaluation failed\n");
            goto cleanup;
        }
        double t_prompt = now_sec() - t0;

        out_t out = {tok, print_ids, malloc(256), 0, 256, 0};
        if (!out.reply) {
            fprintf(stderr, "error: out of memory\n");
            goto cleanup;
        }
        out.reply[0] = '\0';

        int n_gen = 0;
        nc_spec_stats_t spec = {0, 0, 0};
        double t1 = now_sec();
        if (dctx) {
            n_gen = nc_spec_generate(ctx, dctx, draft_n, draft_p, turn_predict, stop, n_stop, emit_token, &out, &spec);
            if (n_gen < 0) {
                free(out.reply);
                fprintf(stderr, "\nerror: evaluation failed\n");
                goto cleanup;
            }
        } else {
            for (; n_gen < turn_predict; n_gen++) {
                int32_t id = nc_sample(sampler, nc_logits(ctx), temp, top_k, top_p);
                int is_stop = 0;
                for (int k = 0; k < n_stop; k++) is_stop |= id == stop[k];
                if (is_stop) break;
                emit_token(&out, id);
                if (n_gen + 1 == turn_predict) {
                    n_gen++;
                    break;
                }
                if (nc_eval(ctx, &id, 1, 0)) {
                    free(out.reply);
                    fprintf(stderr, "\nerror: evaluation failed\n");
                    goto cleanup;
                }
            }
        }
        double t_gen = now_sec() - t1;
        printf("\n");

        if (out.reply_oom) {
            free(out.reply);
            fprintf(stderr, "error: out of memory\n");
            goto cleanup;
        }

        if (chat) {
            msgs[n_msgs++] = (chat_msg_t){"assistant", out.reply, out.reply_len};
        } else {
            size_t need = raw_len + out.reply_len + 2;
            if (need > raw_cap) {
                size_t ncap = raw_cap ? raw_cap : 4096;
                while (ncap < need) ncap *= 2;
                char *nr = realloc(raw_hist, ncap);
                if (!nr) {
                    free(out.reply);
                    fprintf(stderr, "error: out of memory\n");
                    goto cleanup;
                }
                raw_hist = nr;
                raw_cap = ncap;
            }
            memcpy(raw_hist + raw_len, out.reply, out.reply_len);
            raw_len += out.reply_len;
            raw_hist[raw_len++] = '\n';
            raw_hist[raw_len] = '\0';
            free(out.reply);
        }

        free(prev_ids);
        prev_ids = ids;
        n_prev = n_prompt;
        ids = NULL;

        fprintf(stderr, "[prompt %zu/%zu tokens, %.1f tok/s | generated %d tokens, %.1f tok/s]\n",
                n_new, n_prompt, t_prompt > 0 ? (double)n_new / t_prompt : 0.0,
                n_gen, t_gen > 0 ? (double)n_gen / t_gen : 0.0);
        if (dctx)
            fprintf(stderr, "[draft: %d rounds, %d of %d proposed tokens accepted (%.0f%%)]\n", spec.rounds,
                    spec.accepted, spec.proposed, spec.proposed ? 100.0 * spec.accepted / spec.proposed : 0.0);
    }
    rc = 0;

cleanup:
    free(line_buf);
    free(raw_hist);
    free(prev_ids);
    if (msgs) {
        int start = (chat && system_msg) ? 1 : 0;
        for (int i = start; i < n_msgs; i++) free((void *)msgs[i].text);
        free(msgs);
    }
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
