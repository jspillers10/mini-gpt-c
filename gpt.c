/* gpt.c -- character-level transformer trained from scratch in C */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ======== Random Number Generation (XORShift64) ======== */

static unsigned long long rand_seed = 42;

/* XORShift64 -- shift amounts (13, 7, 17) give a maximal period */
static unsigned long long rand_next(void) {
    rand_seed ^= rand_seed << 13;
    rand_seed ^= rand_seed >> 7;
    rand_seed ^= rand_seed << 17;
    return rand_seed;
}

/* Uniform double in [0, 1) -- drop the 11 weakest bits to fill
 * a 53-bit double mantissa without precision loss */
static double rand_f64(void) {
    return (rand_next() >> 11) * (1.0 / 9007199254740992.0);
}

/* Box-Muller transform: samples from N(mean, std^2) */
static float randn(float mean, float std) {
    double u1 = rand_f64();
    double u2 = rand_f64();
    if (u1 < 1e-30) u1 = 1e-30;
    return mean + std * (float)(sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2));
}
/* Z = sqrt(-2 ln U1) * cos(2*pi*U2) */

/* ======== Shuffling (Fisher-Yates) ======== */

/* In-place random permutation; used to shuffle training order each epoch */
static void int_shuffle(int *arr, int n) {
    for (int i = n - 1; i > 0; i--) {
        int j = (int)(rand_f64() * (i + 1));
        int tmp = arr[i]; arr[i] = arr[j]; arr[j] = tmp;
    }
}

/* ======== Corpus ======== */

#define MAX_DOCS    85000
#define MAX_DOC_LEN 256
#define MAX_CHARS   64

static char corpus[MAX_DOCS][MAX_DOC_LEN];
static int  n_docs = 0;

/* Load a text file line-by-line; strip newlines, skip blank lines */
static void load_corpus(const char *filename) {
    FILE *f = fopen(filename, "r");
    if (!f) {
        fprintf(stderr, "Cannot open %s\n", filename); exit(1);
    }

    char line[256];
    while (fgets(line, sizeof(line), f) && n_docs < MAX_DOCS) {
        int len = (int)strlen(line);
        while (len > 0 && (line[len-1] == '\n' || line[len-1] == '\r'))
            line[--len] = '\0';
        if (len > 0) {
            strncpy(corpus[n_docs], line, MAX_DOC_LEN - 1);
            corpus[n_docs][MAX_DOC_LEN - 1] = '\0';
            n_docs++;
        }
    }
    fclose(f);
}

/* ======== Character-level Tokenizer ======== */

/* vocab[i] is the character with token id i; BOS sits at index n_vocab_chars */
static char vocab[MAX_CHARS];
static int  vocab_size, BOS, n_vocab_chars = 0;

/* Linear scan to convert a character to its token id (-1 if unknown) */
static int tok_id(char c) {
    for (int i = 0; i < n_vocab_chars; i++)
        if (vocab[i] == c) return i;
    return -1;
}

/* qsort comparator -- ascending ASCII for a stable token ordering */
static int cmp_chars(const void *a, const void *b) {
    return *(const char *)a - *(const char *)b;
}

/* Collect every unique character, sort them, then assign BOS = n_vocab_chars */
static void build_vocab(void) {
    int seen[256] = {0};

    for (int d = 0; d < n_docs; d++)
        for (int i = 0; corpus[d][i]; i++)
            seen[(unsigned char)corpus[d][i]] = 1;

    for (int i = 0; i < 256; i++)
        if (seen[i]) vocab[n_vocab_chars++] = (char)i;

    qsort(vocab, n_vocab_chars, sizeof(char), cmp_chars);

    BOS = n_vocab_chars;
    vocab_size = n_vocab_chars + 1;
}

/* ======== Model Hyperparameters ======== */

#define N_EMBD     64
#define N_HEAD     4
#define N_LAYER    2
#define BLOCK_SIZE 32
#define HEAD_DIM   (N_EMBD / N_HEAD)
#define MLP_DIM    (4 * N_EMBD)

/* Each weight W_* has a gradient dW_* and Adam moment buffers m_* / v_* */

/* Token and position embeddings */
static float *W_tok,  *dW_tok;   /* [vocab_size x N_EMBD] */
static float *W_pos,  *dW_pos;   /* [BLOCK_SIZE x N_EMBD] */
static float *W_out,  *dW_out;   /* [vocab_size x N_EMBD] -- final projection to logits */

/* Per-layer weights */
static float *W_q[N_LAYER], *dW_q[N_LAYER];
static float *W_k[N_LAYER], *dW_k[N_LAYER];
static float *W_v[N_LAYER], *dW_v[N_LAYER];
static float *W_o[N_LAYER], *dW_o[N_LAYER];
static float *W_fc1[N_LAYER], *dW_fc1[N_LAYER];
static float *W_fc2[N_LAYER], *dW_fc2[N_LAYER];

/* Adam optimizer state */
static float *m_tok, *v_tok;
static float *m_pos, *v_pos;
static float *m_out, *v_out;
static float *m_q[N_LAYER], *v_q[N_LAYER];
static float *m_k[N_LAYER], *v_k[N_LAYER];
static float *m_v[N_LAYER], *v_v[N_LAYER];
static float *m_o[N_LAYER], *v_o[N_LAYER];
static float *m_fc1[N_LAYER], *v_fc1[N_LAYER];
static float *m_fc2[N_LAYER], *v_fc2[N_LAYER];

/* ======== Parameter Initialization ======== */

static int n_params = 0;

/* Allocate and Gaussian-initialize a parameter array */
static float *new_param(int size, float std) {
    float *p = (float *)calloc(size, sizeof(float));
    for (int i = 0; i < size; i++)
        p[i] = randn(0, std);
    n_params += size;
    return p;
}

/* Allocate a zero-filled buffer (used for gradients and optimizer state) */
static float *new_zeros(int size) {
    return (float *)calloc(size, sizeof(float));
}

/* Allocate all weights, gradients, and Adam buffers */
static void init_model(void) {
    int emb_sz  = vocab_size * N_EMBD;
    int pos_sz  = BLOCK_SIZE * N_EMBD;
    int attn_sz = N_EMBD * N_EMBD;
    int mlp_sz  = MLP_DIM * N_EMBD;

    W_tok = new_param(emb_sz, 0.2f);
    dW_tok = new_zeros(emb_sz);
    m_tok = new_zeros(emb_sz);
    v_tok = new_zeros(emb_sz);

    W_pos = new_param(pos_sz, 0.02f);
    dW_pos = new_zeros(pos_sz);
    m_pos = new_zeros(pos_sz);
    v_pos = new_zeros(pos_sz);

    W_out = new_param(emb_sz, 0.02f);
    dW_out = new_zeros(emb_sz);
    m_out = new_zeros(emb_sz);
    v_out = new_zeros(emb_sz);

    for (int i = 0; i < N_LAYER; i++) {
        W_q[i] = new_param(attn_sz, 0.02f);
        dW_q[i] = new_zeros(attn_sz);
        m_q[i] = new_zeros(attn_sz);
        v_q[i] = new_zeros(attn_sz);

        W_k[i] = new_param(attn_sz, 0.02f);
        dW_k[i] = new_zeros(attn_sz);
        m_k[i] = new_zeros(attn_sz);
        v_k[i] = new_zeros(attn_sz);

        W_v[i] = new_param(attn_sz, 0.02f);
        dW_v[i] = new_zeros(attn_sz);
        m_v[i] = new_zeros(attn_sz);
        v_v[i] = new_zeros(attn_sz);

        /* Output projections start at zero so the residual stream is near zero initially */
        W_o[i] = new_param(attn_sz, 0.0f);
        dW_o[i] = new_zeros(attn_sz);
        m_o[i] = new_zeros(attn_sz);
        v_o[i] = new_zeros(attn_sz);

        W_fc1[i] = new_param(mlp_sz, 0.02f);
        dW_fc1[i] = new_zeros(mlp_sz);
        m_fc1[i] = new_zeros(mlp_sz);
        v_fc1[i] = new_zeros(mlp_sz);

        W_fc2[i] = new_param(mlp_sz, 0.0f);
        dW_fc2[i] = new_zeros(mlp_sz);
        m_fc2[i] = new_zeros(mlp_sz);
        v_fc2[i] = new_zeros(mlp_sz);
    }
    printf("num params: %d\n", n_params);
}

/* ======== Activation Cache (for Backprop) ======== */

/* Stores all intermediate values for one sequence position */
typedef struct {
    float embed[N_EMBD];                           /* token + position embedding */
    float init_scale;                              /* RMS scale before first layer */
    float res_in[N_LAYER][N_EMBD];                 /* layer input (before attention) */
    float attn_norm[N_LAYER][N_EMBD];              /* RMS-normalized input to attention */
    float attn_scale[N_LAYER];                     /* RMS scale for attention norm */
    float queries[N_LAYER][N_EMBD];                /* query vectors */
    float attn_weights[N_LAYER][N_HEAD][BLOCK_SIZE]; /* softmax attention weights */
    float attn_proj_in[N_LAYER][N_EMBD];           /* attention output (pre-projection) */
    float res_mid[N_LAYER][N_EMBD];                /* after attention residual */
    float mlp_norm[N_LAYER][N_EMBD];               /* RMS-normalized input to MLP */
    float mlp_scale[N_LAYER];                      /* RMS scale for MLP norm */
    float mlp_h1[N_LAYER][MLP_DIM];                /* MLP hidden pre-activation */
    float mlp_h2[N_LAYER][MLP_DIM];                /* MLP hidden post-activation */
    float out[N_EMBD];                             /* final hidden state */
} Activations;

static Activations acts[BLOCK_SIZE];
static float probs[BLOCK_SIZE][MAX_CHARS + 1];

/* ======== KV Cache and Gradient Accumulators ======== */

static float key_buf[N_LAYER][BLOCK_SIZE][N_EMBD];
static float val_buf[N_LAYER][BLOCK_SIZE][N_EMBD];

static float dkey[N_LAYER][BLOCK_SIZE][N_EMBD];  /* accumulated dL/d(key) */
static float dval[N_LAYER][BLOCK_SIZE][N_EMBD];  /* accumulated dL/d(val) */

/* ======== Forward Operations ======== */

/* out = W @ x   (W is nout x nin, x is nin) */
static inline void matvec(const float *restrict x, const float *restrict W,
                           int nout, int nin, float *restrict out) {
    for (int r = 0; r < nout; r++) {
        float s = 0;
        const float *row = W + r * nin;
        for (int c = 0; c < nin; c++)
            s += row[c] * x[c];
        out[r] = s;
    }
}

/* RMS normalization: y = x / rms(x);  returns scale = 1/rms for backprop */
static inline float rms_norm(const float *x, int n, float *out) {
    float ms = 0;
    for (int i = 0; i < n; i++)
        ms += x[i] * x[i];
    ms /= n;

    float scale = 1.0f / sqrtf(ms + 1e-5f);
    for (int i = 0; i < n; i++)
        out[i] = x[i] * scale;

    return scale;
}
/* RMS = sqrt(mean(x^2)),  y = x / RMS */

/* Softmax: converts logits to a probability distribution (numerically stable) */
static inline void softmax(const float *logits, int n, float *out) {
    float mx = logits[0];
    for (int i = 1; i < n; i++)
        if (logits[i] > mx) mx = logits[i];

    float sum = 0;
    for (int i = 0; i < n; i++) {
        out[i] = expf(logits[i] - mx);
        sum += out[i];
    }

    float inv = 1.0f / sum;
    for (int i = 0; i < n; i++)
        out[i] *= inv;
}
/* softmax(x)_i = exp(x_i) / sum_j exp(x_j) */

/* ======== Backward Operations ======== */

/* dx += W^T @ dout */
static inline void matvec_bwd_x(const float *restrict W, const float *restrict dout,
                                  int nout, int nin, float *restrict dx) {
    for (int c = 0; c < nin; c++) {
        float s = 0;
        for (int r = 0; r < nout; r++)
            s += dout[r] * W[r * nin + c];
        dx[c] += s;
    }
}

/* dW += dout x^T */
static inline void matvec_bwd_w(const float *restrict x, const float *restrict dout,
                                  int nout, int nin, float *restrict dW) {
    for (int r = 0; r < nout; r++) {
        float dr = dout[r];
        float *drow = dW + r * nin;
        for (int c = 0; c < nin; c++)
            drow[c] += dr * x[c];
    }
}
/*
 * For y = Wx:
 *   dL/dx = W^T (dL/dy)
 *   dL/dW = (dL/dy) x^T
 */

/* RMS norm backward:
 *   dL/dx_i = scale * dL/dy_i - (scale^3 / n) * x_i * sum_j(dL/dy_j * x_j) */
static inline void rms_norm_bwd(const float *x, float scale, const float *dout,
                                 int n, float *dx) {
    float dot = 0;
    for (int i = 0; i < n; i++)
        dot += dout[i] * x[i];

    float coeff = scale * scale * scale / n;
    for (int i = 0; i < n; i++)
        dx[i] += scale * dout[i] - coeff * x[i] * dot;
}

/* ======== Forward Pass ======== */

static void forward(int token_id, int pos, float *logits_out, Activations *act) {
    float x[N_EMBD], buf[MLP_DIM > N_EMBD ? MLP_DIM : N_EMBD];

    /* Embed token + position */
    for (int i = 0; i < N_EMBD; i++)
        x[i] = W_tok[token_id * N_EMBD + i] + W_pos[pos * N_EMBD + i];
    memcpy(act->embed, x, sizeof(x));

    /* Initial RMS norm (stabilizes early training) */
    act->init_scale = rms_norm(x, N_EMBD, x);

    for (int l = 0; l < N_LAYER; l++) {
        memcpy(act->res_in[l], x, sizeof(x));

        /* Pre-attention norm */
        float xn[N_EMBD];
        act->attn_scale[l] = rms_norm(x, N_EMBD, xn);
        memcpy(act->attn_norm[l], xn, sizeof(xn));

        /* Q, K, V projections */
        float q[N_EMBD], k[N_EMBD], v[N_EMBD];
        matvec(xn, W_q[l], N_EMBD, N_EMBD, q);
        matvec(xn, W_k[l], N_EMBD, N_EMBD, k);
        matvec(xn, W_v[l], N_EMBD, N_EMBD, v);
        memcpy(act->queries[l], q, sizeof(q));

        /* Store K and V in the cache */
        memcpy(key_buf[l][pos], k, sizeof(k));
        memcpy(val_buf[l][pos], v, sizeof(v));
        int ctx_len = pos + 1;

        float inv_sqrt_d = 1.0f / sqrtf((float)N_EMBD / (float)N_HEAD);
        float attn_o[N_EMBD];

        for (int h = 0; h < N_HEAD; h++) {
            int hs = h * HEAD_DIM;

            /* Scaled dot-product attention logits */
            float al[BLOCK_SIZE];
            for (int t = 0; t < ctx_len; t++) {
                float dot = 0;
                for (int j = 0; j < HEAD_DIM; j++)
                    dot += q[hs + j] * key_buf[l][t][hs + j];
                al[t] = dot * inv_sqrt_d;
            }

            /* Softmax over attention logits */
            float mx = al[0];
            for (int t = 1; t < ctx_len; t++)
                if (al[t] > mx) mx = al[t];

            float sm = 0;
            for (int t = 0; t < ctx_len; t++) {
                al[t] = expf(al[t] - mx);
                sm += al[t];
            }
            float inv = 1.0f / sm;
            for (int t = 0; t < ctx_len; t++)
                al[t] *= inv;

            for (int t = 0; t < ctx_len; t++)
                act->attn_weights[l][h][t] = al[t];

            /* Weighted sum of values */
            for (int j = 0; j < HEAD_DIM; j++) {
                float s = 0;
                for (int t = 0; t < ctx_len; t++)
                    s += al[t] * val_buf[l][t][hs + j];
                attn_o[hs + j] = s;
            }
        }

        /* Output projection + residual */
        memcpy(act->attn_proj_in[l], attn_o, sizeof(attn_o));
        matvec(attn_o, W_o[l], N_EMBD, N_EMBD, buf);
        for (int i = 0; i < N_EMBD; i++)
            x[i] = buf[i] + act->res_in[l][i];
        memcpy(act->res_mid[l], x, sizeof(x));

        /* Pre-MLP norm */
        float xn_m[N_EMBD];
        act->mlp_scale[l] = rms_norm(x, N_EMBD, xn_m);
        memcpy(act->mlp_norm[l], xn_m, sizeof(xn_m));

        /* MLP: expand */
        float h1[MLP_DIM];
        matvec(xn_m, W_fc1[l], MLP_DIM, N_EMBD, h1);
        memcpy(act->mlp_h1[l], h1, MLP_DIM * sizeof(float));

        /* Squared ReLU activation */
        float h2[MLP_DIM];
        for (int i = 0; i < MLP_DIM; i++)
            h2[i] = h1[i] > 0 ? h1[i] * h1[i] : 0;
        memcpy(act->mlp_h2[l], h2, MLP_DIM * sizeof(float));

        /* MLP: project + residual */
        matvec(h2, W_fc2[l], N_EMBD, MLP_DIM, buf);
        for (int i = 0; i < N_EMBD; i++)
            x[i] = buf[i] + act->res_mid[l][i];
    }

    /* Final projection to vocabulary logits */
    memcpy(act->out, x, sizeof(x));
    matvec(x, W_out, vocab_size, N_EMBD, logits_out);
}

/* ======== Backward Pass ======== */

static void backward(int n, const int *tokens, const int *targets) {
    memset(dkey, 0, sizeof(dkey));
    memset(dval, 0, sizeof(dval));
    float inv_n = 1.0f / n;

    for (int pos = n - 1; pos >= 0; pos--) {
        Activations *act = &acts[pos];
        int ctx_len = pos + 1;

        /* Gradient of cross-entropy loss w.r.t. logits */
        float dl[MAX_CHARS + 1];
        for (int i = 0; i < vocab_size; i++)
            dl[i] = (probs[pos][i] - (i == targets[pos] ? 1.0f : 0.0f)) * inv_n;

        /* Backprop through the output projection */
        float dx[N_EMBD];
        memset(dx, 0, sizeof(dx));
        matvec_bwd_x(W_out, dl, vocab_size, N_EMBD, dx);
        matvec_bwd_w(act->out, dl, vocab_size, N_EMBD, dW_out);

        for (int l = N_LAYER - 1; l >= 0; l--) {

            /* MLP backward */

            float dh2[MLP_DIM];
            memset(dh2, 0, sizeof(dh2));
            matvec_bwd_x(W_fc2[l], dx, N_EMBD, MLP_DIM, dh2);
            matvec_bwd_w(act->mlp_h2[l], dx, N_EMBD, MLP_DIM, dW_fc2[l]);

            float dh1[MLP_DIM];
            for (int i = 0; i < MLP_DIM; i++)
                dh1[i] = act->mlp_h1[l][i] > 0
                        ? 2.0f * act->mlp_h1[l][i] * dh2[i]
                        : 0;

            float d_xn_mlp[N_EMBD];
            memset(d_xn_mlp, 0, sizeof(d_xn_mlp));
            matvec_bwd_x(W_fc1[l], dh1, MLP_DIM, N_EMBD, d_xn_mlp);
            matvec_bwd_w(act->mlp_norm[l], dh1, MLP_DIM, N_EMBD, dW_fc1[l]);

            float d_res_mid[N_EMBD];
            memset(d_res_mid, 0, sizeof(d_res_mid));
            rms_norm_bwd(act->res_mid[l], act->mlp_scale[l], d_xn_mlp, N_EMBD, d_res_mid);

            for (int i = 0; i < N_EMBD; i++)
                dx[i] += d_res_mid[i];

            /* Attention backward */

            float d_ao[N_EMBD];
            memset(d_ao, 0, sizeof(d_ao));
            matvec_bwd_x(W_o[l], dx, N_EMBD, N_EMBD, d_ao);
            matvec_bwd_w(act->attn_proj_in[l], dx, N_EMBD, N_EMBD, dW_o[l]);

            float d_q[N_EMBD];
            memset(d_q, 0, sizeof(d_q));
            float inv_sqrt_d = 1.0f / sqrtf((float)N_EMBD / (float)N_HEAD);

            for (int h = 0; h < N_HEAD; h++) {
                int hs = h * HEAD_DIM;

                float d_aw[BLOCK_SIZE];
                memset(d_aw, 0, sizeof(d_aw));

                for (int j = 0; j < HEAD_DIM; j++) {
                    for (int t = 0; t < ctx_len; t++) {
                        d_aw[t] += d_ao[hs + j] * val_buf[l][t][hs + j];
                        dval[l][t][hs + j] += act->attn_weights[l][h][t] * d_ao[hs + j];
                    }
                }

                /* Softmax backward */
                float dot = 0;
                for (int t = 0; t < ctx_len; t++)
                    dot += d_aw[t] * act->attn_weights[l][h][t];

                float d_al[BLOCK_SIZE];
                for (int t = 0; t < ctx_len; t++)
                    d_al[t] = act->attn_weights[l][h][t] * (d_aw[t] - dot);

                /* Scaled dot-product backward */
                for (int t = 0; t < ctx_len; t++) {
                    for (int j = 0; j < HEAD_DIM; j++) {
                        d_q[hs + j] += d_al[t] * key_buf[l][t][hs + j] * inv_sqrt_d;
                        dkey[l][t][hs + j] += d_al[t] * act->queries[l][hs + j] * inv_sqrt_d;
                    }
                }
            }

            /* Backprop through Q, K, V projections */
            float d_xn_attn[N_EMBD];
            memset(d_xn_attn, 0, sizeof(d_xn_attn));

            matvec_bwd_x(W_q[l], d_q, N_EMBD, N_EMBD, d_xn_attn);
            matvec_bwd_w(act->attn_norm[l], d_q, N_EMBD, N_EMBD, dW_q[l]);

            matvec_bwd_x(W_k[l], dkey[l][pos], N_EMBD, N_EMBD, d_xn_attn);
            matvec_bwd_w(act->attn_norm[l], dkey[l][pos], N_EMBD, N_EMBD, dW_k[l]);

            matvec_bwd_x(W_v[l], dval[l][pos], N_EMBD, N_EMBD, d_xn_attn);
            matvec_bwd_w(act->attn_norm[l], dval[l][pos], N_EMBD, N_EMBD, dW_v[l]);

            /* Attention norm backward */
            float d_res_in[N_EMBD];
            memset(d_res_in, 0, sizeof(d_res_in));
            rms_norm_bwd(act->res_in[l], act->attn_scale[l], d_xn_attn, N_EMBD, d_res_in);

            for (int i = 0; i < N_EMBD; i++)
                dx[i] = dx[i] + d_res_in[i];
        }

        /* Backprop through initial norm */
        float d_embed[N_EMBD];
        memset(d_embed, 0, sizeof(d_embed));
        rms_norm_bwd(act->embed, act->init_scale, dx, N_EMBD, d_embed);

        /* Accumulate token and position embedding gradients */
        int tok = tokens[pos];
        for (int i = 0; i < N_EMBD; i++) {
            dW_tok[tok * N_EMBD + i] += d_embed[i];
            dW_pos[pos * N_EMBD + i] += d_embed[i];
        }
    }
}

/* ======== Adam Optimizer ======== */

static void adam_step(float *p, float *g, float *m, float *v,
                      int sz, float lr, float b1, float b2, float eps, int step) {
    /* Bias correction: early moment estimates are too small (initialized at 0) */
    float bc1 = 1.0f - powf(b1, step + 1);
    float bc2 = 1.0f - powf(b2, step + 1);

    for (int i = 0; i < sz; i++) {
        m[i] = b1 * m[i] + (1.0f - b1) * g[i];
        v[i] = b2 * v[i] + (1.0f - b2) * g[i] * g[i];
        p[i] -= lr * (m[i] / bc1) / (sqrtf(v[i] / bc2) + eps);
        g[i] = 0;
    }
}
/*
 * m = b1 * m + (1 - b1) * grad
 * v = b2 * v + (1 - b2) * grad^2
 * param -= lr * (m / sqrt(v))
 */

/* ======== Sampling ======== */

/* Draw a sample from a discrete distribution with unnormalized weights w */
static int sample(const float *w, int n) {
    float sum = 0;
    for (int i = 0; i < n; i++)
        sum += w[i];

    float rnd = (float)rand_f64() * sum;
    float cdf = 0;
    for (int i = 0; i < n; i++) {
        cdf += w[i];
        if (rnd < cdf) return i;
    }
    return n - 1;
}

/* ======== Main: Training + Inference ======== */

int main(void) {
    /* Load and shuffle corpus */
    load_corpus("input.txt");

    int *idx = (int *)malloc(n_docs * sizeof(int));
    for (int i = 0; i < n_docs; i++)
        idx[i] = i;
    int_shuffle(idx, n_docs);

    char (*tmp_docs)[MAX_DOC_LEN] = malloc((size_t)n_docs * MAX_DOC_LEN);
    for (int i = 0; i < n_docs; i++)
        memcpy(tmp_docs[i], corpus[idx[i]], MAX_DOC_LEN);
    memcpy(corpus, tmp_docs, (size_t)n_docs * MAX_DOC_LEN);
    free(tmp_docs);
    free(idx);

    printf("num docs: %d\n", n_docs);

    /* Build vocabulary and initialize model */
    build_vocab();
    printf("vocab size: %d\n", vocab_size);
    init_model();

    /* Hyperparameters */
    float lr  = 1e-3f;
    float b1  = 0.9f;
    float b2  = 0.95f;
    float eps = 1e-8f;
    int   num_steps = 5000;

    for (int step = 0; step < num_steps; step++) {
        char *text = corpus[step % n_docs];
        int   tlen = (int)strlen(text);

        /* Tokenize: BOS + characters + BOS (as EOS) */
        int tokens[MAX_DOC_LEN + 2], targets[BLOCK_SIZE];
        tokens[0] = BOS;
        for (int i = 0; i < tlen; i++)
            tokens[i + 1] = tok_id(text[i]);
        tokens[tlen + 1] = BOS;

        int n = BLOCK_SIZE < (tlen + 1) ? BLOCK_SIZE : (tlen + 1);

        /* Forward pass */
        float total_loss = 0;
        float logits[MAX_CHARS + 1];
        for (int pos = 0; pos < n; pos++) {
            targets[pos] = tokens[pos + 1];
            forward(tokens[pos], pos, logits, &acts[pos]);
            softmax(logits, vocab_size, probs[pos]);
            total_loss += -logf(probs[pos][targets[pos]] + 1e-30f);
        }
        float loss = total_loss / n;

        /* Backward pass */
        backward(n, tokens, targets);

        /* Cosine LR schedule: smoothly decays lr to ~0 over training */
        float lr_t = lr * 0.5f * (1.0f + cosf((float)M_PI * step / (float)num_steps));

        /* Update all parameters */
        int emb_sz  = vocab_size * N_EMBD;
        int pos_sz  = BLOCK_SIZE * N_EMBD;
        int attn_sz = N_EMBD * N_EMBD;
        int mlp_sz  = MLP_DIM * N_EMBD;

        adam_step(W_tok, dW_tok, m_tok, v_tok, emb_sz,  lr_t, b1, b2, eps, step);
        adam_step(W_pos, dW_pos, m_pos, v_pos, pos_sz,  lr_t, b1, b2, eps, step);
        adam_step(W_out, dW_out, m_out, v_out, emb_sz,  lr_t, b1, b2, eps, step);

        for (int i = 0; i < N_LAYER; i++) {
            adam_step(W_q[i],   dW_q[i],   m_q[i],   v_q[i],   attn_sz, lr_t, b1, b2, eps, step);
            adam_step(W_k[i],   dW_k[i],   m_k[i],   v_k[i],   attn_sz, lr_t, b1, b2, eps, step);
            adam_step(W_v[i],   dW_v[i],   m_v[i],   v_v[i],   attn_sz, lr_t, b1, b2, eps, step);
            adam_step(W_o[i],   dW_o[i],   m_o[i],   v_o[i],   attn_sz, lr_t, b1, b2, eps, step);
            adam_step(W_fc1[i], dW_fc1[i], m_fc1[i], v_fc1[i], mlp_sz,  lr_t, b1, b2, eps, step);
            adam_step(W_fc2[i], dW_fc2[i], m_fc2[i], v_fc2[i], mlp_sz,  lr_t, b1, b2, eps, step);
        }

        printf("step %4d / %4d | loss %.4f\n", step + 1, num_steps, loss);
    }

    /* Inference */
    float temperature = 0.5f;
    printf("\n=== Inference ===\n");

    for (int s = 0; s < 20; s++) {
        char gen[BLOCK_SIZE + 1];
        int  gen_len = 0, tok = BOS;
        Activations gen_act;

        for (int pos = 0; pos < BLOCK_SIZE; pos++) {
            float logits[MAX_CHARS + 1], p[MAX_CHARS + 1];
            forward(tok, pos, logits, &gen_act);

            /* Apply temperature: lower = more confident, higher = more random */
            float inv_t = 1.0f / temperature;
            for (int i = 0; i < vocab_size; i++)
                logits[i] *= inv_t;

            softmax(logits, vocab_size, p);
            tok = sample(p, vocab_size);

            if (tok == BOS) break;
            if (tok < n_vocab_chars)
                gen[gen_len++] = vocab[tok];
        }

        gen[gen_len] = '\0';
        printf("sample %2d: %s\n", s + 1, gen);

        memset(key_buf, 0, sizeof(key_buf));
        memset(val_buf, 0, sizeof(val_buf));
    }

    /* Cleanup */
    free(W_tok); free(dW_tok); free(m_tok); free(v_tok);
    free(W_pos); free(dW_pos); free(m_pos); free(v_pos);
    free(W_out); free(dW_out); free(m_out); free(v_out);
    for (int i = 0; i < N_LAYER; i++) {
        free(W_q[i]);   free(dW_q[i]);   free(m_q[i]);   free(v_q[i]);
        free(W_k[i]);   free(dW_k[i]);   free(m_k[i]);   free(v_k[i]);
        free(W_v[i]);   free(dW_v[i]);   free(m_v[i]);   free(v_v[i]);
        free(W_o[i]);   free(dW_o[i]);   free(m_o[i]);   free(v_o[i]);
        free(W_fc1[i]); free(dW_fc1[i]); free(m_fc1[i]); free(v_fc1[i]);
        free(W_fc2[i]); free(dW_fc2[i]); free(m_fc2[i]); free(v_fc2[i]);
    }

    return 0;
}
