// Adapted from Andrej Karpathy's llama2.c/run.c, MIT, see LICENSE.llama2.c.
// Added projection backends, checkpoint validation, cached rotations and CLI.
#include "kernel.h"
#include <omp.h>
#include <limits.h>
/* Inference for Llama-2 Transformer model in pure C */

#include <stdio.h>
#include <stdlib.h>
#include <ctype.h>
#include <time.h>
#include <math.h>
#include <string.h>
static void fail(const char *msg) { fprintf(stderr,"%s\n",msg); exit(1); }
#include <fcntl.h>
#if defined _WIN32
    #include "win.h"
#else
    #include <unistd.h>
    #include <sys/mman.h>
#endif
// ----------------------------------------------------------------------------
// Transformer model

typedef struct {
    int dim; // transformer dimension
    int hidden_dim; // for ffn layers
    int n_layers; // number of layers
    int n_heads; // number of query heads
    int n_kv_heads; // number of key/value heads (can be < query heads because of multiquery)
    int vocab_size; // vocabulary size, usually 256 (byte-level)
    int seq_len; // max sequence length
} Config;

typedef struct {
    // token embedding table
    float* token_embedding_table;    // (vocab_size, dim)
    // weights for rmsnorms
    float* rms_att_weight; // (layer, dim) rmsnorm weights
    float* rms_ffn_weight; // (layer, dim)
    // weights for matmuls. note dim == n_heads * head_size
    float* wq; // (layer, dim, n_heads * head_size)
    float* wk; // (layer, dim, n_kv_heads * head_size)
    float* wv; // (layer, dim, n_kv_heads * head_size)
    float* wo; // (layer, n_heads * head_size, dim)
    // weights for ffn
    float* w1; // (layer, hidden_dim, dim)
    float* w2; // (layer, dim, hidden_dim)
    float* w3; // (layer, hidden_dim, dim)
    // final rmsnorm
    float* rms_final_weight; // (dim,)
    // (optional) classifier weights for the logits, on the last layer
    float* wcls;
} TransformerWeights;

typedef struct {
    // current wave of activations
    float *x; // activation at current time stamp (dim,)
    float *xb; // same, but inside a residual branch (dim,)
    float *xb2; // an additional buffer just for convenience (dim,)
    float *hb; // buffer for hidden dimension in the ffn (hidden_dim,)
    float *hb2; // buffer for hidden dimension in the ffn (hidden_dim,)
    float *q; // query (dim,)
    float *k; // key (dim,)
    float *v; // value (dim,)
    float *att; // buffer for scores/attention values (n_heads, seq_len)
    float *logits; // output logits
    // kv cache
    float* key_cache;   // (layer, seq_len, dim)
    float* value_cache; // (layer, seq_len, dim)
} RunState;

typedef struct {
    int packed;
    Matrix *layers, classifier;
    uint8_t *scratch;
    float *rope;
    Config config; // the hyperparameters of the architecture (the blueprint)
    TransformerWeights weights; // the weights of the model
    RunState state; // buffers for the "wave" of activations in the forward pass
    // some more state needed to properly clean up the memory mapping (sigh)
    int fd; // file descriptor for memory mapping
    float* data; // memory mapped data pointer
    ssize_t file_size; // size of the checkpoint file in bytes
} Transformer;

void malloc_run_state(RunState* s, Config* p) {
    // we calloc instead of malloc to keep valgrind happy
    int kv_dim = (p->dim / p->n_heads) * p->n_kv_heads;
    s->x = calloc(4*p->dim, sizeof(float));
    s->xb = calloc(4*p->dim, sizeof(float));
    s->xb2 = calloc(4*p->dim, sizeof(float));
    s->hb = calloc(4*p->hidden_dim, sizeof(float));
    s->hb2 = calloc(4*p->hidden_dim, sizeof(float));
    s->q = calloc(4*p->dim, sizeof(float));
    s->key_cache = calloc((size_t)p->n_layers * p->seq_len * kv_dim, sizeof(float));
    s->value_cache = calloc((size_t)p->n_layers * p->seq_len * kv_dim, sizeof(float));
    s->att = calloc((size_t)p->n_heads * p->seq_len, sizeof(float));
    s->logits = calloc(p->vocab_size, sizeof(float));
    // ensure all mallocs went fine
    if (!s->x || !s->xb || !s->xb2 || !s->hb || !s->hb2 || !s->q
     || !s->key_cache || !s->value_cache || !s->att || !s->logits) {
        fprintf(stderr, "malloc failed!\n");
        exit(EXIT_FAILURE);
    }
}

void free_run_state(RunState* s) {
    free(s->x);
    free(s->xb);
    free(s->xb2);
    free(s->hb);
    free(s->hb2);
    free(s->q);
    free(s->att);
    free(s->logits);
    free(s->key_cache);
    free(s->value_cache);
}

void memory_map_weights(TransformerWeights *w, Config* p, float* ptr, int shared_weights) {
    int head_size = p->dim / p->n_heads;
    // make sure the multiplications below are done in 64bit to fit the parameter counts of 13B+ models
    unsigned long long n_layers = p->n_layers;
    w->token_embedding_table = ptr;
    ptr += (size_t)p->vocab_size * p->dim;
    w->rms_att_weight = ptr;
    ptr += n_layers * p->dim;
    w->wq = ptr;
    ptr += n_layers * p->dim * (p->n_heads * head_size);
    w->wk = ptr;
    ptr += n_layers * p->dim * (p->n_kv_heads * head_size);
    w->wv = ptr;
    ptr += n_layers * p->dim * (p->n_kv_heads * head_size);
    w->wo = ptr;
    ptr += n_layers * (p->n_heads * head_size) * p->dim;
    w->rms_ffn_weight = ptr;
    ptr += n_layers * p->dim;
    w->w1 = ptr;
    ptr += n_layers * p->dim * p->hidden_dim;
    w->w2 = ptr;
    ptr += n_layers * p->hidden_dim * p->dim;
    w->w3 = ptr;
    ptr += n_layers * p->dim * p->hidden_dim;
    w->rms_final_weight = ptr;
    ptr += p->dim;
    ptr += (size_t)p->seq_len * head_size / 2; // skip what used to be freq_cis_real (for RoPE)
    ptr += (size_t)p->seq_len * head_size / 2; // skip what used to be freq_cis_imag (for RoPE)
    w->wcls = shared_weights ? w->token_embedding_table : ptr;
}

static void validate(Config c) {
    if (c.dim<2 || c.dim>65536 || c.hidden_dim<1 || c.hidden_dim>65536 ||
        c.n_layers<1 || c.n_layers>512 || c.n_heads<1 || c.n_heads>c.dim ||
        c.n_kv_heads<1 || c.n_heads%c.n_kv_heads || c.dim%c.n_heads ||
        (c.dim/c.n_heads)%2 || c.vocab_size<259 || c.vocab_size>1000000 ||
        c.seq_len<1 || c.seq_len>1048576) fail("Invalid checkpoint dimensions");
}

static void read_checkpoint(Transformer *t,const char *path,Backend *mode) {
    t->fd=open(path,O_RDONLY);
    if (t->fd<0) { perror(path); exit(1); }
    t->file_size=lseek(t->fd,0,SEEK_END);
    if (t->file_size<64) fail("Missing model header");
    t->data=mmap(NULL,t->file_size,PROT_READ,MAP_PRIVATE,t->fd,0);
    if (t->data==MAP_FAILED) fail("Cannot map model");
    const char *p=(const char *)t->data;
    t->packed=!memcmp(p,"CPULLM02",8);
    if (t->packed) {
        if (p[8]!='4' && p[8]!='8') fail("Unknown precision");
        if (*mode==AUTO) *mode=p[8]=='4'?Q4:int8_backend();
        if (*mode==FP32 || (*mode==Q4)!=(p[8]=='4'))
            fail("Packed file precision does not match requested backend");
        p+=12;
    }
    if (*mode==AVX2 && !has_avx2()) fail("AVX2 required");
    if ((*mode==Q4 || *mode==VNNI) && !has_vnni()) fail("AVX-512 VNNI required");
    Config c;
    memcpy(&c,p,sizeof(c));
    int shared=c.vocab_size>0;
    if (c.vocab_size==INT_MIN) fail("Bad vocabulary size");
    c.vocab_size=abs(c.vocab_size);
    validate(c);
    t->config=c;
    if (t->packed) return;
    size_t d=c.dim, kv=d/c.n_heads*c.n_kv_heads;
    size_t count=d*c.vocab_size*(shared?1:2)+d+c.seq_len*(d/c.n_heads)
        + c.n_layers*(2*d+2*d*d+2*kv*d+3*d*c.hidden_dim);
    if (t->file_size!=(ssize_t)(sizeof(Config)+count*sizeof(float)))
        fail("Expected llama2.c legacy FP32 checkpoint of matching size");
    memory_map_weights(&t->weights,&t->config,t->data+sizeof(Config)/sizeof(float),shared);
}

// Packed files use the same traversal for writing and mapping. Shapes follow
// from the model header. Never serialize native pointers or trust file offsets.
typedef struct {
    FILE *out;
    char *base;
    size_t pos, length;
} Stream;

static void *section(Stream *s,void *data,size_t bytes) {
    size_t padding=(-bytes)&63;
    if (s->out) {
        if (fwrite(data,1,bytes,s->out)!=bytes ||
            fwrite((char[64]){0},1,padding,s->out)!=padding) fail("Write failed");
    } else {
        if (bytes+padding>s->length-s->pos) fail("Truncated packed file");
        data=s->base+s->pos;
    }
    s->pos+=bytes+padding;
    return data;
}

static void matrix_io(Stream *s,Matrix *m,Backend mode,size_t rows,size_t cols) {
    size_t padded=(rows+63)&~(size_t)63;
    m->rows=rows; m->cols=cols; m->mode=mode;
    m->stride=(cols+7)&~(size_t)7;
    if (mode==Q4) {
        m->weights=section(s,m->weights,padded/64*((cols+31)/32)*1152);
    } else {
        m->weights=section(s,m->weights,padded*m->stride);
        m->scale=section(s,m->scale,padded*sizeof(float));
        m->bias=section(s,m->bias,padded*sizeof(int32_t));
    }
}

static void packed_io(Transformer *t,Backend mode,FILE *out) {
    Config c=t->config;
    TransformerWeights *w=&t->weights;
    size_t d=c.dim,h=c.hidden_dim,kv=d/c.n_heads*c.n_kv_heads;
    Stream s={out,(char *)t->data,64,t->file_size};
    if (out) {
        char header[64]="CPULLM02";
        header[8]=mode==Q4?'4':'8';
        memcpy(header+12,&c,sizeof c);
        if (fwrite(header,1,64,out)!=64) fail("Header write failed");
    }
    w->token_embedding_table=section(&s,w->token_embedding_table,d*c.vocab_size*4);
    w->rms_att_weight=section(&s,w->rms_att_weight,d*c.n_layers*4);
    w->rms_ffn_weight=section(&s,w->rms_ffn_weight,d*c.n_layers*4);
    w->rms_final_weight=section(&s,w->rms_final_weight,d*4);
    for (int l=0;l<c.n_layers;l++) {
        Matrix *m=t->layers+7*l;
        matrix_io(&s,m+0,mode,d,d);
        matrix_io(&s,m+1,mode,kv,d);
        matrix_io(&s,m+2,mode,kv,d);
        matrix_io(&s,m+3,mode,d,d);
        matrix_io(&s,m+4,mode,h,d);
        matrix_io(&s,m+5,mode,h,d);
        matrix_io(&s,m+6,mode,d,h);
    }
    matrix_io(&s,&t->classifier,mode,c.vocab_size,d);
    if (!out && s.pos!=s.length) fail("Unexpected packed file size");
}

void build_transformer(Transformer *t, char* checkpoint_path, Backend mode) {
    // read in the Config and the Weights from the checkpoint
    read_checkpoint(t,checkpoint_path,&mode);
    // allocate the RunState buffers
    Config *c=&t->config;
    TransformerWeights *w=&t->weights;
    malloc_run_state(&t->state,c);
    size_t d=c->dim, h=c->hidden_dim, kv=d/c->n_heads*c->n_kv_heads;
    size_t hs=d/c->n_heads;
    t->layers=calloc(c->n_layers*7,sizeof(Matrix));
    t->scratch=malloc(4*((d>h?d:h)+7));
    t->rope=malloc(hs*c->seq_len*sizeof(float));
    if (!t->layers || !t->scratch || !t->rope) fail("Allocation failed");
    for (int pos=0;pos<c->seq_len;pos++)
        for (size_t i=0;i<hs;i+=2) {
            float a=pos*(1.f/powf(10000.f,(float)i/hs));
            t->rope[pos*hs+i]=cosf(a);
            t->rope[pos*hs+i+1]=sinf(a);
        }
    if (t->packed) { packed_io(t,mode,NULL); return; }
    for (int l=0;l<c->n_layers;l++) {
        Matrix *m=t->layers+7*l;
        m[0]=pack(w->wq+l*d*d,d,d,mode);
        m[1]=pack(w->wk+l*d*kv,kv,d,mode);
        m[2]=pack(w->wv+l*d*kv,kv,d,mode);
        m[3]=pack(w->wo+l*d*d,d,d,mode);
        m[4]=pack(w->w1+l*d*h,h,d,mode);
        m[5]=pack(w->w3+l*d*h,h,d,mode);
        m[6]=pack(w->w2+l*d*h,d,h,mode);
    }
    t->classifier=pack(w->wcls,c->vocab_size,d,mode);
}

void free_transformer(Transformer* t) {
    if (!t->packed) {
        for (int i=0;i<7*t->config.n_layers;i++) release(t->layers+i);
        release(&t->classifier);
    }
    free(t->layers); free(t->scratch); free(t->rope);
    // close the memory mapping
    if (t->data != MAP_FAILED) { munmap(t->data, t->file_size); }
    if (t->fd != -1) { close(t->fd); }
    // free the RunState buffers
    free_run_state(&t->state);
}

// ----------------------------------------------------------------------------
// neural net blocks; the dynamics of the Transformer

void rmsnorm(float* o, float* x, float* weight, int size) {
    // calculate sum of squares
    float ss = 0.0f;
    for (int j = 0; j < size; j++) {
        ss += x[j] * x[j];
    }
    ss /= size;
    ss += 1e-5f;
    ss = 1.0f / sqrtf(ss);
    // normalize and scale
    for (int j = 0; j < size; j++) {
        o[j] = weight[j] * (ss * x[j]);
    }
}

void softmax(float* x, int size) {
    // find max value (for numerical stability)
    float max_val = x[0];
    for (int i = 1; i < size; i++) {
        if (x[i] > max_val) {
            max_val = x[i];
        }
    }
    // exp and sum
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    // normalize
    for (int i = 0; i < size; i++) {
        x[i] /= sum;
    }
}

static void attention(Transformer *transformer,size_t loff,int pos,
                      float *query,float *key,float *result) {
    Config *p=&transformer->config;
    RunState *s=&transformer->state;
    int dim=p->dim, head_size=dim/p->n_heads;
    int kv_dim=head_size*p->n_kv_heads, kv_mul=p->n_heads/p->n_kv_heads;
    // RoPE relative positional encoding: complex-valued rotate q and k in each head
    for (int i = 0; i < dim; i+=2) {
        int head_dim = i % head_size;
        float *rot=transformer->rope+(size_t)pos*head_size+head_dim;
        float fcr=rot[0], fci=rot[1];
        int rotn = i < kv_dim ? 2 : 1; // how many vectors? 2 = q & k, 1 = q only
        for (int v = 0; v < rotn; v++) {
            float* vec = v == 0 ? query : key; // the vector to rotate (query or key)
            float v0 = vec[i];
            float v1 = vec[i+1];
            vec[i]   = v0 * fcr - v1 * fci;
            vec[i+1] = v0 * fci + v1 * fcr;
        }
    }

    // multihead attention. iterate over all heads
    int h;
    #pragma omp parallel for private(h)
    for (h = 0; h < p->n_heads; h++) {
        // get the query vector for this head
        float* q = query + h * head_size;
        // attention scores for this head
        float* att = s->att + (size_t)h * p->seq_len;
        // iterate over all timesteps, including the current one
        for (int t = 0; t <= pos; t++) {
            // get the key vector for this head and at this timestep
            float* k = s->key_cache + loff + (size_t)t * kv_dim + (h / kv_mul) * head_size;
            // calculate the attention score as the dot product of q and k
            float score = 0.0f;
            for (int i = 0; i < head_size; i++) {
                score += q[i] * k[i];
            }
            score /= sqrtf(head_size);
            // save the score to the attention buffer
            att[t] = score;
        }

        // softmax the scores to get attention weights, from 0..pos inclusively
        softmax(att, pos + 1);

        // weighted sum of the values, store back into xb
        float* xb = result + h * head_size;
        memset(xb, 0, head_size * sizeof(float));
        for (int t = 0; t <= pos; t++) {
            // get the value vector for this head and at this timestep
            float* v = s->value_cache + loff + (size_t)t * kv_dim + (h / kv_mul) * head_size;
            // get the attention weight for this timestep
            float a = att[t];
            // accumulate the weighted value into xb
            for (int i = 0; i < head_size; i++) {
                xb[i] += a * v[i];
            }
        }
    }

}

// A block is either one decode step or four known prompt tokens.
// K/V projections are contiguous. Attention remains causal, including RoPE.
static float *block(Transformer *t,const int *ids,int pos,int batch,int logits) {
    Config *p=&t->config;
    TransformerWeights *w=&t->weights;
    RunState *s=&t->state;
    size_t d=p->dim, h=p->hidden_dim, kv=d/p->n_heads*p->n_kv_heads;
    void (*multiply)(const Matrix *,const float *,float *,uint8_t *)=
        batch==4 ? project_four : project;
    for (int i=0;i<batch;i++)
        memcpy(s->x+i*d,w->token_embedding_table+ids[i]*d,d*sizeof(float));
    for (int l=0;l<p->n_layers;l++) {
        Matrix *m=t->layers+7*l;
        size_t loff=(size_t)l*p->seq_len*kv;
        s->k=s->key_cache+loff+pos*kv;
        s->v=s->value_cache+loff+pos*kv;
        for (int i=0;i<batch;i++)
            rmsnorm(s->xb+i*d,s->x+i*d,w->rms_att_weight+l*d,d);
        multiply(m+0,s->xb,s->q,t->scratch);
        multiply(m+1,s->xb,s->k,t->scratch);
        multiply(m+2,s->xb,s->v,t->scratch);
        for (int i=0;i<batch;i++)
            attention(t,loff,pos+i,s->q+i*d,s->k+i*kv,s->xb+i*d);
        multiply(m+3,s->xb,s->xb2,t->scratch);
        for (size_t i=0;i<batch*d;i++) s->x[i]+=s->xb2[i];

        for (int i=0;i<batch;i++)
            rmsnorm(s->xb+i*d,s->x+i*d,w->rms_ffn_weight+l*d,d);
        multiply(m+4,s->xb,s->hb,t->scratch);
        multiply(m+5,s->xb,s->hb2,t->scratch);
        for (size_t i=0;i<batch*h;i++) {
            float v=s->hb[i];
            s->hb[i]=(v*(1.f/(1.f+expf(-v))))*s->hb2[i];
        }
        multiply(m+6,s->hb,s->xb,t->scratch);
        for (size_t i=0;i<batch*d;i++) s->x[i]+=s->xb[i];
    }
    if (!logits) return NULL;
    float *last=s->x+(batch-1)*d;
    rmsnorm(last,last,w->rms_final_weight,d);
    project(&t->classifier,last,s->logits,t->scratch);
    return s->logits;
}

static float *forward(Transformer *t,int id,int pos,int logits) {
    return block(t,&id,pos,1,logits);
}

static void prefill(Transformer *t,const int *ids,int n,int use_four) {
    int pos=0;
    if (use_four)
        for (;pos+4<=n;pos+=4) block(t,ids+pos,pos,4,0);
    for (;pos<n;pos++) forward(t,ids[pos],pos,0);
}

// ----------------------------------------------------------------------------
// The Byte Pair Encoding (BPE) Tokenizer that translates strings <-> tokens

typedef struct {
    char *str;
    int id;
} TokenIndex;

typedef struct {
    char** vocab;
    float* vocab_scores;
    TokenIndex *sorted_vocab;
    int vocab_size;
    unsigned int max_token_length;
    unsigned char byte_pieces[512]; // stores all single-byte strings
} Tokenizer;

int compare_tokens(const void *a, const void *b) {
    return strcmp(((TokenIndex*)a)->str, ((TokenIndex*)b)->str);
}

void build_tokenizer(Tokenizer* t, char* tokenizer_path, int vocab_size) {
    // i should have written the vocab_size into the tokenizer file... sigh
    t->vocab_size = vocab_size;
    // malloc space to hold the scores and the strings
    t->vocab = (char**)malloc(vocab_size * sizeof(char*));
    t->vocab_scores = (float*)malloc(vocab_size * sizeof(float));
    t->sorted_vocab = NULL; // initialized lazily
    for (int i = 0; i < 256; i++) {
        t->byte_pieces[i * 2] = (unsigned char)i;
        t->byte_pieces[i * 2 + 1] = '\0';
    }
    // read in the file
    FILE *file = fopen(tokenizer_path, "rb");
    if (!file) { fprintf(stderr, "couldn't load %s\n", tokenizer_path); exit(EXIT_FAILURE); }
    if (fread(&t->max_token_length, sizeof(int), 1, file) != 1) { fprintf(stderr, "failed read\n"); exit(EXIT_FAILURE); }
    if (t->max_token_length<4 || t->max_token_length>65536) fail("Invalid tokenizer");
    int len;
    for (int i = 0; i < vocab_size; i++) {
        if (fread(t->vocab_scores + i, sizeof(float), 1, file) != 1) { fprintf(stderr, "failed read\n"); exit(EXIT_FAILURE);}
        if (fread(&len, sizeof(int), 1, file) != 1) { fprintf(stderr, "failed read\n"); exit(EXIT_FAILURE); }
        if (len<1 || (unsigned)len>t->max_token_length) fail("Invalid token length");
        t->vocab[i] = (char *)malloc(len + 1);
        if (fread(t->vocab[i], len, 1, file) != 1) { fprintf(stderr, "failed read\n"); exit(EXIT_FAILURE); }
        t->vocab[i][len] = '\0'; // add the string terminating token
    }
    fclose(file);
}

void free_tokenizer(Tokenizer* t) {
    for (int i = 0; i < t->vocab_size; i++) { free(t->vocab[i]); }
    free(t->vocab);
    free(t->vocab_scores);
    free(t->sorted_vocab);
}

char* decode(Tokenizer* t, int prev_token, int token) {
    char *piece = t->vocab[token];
    // following BOS (1) token, sentencepiece decoder strips any leading whitespace (see PR #89)
    if (prev_token == 1 && piece[0] == ' ') { piece++; }
    // careful, some tokens designate raw bytes, and look like e.g. '<0x01>'
    // parse this and convert and return the actual byte
    unsigned char byte_val;
    if (sscanf(piece, "<0x%02hhX>", &byte_val) == 1) {
        piece = (char*)t->byte_pieces + byte_val * 2;
    }
    return piece;
}

void safe_printf(char *piece) {
    // piece might be a raw byte token, and we only want to print printable chars or whitespace
    // because some of the other bytes can be various control codes, backspace, etc.
    if (piece == NULL) { return; }
    if (piece[0] == '\0') { return; }
    if (piece[1] == '\0') {
        unsigned char byte_val = piece[0];
        if (!(isprint(byte_val) || isspace(byte_val))) {
            return; // bad byte, don't print it
        }
    }
    printf("%s", piece);
}

int str_lookup(char *str, TokenIndex *sorted_vocab, int vocab_size) {
    // efficiently find the perfect match for str in vocab, return its index or -1 if not found
    TokenIndex tok = { .str = str }; // acts as the key to search for
    TokenIndex *res = bsearch(&tok, sorted_vocab, vocab_size, sizeof(TokenIndex), compare_tokens);
    return res != NULL ? res->id : -1;
}

void encode(Tokenizer* t, char *text, int8_t bos, int8_t eos, int *tokens, int *n_tokens) {
    // encode the string text (input) into an upper-bound preallocated tokens[] array
    // bos != 0 means prepend the BOS token (=1), eos != 0 means append the EOS token (=2)
    if (text == NULL) { fprintf(stderr, "cannot encode NULL text\n"); exit(EXIT_FAILURE); }

    if (t->sorted_vocab == NULL) {
        // lazily malloc and sort the vocabulary
        t->sorted_vocab = malloc(t->vocab_size * sizeof(TokenIndex));
        for (int i = 0; i < t->vocab_size; i++) {
            t->sorted_vocab[i].str = t->vocab[i];
            t->sorted_vocab[i].id = i;
        }
        qsort(t->sorted_vocab, t->vocab_size, sizeof(TokenIndex), compare_tokens);
    }

    // create a temporary buffer that will store merge candidates of always two consecutive tokens
    // *2 for concat, +1 for null terminator +2 for UTF8 (in case max_token_length is 1)
    char* str_buffer = malloc((t->max_token_length*2 +1 +2) * sizeof(char));
    size_t str_len = 0;

    // start at 0 tokens
    *n_tokens = 0;

    // add optional BOS (=1) token, if desired
    if (bos) tokens[(*n_tokens)++] = 1;

    // add_dummy_prefix is true by default
    // so prepend a dummy prefix token to the input string, but only if text != ""
    // TODO: pretty sure this isn't correct in the general case but I don't have the
    // energy to read more of the sentencepiece code to figure out what it's doing
    if (text[0] != '\0') {
        int dummy_prefix = str_lookup(" ", t->sorted_vocab, t->vocab_size);
        if (dummy_prefix<0) fail("Missing prefix token");
        tokens[(*n_tokens)++] = dummy_prefix;
    }

    // Okay UTF-8 time. This will get messy. Here is the reference from Wikipedia:
    // Code point ↔ UTF-8 conversion
    // First code point	Last code point	Byte 1	Byte 2	Byte 3	Byte 4
    // U+0000	U+007F	    0xxxxxxx
    // U+0080	U+07FF	    110xxxxx	10xxxxxx
    // U+0800	U+FFFF	    1110xxxx	10xxxxxx	10xxxxxx
    // U+10000	U+10FFFF    11110xxx	10xxxxxx	10xxxxxx	10xxxxxx

    // process the raw (UTF-8) byte sequence of the input string
    for (char *c = text; *c != '\0'; c++) {

        // reset buffer if the current byte is ASCII or a leading byte
        // 0xC0 is 11000000, so (*c & 0xC0) keeps the first 2 bits and zeros the rest
        // 0x80 is 10000000
        // in UTF-8, all continuation bytes start with "10" in first two bits
        // so in English this is: "if this byte is not a continuation byte"
        if ((*c & 0xC0) != 0x80) {
            // this byte must be either a leading byte (11...) or an ASCII char (0x...)
            // => reset our location, as we're starting a new UTF-8 codepoint
            str_len = 0;
        }

        // append the current byte to the buffer
        str_buffer[str_len++] = *c; // ++ is post-increment, incremented after this line
        str_buffer[str_len] = '\0';

        // while the next character is a continuation byte, continue appending
        // but if there are too many of them, just stop to avoid overruning str_buffer size.
        if ((*(c+1) & 0xC0) == 0x80 && str_len < 4) {
            continue;
        }

        // ok c+1 is not a continuation byte, so we've read in a full codepoint
        int id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);

        if (id != -1) {
            // we found this codepoint in vocab, add it as a token
            tokens[(*n_tokens)++] = id;
        } else {
            // byte_fallback encoding: just encode each byte as a token
            // +3 is here because the first 3 vocab elements are <unk>, <s>, </s>
            // so the individual bytes only start at index 3
            for (size_t i=0; i < str_len; i++) {
                tokens[(*n_tokens)++] = (unsigned char)str_buffer[i] + 3;
            }
        }
        str_len = 0; // protect against a sequence of stray UTF8 continuation bytes
    }

    // merge the best consecutive pair each iteration, according the scores in vocab_scores
    while (1) {
        float best_score = -1e10;
        int best_id = -1;
        int best_idx = -1;

        for (int i=0; i < (*n_tokens-1); i++) {
            // check if we can merge the pair (tokens[i], tokens[i+1])
            sprintf(str_buffer, "%s%s", t->vocab[tokens[i]], t->vocab[tokens[i+1]]);
            int id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);
            if (id != -1 && t->vocab_scores[id] > best_score) {
                // this merge pair exists in vocab! record its score and position
                best_score = t->vocab_scores[id];
                best_id = id;
                best_idx = i;
            }
        }

        if (best_idx == -1) {
            break; // we couldn't find any more pairs to merge, so we're done
        }

        // merge the consecutive pair (best_idx, best_idx+1) into new token best_id
        tokens[best_idx] = best_id;
        // delete token at position best_idx+1, shift the entire sequence back 1
        for (int i = best_idx+1; i < (*n_tokens-1); i++) {
            tokens[i] = tokens[i+1];
        }
        (*n_tokens)--; // token length decreased
    }

    // add optional EOS (=2) token, if desired
    if (eos) tokens[(*n_tokens)++] = 2;

    free(str_buffer);
}

// ----------------------------------------------------------------------------
static int best(const float *logits,int n) {
    int id=0;
    for (int i=1;i<n;i++) if (logits[i]>logits[id]) id=i;
    return id;
}

static int positive(char *s) {
    char *end;
    long n=strtol(s,&end,10);
    if (*end || n<1 || n>INT_MAX) fail("Expected a positive integer");
    return n;
}

// Benchmark exactly the same prefix at every step, even after a top-1 flip.
static double timed(Transformer *t,int *tokens,int steps) {
    double start=omp_get_wtime();
    for (int i=0;i<steps;i++) forward(t,tokens[i],i,1);
    return steps/(omp_get_wtime()-start);
}

static void benchmark(Transformer *q,char *path,int *tokens,int prompt,int steps,int reps) {
    Transformer fp={0};
    build_transformer(&fp,path,FP32);
    int v=fp.config.vocab_size, matches=0;
    double kl=0,tv=0;
    for (int i=0;i<steps;i++) {
        float *a=forward(&fp,tokens[i],i,1), *b=forward(q,tokens[i],i,1);
        int id=best(a,v), other=best(b,v);
        if (i+1>=prompt) tokens[i+1]=id;
        matches+=id==other;
        double sa=0,sb=0;
        for(int j=0;j<v;j++) {
            sa+=exp((double)a[j]-a[id]);
            sb+=exp((double)b[j]-b[other]);
        }
        double za=log(sa)+a[id],zb=log(sb)+b[other];
        for(int j=0;j<v;j++) {
            double p=exp(a[j]-za), r=exp(b[j]-zb);
            kl+=p*((a[j]-za)-(b[j]-zb));
            tv+=fabs(p-r)*0.5;
        }
    }
    if (!isfinite(kl) || !isfinite(tv)) fail("Nonfinite logits");
    printf("steps=%d matches=%d mean_kl=%.8f mean_tv=%.8f\n",steps,matches,kl/steps,tv/steps);
    for(int i=0;i<reps;i++) {
        double a,b;
        if (i%2) { b=timed(q,tokens,steps); a=timed(&fp,tokens,steps); }
        else { a=timed(&fp,tokens,steps); b=timed(q,tokens,steps); }
        printf("trial=%d fp32_tps=%.3f quant_tps=%.3f speedup=%.3f\n",i+1,a,b,b/a);
        fflush(stdout);
    }
    free_transformer(&fp);
}

// Compare single-token and four-token prefill on the same inputs. Replaying
// from position zero overwrites every cache entry read in the current pass.
static void bench_prompt(Transformer *t,const int *ids,int n,int reps) {
    if ((t->classifier.mode!=VNNI && t->classifier.mode!=Q4) || n<4) fail("Need VNNI and at least four tokens");
    Config c=t->config;
    size_t kv=(size_t)c.dim/c.n_heads*c.n_kv_heads;
    size_t bytes=kv*n*sizeof(float);
    char *saved=malloc(bytes*2*c.n_layers);
    if (!saved) fail("Cannot allocate reference cache");
    for (int round=0;round<=reps;round++) {
        double rate[2];
        for(int i=0;i<2;i++) {
            int four=i^(round&1);
            double start=omp_get_wtime();
            prefill(t,ids,n,four);
            rate[four]=n/(omp_get_wtime()-start);
            if (round==0) {
                for (int l=0;l<c.n_layers;l++) {
                    size_t off=l*kv*c.seq_len;
                    for(int value=0;value<2;value++) {
                        char *expected=saved+(2*l+value)*bytes;
                        float *actual=(value?t->state.value_cache:t->state.key_cache)+off;
                        if (!four) memcpy(expected,actual,bytes);
                        else if (memcmp(expected,actual,bytes)) fail("KV cache mismatch");
                    }
                }
            }
        }
        if (!round) printf("tokens=%d kv_cache=identical\n",n);
        else printf("trial=%d one_tps=%.2f four_tps=%.2f speedup=%.3f\n",
                    round,rate[0],rate[1],rate[1]/rate[0]);
    }
    free(saved);
}

int main(int argc,char **argv) {
    if (argc==5 && (!strcmp(argv[1],"pack4") || !strcmp(argv[1],"pack8"))) {
        int threads=positive(argv[4]);
        if (threads>1024) fail("Too many threads");
        omp_set_num_threads(threads);
        Transformer t={0};
        build_transformer(&t,argv[2],argv[1][4]=='4'?Q4:AUTO);
        if (t.packed) fail("Expected FP32 input");
        FILE *out=fopen(argv[3],"wbx");
        if (!out) { perror(argv[3]); return 1; }
        packed_io(&t,t.classifier.mode,out);
        if (fclose(out)) fail("Model write failed");
        free_transformer(&t);
        return 0;
    }
    if (argc<3 || argc>8) {
        fprintf(stderr,"%s pack4|pack8 INPUT OUTPUT THREADS\n",argv[0]);
        fprintf(stderr,"Usage: %s MODEL TOKENIZER [auto|fp32|portable|avx2|vnni|q4|bench|bench4|prefill] [prompt] [steps] [threads] [trials]\n",argv[0]);
        return 1;
    }
    char *mode=argc>3?argv[3]:"auto", *text=argc>4?argv[4]:"Once upon a time";
    int steps=argc>5?positive(argv[5]):64, threads=argc>6?positive(argv[6]):1;
    int reps=argc>7?positive(argv[7]):5;
    if (threads>1024) fail("Too many threads");
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    int prompt_test=!strcmp(mode,"prefill");
    int bench=!strcmp(mode,"bench") || !strcmp(mode,"bench4");
    Backend b=AUTO;
    if (!strcmp(mode,"fp32")) b=FP32;
    else if (!strcmp(mode,"portable")) b=PORTABLE;
    else if (!strcmp(mode,"avx2")) b=AVX2;
    else if (!strcmp(mode,"vnni")) b=VNNI;
    else if (!strcmp(mode,"q4") || !strcmp(mode,"bench4")) b=Q4;
    else if (!prompt_test && !bench && strcmp(mode,"auto")) fail("Unknown mode");
    Transformer t={0};
    double start=omp_get_wtime();
    build_transformer(&t,argv[1],b);
    fprintf(stderr,"backend=%s threads=%d setup_ms=%.2f\n",
            ((char*[]){"fp32","portable","vnni","auto","q4","avx2"})[t.classifier.mode],threads,
            1000*(omp_get_wtime()-start));
    Tokenizer tok={0};
    build_tokenizer(&tok,argv[2],t.config.vocab_size);
    int count=0;
    int *ids=calloc(strlen(text)+t.config.seq_len+4,sizeof(int));
    if (!ids) fail("Allocation failed");
    encode(&tok,text,1,0,ids,&count);
    if (count>t.config.seq_len || steps>t.config.seq_len || (bench && count>steps))
        fail("Prompt or steps exceed available context or benchmark length");
    if (bench && t.packed) fail("Benchmark needs original FP32 file");
    if (prompt_test) bench_prompt(&t,ids,count,reps);
    else if (bench) benchmark(&t,argv[1],ids,count,steps,reps);
    else {
        fputs(text,stdout);
        int token=ids[0], generated=0;
        double begin=omp_get_wtime();
        prefill(&t,ids,count-1,t.classifier.mode==VNNI || t.classifier.mode==Q4);
        if (count>1) fprintf(stderr,"prefill_tokens=%d prefill_ms=%.3f\n",
                             count-1,1000*(omp_get_wtime()-begin));
        token=ids[count-1];
        start=omp_get_wtime();
        for(int pos=count-1;pos<t.config.seq_len && generated<steps;pos++) {
            int next=best(forward(&t,token,pos,1),t.config.vocab_size);
            if (next==1 || next==2) break;
            safe_printf(decode(&tok,token,next));
            token=next;
            generated++;
        }
        double elapsed=omp_get_wtime()-start;
        puts("");
        fprintf(stderr,"generated=%d decode_tps=%.2f\n",generated,generated/elapsed);
    }
    free(ids);
    free_tokenizer(&tok);
    free_transformer(&t);
    return 0;
}
