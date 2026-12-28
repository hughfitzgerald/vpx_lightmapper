/*
 * Native port of the island placement loop of vlm_nest.perform_nesting.
 *
 * This is a line-by-line translation of the Python "discrete bottom-left"
 * placement so that it produces exactly the same placements and the same
 * free-span lists. Do not "improve" the algorithm here (for example by
 * re-checking earlier spans after y moves, or by picking a better matching
 * free span in the update step): any change of behaviour changes layouts.
 *
 * Data model (same as the Python code):
 *   A span is a triple (start, end, length) with an inclusive end.
 *   An island has 4 rotated masks; each mask is a list of columns; each
 *   column is a list of spans.
 *   A target page is tex_w columns; each column is a sorted list of free spans,
 *   initialised to a single span (0, tex_h-1, tex_h).
 *
 * Build: cc -O2 -shared -fPIC -o vlm_nest_native.so vlm_nest_native.c
 */
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define VN_API __declspec(dllexport)
#else
#define VN_API __attribute__((visibility("default")))
#endif

typedef struct { int *d; int len, cap; } Col;  /* len = number of triples */
typedef struct { Col *cols; } Page;
typedef struct { int tex_w, tex_h, npages, cap; Page *pages; } Ctx;

static int col_reserve(Col *c, int need)
{
    if (need <= c->cap) return 0;
    int cap = c->cap ? c->cap * 2 : 4;
    while (cap < need) cap *= 2;
    int *d = (int *)realloc(c->d, (size_t)cap * 3 * sizeof(int));
    if (!d) return -1;
    c->d = d; c->cap = cap;
    return 0;
}

/* Python: list.insert(i, (a, b, l)) */
static int col_insert(Col *c, int i, int a, int b, int l)
{
    if (col_reserve(c, c->len + 1)) return -1;
    memmove(c->d + 3 * (i + 1), c->d + 3 * i, (size_t)(c->len - i) * 3 * sizeof(int));
    c->d[3 * i] = a; c->d[3 * i + 1] = b; c->d[3 * i + 2] = l;
    c->len++;
    return 0;
}

/* Python: list.pop(i) */
static void col_pop(Col *c, int i)
{
    memmove(c->d + 3 * i, c->d + 3 * (i + 1), (size_t)(c->len - i - 1) * 3 * sizeof(int));
    c->len--;
}

static int ensure_page(Ctx *ctx, int n)
{
    while (ctx->npages <= n) {
        if (ctx->npages == ctx->cap) {
            int cap = ctx->cap ? ctx->cap * 2 : 4;
            Page *p = (Page *)realloc(ctx->pages, (size_t)cap * sizeof(Page));
            if (!p) return -1;
            ctx->pages = p; ctx->cap = cap;
        }
        Page *pg = &ctx->pages[ctx->npages];
        pg->cols = (Col *)calloc((size_t)ctx->tex_w, sizeof(Col));
        if (!pg->cols) return -1;
        for (int i = 0; i < ctx->tex_w; i++) {
            if (col_insert(&pg->cols[i], 0, 0, ctx->tex_h - 1, ctx->tex_h)) return -1;
        }
        ctx->npages++;
    }
    return 0;
}

VN_API void *vn_create(int tex_w, int tex_h)
{
    Ctx *ctx = (Ctx *)calloc(1, sizeof(Ctx));
    if (!ctx) return NULL;
    ctx->tex_w = tex_w; ctx->tex_h = tex_h;
    return ctx;
}

VN_API void vn_free(void *h)
{
    Ctx *ctx = (Ctx *)h;
    if (!ctx) return;
    for (int p = 0; p < ctx->npages; p++) {
        for (int i = 0; i < ctx->tex_w; i++) free(ctx->pages[p].cols[i].d);
        free(ctx->pages[p].cols);
    }
    free(ctx->pages);
    free(ctx);
}

VN_API int vn_npages(void *h) { return ((Ctx *)h)->npages; }

/* Number of free spans in each column of a page (counts has tex_w entries); returns the total. */
VN_API int vn_page_counts(void *h, int page, int *counts)
{
    Ctx *ctx = (Ctx *)h; int total = 0;
    for (int i = 0; i < ctx->tex_w; i++) { counts[i] = ctx->pages[page].cols[i].len; total += counts[i]; }
    return total;
}

/* All free spans of a page, column after column, as flat triples. */
VN_API void vn_page_spans(void *h, int page, int *out)
{
    Ctx *ctx = (Ctx *)h;
    for (int i = 0; i < ctx->tex_w; i++) {
        Col *c = &ctx->pages[page].cols[i];
        memcpy(out, c->d, (size_t)c->len * 3 * sizeof(int));
        out += 3 * c->len;
    }
}

/*
 * Place islands in order (they must already be sorted and filtered the way
 * perform_nesting does it).
 *   rot_w[k*4+r]       number of columns of rotation r of island k
 *   rot_col_off[k*4+r] index of its first column in col_span_off
 *   col_span_off[c]    index of the first span of column c (c+1 gives the end)
 *   spans              flat (start, end, length) triples
 *   out_place[k*4..]   (page, x, y, rot) for each placed island
 * Returns:
 *   -1        all islands placed
 *   k >= 0    single page mode: island k did not fit; out_place[k] holds the
 *             values the Python code stores before returning
 *   -2 - k    island k reached past the right edge (the Python code raises
 *             IndexError there); the caller should fall back to Python
 *   -1000000  out of memory
 */
VN_API int vn_place(void *h, int n_islands,
                    const int *rot_w, const int *rot_col_off,
                    const int *col_span_off, const int *spans,
                    int only_one_page, int *out_place)
{
    Ctx *ctx = (Ctx *)h;
    const int tex_w = ctx->tex_w;
    static const int order_a[4] = {0, 2, 1, 3}, order_b[4] = {1, 3, 0, 2};

    for (int k = 0; k < n_islands; k++) {
        const int island_w = rot_w[k * 4 + 0];
        const int island_h = rot_w[k * 4 + 1];
        const int *rot_order = island_w <= island_h ? order_a : order_b;
        int x = 0, y = 0, n = 0, n_succeeded = 0, col_index = 0, rot_index = 0, rot, w;

        for (;;) {
            const int col = col_index;
            rot = rot_order[rot_index];
            const int x_start = x, y_start = y;
            w = rot_w[k * 4 + rot];
            if (ensure_page(ctx, n)) return -1000000;
            col_index = (col_index + 1) % w;
            if (x + col >= tex_w) return -2 - k;
            Col *tc = &ctx->pages[n].cols[x + col];
            const int ci = rot_col_off[k * 4 + rot] + col;
            for (int s = col_span_off[ci]; s < col_span_off[ci + 1]; s++) {
                const int *sp = spans + 3 * s;
                const int *place = NULL;
                for (int i = 0; i < tc->len; i++) {
                    const int *p = tc->d + 3 * i;
                    if (sp[2] <= p[2] && y + sp[1] <= p[1]) { place = p; break; }
                }
                if (!place) { x = x + 1; break; }
                if (place[0] > y + sp[0]) y = place[0] - sp[0];
            }
            if (x == x_start) {
                if (y == y_start) {
                    n_succeeded++;
                    if (n_succeeded >= w) break;
                } else {
                    n_succeeded = 0;
                }
            } else {
                n_succeeded = 0;
                y = 0;
                if (x + w >= tex_w) {
                    x = 0;
                    col_index = 0;
                    rot_index++;
                    if (rot_index >= 4) {
                        rot_index = 0;
                        n++;
                        if (only_one_page) {
                            out_place[k * 4 + 0] = n; out_place[k * 4 + 1] = x;
                            out_place[k * 4 + 2] = y; out_place[k * 4 + 3] = rot;
                            return k;
                        }
                    }
                }
            }
        }
        out_place[k * 4 + 0] = n; out_place[k * 4 + 1] = x;
        out_place[k * 4 + 2] = y; out_place[k * 4 + 3] = rot;

        /* Update target mask (first matching free span, exactly as in Python) */
        Page *pg = &ctx->pages[n];
        const int base = rot_col_off[k * 4 + rot];
        for (int col = 0; col < w; col++) {
            if (x + col >= tex_w) return -2 - k;
            Col *tc = &pg->cols[x + col];
            for (int s = col_span_off[base + col]; s < col_span_off[base + col + 1]; s++) {
                const int *sp = spans + 3 * s;
                for (int i = 0; i < tc->len; i++) {
                    const int c0 = tc->d[3 * i], c1 = tc->d[3 * i + 1], c2 = tc->d[3 * i + 2];
                    if (sp[2] <= c2 && y + sp[1] <= c1) {
                        col_pop(tc, i);
                        if (y + sp[1] < c1)
                            if (col_insert(tc, i, y + sp[1], c1, c1 - (y + sp[1]) + 1)) return -1000000;
                        if (c0 < y + sp[0])
                            if (col_insert(tc, i, c0, y + sp[0], y + sp[0] - c0 + 1)) return -1000000;
                        break;
                    }
                }
            }
        }
    }
    return -1;
}
