// Custom CUDA kernels for Ultragrametry.
//
//  * ug_desc_top2   - rootSIFT descriptor matching (tiled distance matrix
//                     followed by a warp top-2 reduction per query)
//  * ug_ncc_planes  - plane-sweep ZNCC cost volume for dense MVS
//  * ug_ncc_maps    - per-pixel ZNCC through projection maps
//  * ug_ncc_refine  - fused depth refinement (projects and matches every
//                     depth offset of one view/neighbour/pass in one call)
//  * ug_ortho_view  - ortho pixel projection, visibility, weighting and colour
//
// The file is compiled at run time by ug/gpu.py with nvcc and loaded with
// ctypes, so the pipeline needs no CUDA python package.  Every launcher takes
// host pointers, manages its own device memory and returns a cudaError code.

#include <cuda_runtime.h>
#include <math_constants.h>

#define CHECK(expr) do { cudaError_t e = (expr); if (e != cudaSuccess) return (int)e; } while (0)

// ---------------------------------------------------------------------------
// Descriptor matching - part 1: tiled squared L2 distance matrix
// ---------------------------------------------------------------------------

#define TD 16  // tile edge

__global__ void dist_kernel(const float *__restrict__ A, int na,
                            const float *__restrict__ B, int nb, int d,
                            float *__restrict__ D) {
    __shared__ float sa[TD][TD + 1];
    __shared__ float sb[TD][TD + 1];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int row = blockIdx.y * TD + ty;   // query
    const int col = blockIdx.x * TD + tx;   // training
    float acc = 0.0f;
    for (int k0 = 0; k0 < d; k0 += TD) {
        const int ka = k0 + tx;
        // both reads are coalesced along the descriptor dimension; the
        // training tile is stored transposed so the inner loop can read
        // sb[col][k]
        const int bcol = blockIdx.x * TD + ty;
        sa[ty][tx] = (row < na && ka < d) ? A[(size_t)row * d + ka] : 0.0f;
        sb[ty][tx] = (bcol < nb && ka < d) ? B[(size_t)bcol * d + ka] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < TD; ++k) {
            const float t = sa[ty][k] - sb[tx][k];
            acc += t * t;
        }
        __syncthreads();
    }
    if (row < na && col < nb) D[(size_t)row * nb + col] = acc;
}

// part 2: best two per row (warp per row)
__global__ void row_top2_kernel(const float *__restrict__ D, int na, int nb,
                                int *__restrict__ idx1, int *__restrict__ idx2,
                                float *__restrict__ dist1, float *__restrict__ dist2) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp >= na) return;
    const float *row = D + (size_t)warp * nb;
    float m1 = CUDART_INF_F, m2 = CUDART_INF_F;
    int i1 = -1, i2 = -1;
    for (int c = lane; c < nb; c += 32) {
        const float v = row[c];
        if (v < m1) { m2 = m1; i2 = i1; m1 = v; i1 = c; }
        else if (v < m2) { m2 = v; i2 = c; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float o1 = __shfl_down_sync(0xffffffffu, m1, off);
        const float o2 = __shfl_down_sync(0xffffffffu, m2, off);
        const int oi1 = __shfl_down_sync(0xffffffffu, i1, off);
        const int oi2 = __shfl_down_sync(0xffffffffu, i2, off);
        if (o1 < m1) { m2 = m1; i2 = i1; m1 = o1; i1 = oi1; }
        else if (o1 < m2) { m2 = o1; i2 = oi1; }
        if (o2 < m2) { m2 = o2; i2 = oi2; }
    }
    if (lane == 0) { idx1[warp] = i1; idx2[warp] = i2; dist1[warp] = m1; dist2[warp] = m2; }
}

// ---------------------------------------------------------------------------
// Plane-sweep ZNCC
// ---------------------------------------------------------------------------
// Every thread owns one reference pixel and loops over the planes.  The
// window is sampled at the centre of the plane homography plus its local
// affine derivative, which is exact to well below a pixel for a 7x7 window
// and avoids a perspective divide per sample.

__device__ __forceinline__ float sample_bilinear_zero(const float *img, int W, int H,
                                                      float u, float v) {
    if (u < 0.0f || u > (float)(W - 1) || v < 0.0f || v > (float)(H - 1)) return 0.0f;
    const int x0 = (int)u, y0 = (int)v;
    const int x1 = x0 < W - 1 ? x0 + 1 : x0;
    const int y1 = y0 < H - 1 ? y0 + 1 : y0;
    const float fx = u - (float)x0, fy = v - (float)y0;
    const float v00 = img[y0 * W + x0], v10 = img[y0 * W + x1];
    const float v01 = img[y1 * W + x0], v11 = img[y1 * W + x1];
    return (1.0f - fy) * ((1.0f - fx) * v00 + fx * v10) +
           fy * ((1.0f - fx) * v01 + fx * v11);
}

__device__ __forceinline__ int reflect101(int i, int n) {
    if (n <= 1) return 0;
    if (i < 0) i = -i - 1;
    if (i >= n) i = 2 * n - i - 1;
    if (i < 0) i = 0;
    if (i >= n) i = n - 1;
    return i;
}

__global__ void ncc_planes_kernel(const float *__restrict__ ref,
                                  const float *__restrict__ nb,
                                  const float *__restrict__ meanc,
                                  const float *__restrict__ varc,
                                  int W, int H, int win,
                                  const float *__restrict__ Hs,
                                  int nplanes,
                                  float *__restrict__ cost,
                                  unsigned char *__restrict__ good) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    const int rr = win >> 1;
    const int n = win * win;
    const float inv_n = 1.0f / (float)n;
    const float mr = meanc[y * W + x];
    const float vr = varc[y * W + x];
    const float fx = (float)x, fy = (float)y;

    for (int p = 0; p < nplanes; ++p) {
        const float *Hm = Hs + 9 * p;
        const float h0 = Hm[0], h1 = Hm[1], h2 = Hm[2];
        const float h3 = Hm[3], h4 = Hm[4], h5 = Hm[5];
        const float h6 = Hm[6], h7 = Hm[7], h8 = Hm[8];

        const float wc = h6 * fx + h7 * fy + h8;
        const float uc = (h0 * fx + h1 * fy + h2) / wc;
        const float vc = (h3 * fx + h4 * fy + h5) / wc;
        const bool inside = (wc > 1e-12f) && (uc >= 0.0f) && (uc <= (float)(W - 1)) &&
                            (vc >= 0.0f) && (vc <= (float)(H - 1));

        // derivative of the projective map at the pixel centre
        const float iw2 = 1.0f / (wc * wc);
        const float dudx = (h0 * wc - (h0 * fx + h1 * fy + h2) * h6) * iw2;
        const float dudy = (h1 * wc - (h0 * fx + h1 * fy + h2) * h7) * iw2;
        const float dvdx = (h3 * wc - (h3 * fx + h4 * fy + h5) * h6) * iw2;
        const float dvdy = (h4 * wc - (h3 * fx + h4 * fy + h5) * h7) * iw2;

        float s = 0.0f, s2 = 0.0f, srb = 0.0f;
        for (int dy = -rr; dy <= rr; ++dy) {
            const int ry = reflect101(y + dy, H);
            const float fdvy = (float)dy;
            for (int dx = -rr; dx <= rr; ++dx) {
                const float fdx = (float)dx;
                const float u = uc + dudx * fdx + dudy * fdvy;
                const float v = vc + dvdx * fdx + dvdy * fdvy;
                const float b = sample_bilinear_zero(nb, W, H, u, v);
                const float r = ref[ry * W + reflect101(x + dx, W)];
                s += b;
                s2 += b * b;
                srb += r * b;
            }
        }
        const float mb = s * inv_n;
        const float vb = s2 * inv_n - mb * mb;
        const float cov = srb * inv_n - mr * mb;
        const bool ok = inside && (vb > 2e-6f) && (vr > 2e-6f);
        float c = 1.0f;
        if (ok) {
            const float ncc = cov / sqrtf(fmaxf(vr * vb, 1e-12f));
            c = 1.0f - ncc;
        }
        const size_t at = (size_t)p * H * W + (size_t)y * W + x;
        cost[at] = c;
        good[at] = ok ? (unsigned char)1 : (unsigned char)0;
    }
}

// ---------------------------------------------------------------------------
// Per-pixel NCC through projection maps (MVS refinement)
// ---------------------------------------------------------------------------
// Same statistic as ncc_planes_kernel, but the neighbour is located by a
// per-pixel map (mapx, mapy) computed on the host from the camera model, so
// each pixel can sit at its own depth.  NaN marks a pixel without a valid
// projection.

__device__ __forceinline__ float san(float v, float fallback) {
    return (v == v) ? v : fallback;
}

__global__ void ncc_maps_kernel(const float *__restrict__ ref,
                                const float *__restrict__ nb,
                                const float *__restrict__ meanc,
                                const float *__restrict__ varc,
                                int W, int H, int win,
                                const float *__restrict__ mapx,
                                const float *__restrict__ mapy,
                                float *__restrict__ cost,
                                unsigned char *__restrict__ good) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    const int rr = win >> 1;
    const int n = (2 * rr + 1) * (2 * rr + 1);
    const float inv_n = 1.0f / (float)n;
    const size_t at = (size_t)y * W + x;
    const float mx = mapx[at], my = mapy[at];
    if (!(mx == mx) || !(my == my)) {
        cost[at] = 1.0f;
        good[at] = 0;
        return;
    }
    const int xl = x > 0 ? x - 1 : x, xr = x < W - 1 ? x + 1 : x;
    const int yu = y > 0 ? y - 1 : y, yd = y < H - 1 ? y + 1 : y;
    const float dudx = 0.5f * (san(mapx[y * W + xr], mx) - san(mapx[y * W + xl], mx));
    const float dvdx = 0.5f * (san(mapy[y * W + xr], my) - san(mapy[y * W + xl], my));
    const float dudy = 0.5f * (san(mapx[yd * W + x], mx) - san(mapx[yu * W + x], mx));
    const float dvdy = 0.5f * (san(mapy[yd * W + x], my) - san(mapy[yu * W + x], my));

    const float mr = meanc[at];
    const float vr = varc[at];
    const bool inside = (mx >= 0.0f) && (mx <= (float)(W - 1)) &&
                        (my >= 0.0f) && (my <= (float)(H - 1));

    float s = 0.0f, s2 = 0.0f, srb = 0.0f;
    for (int dy = -rr; dy <= rr; ++dy) {
        const int ry = reflect101(y + dy, H);
        const float fdvy = (float)dy;
        for (int dx = -rr; dx <= rr; ++dx) {
            const float fdx = (float)dx;
            const float u = mx + dudx * fdx + dudy * fdvy;
            const float v = my + dvdx * fdx + dvdy * fdvy;
            const float b = sample_bilinear_zero(nb, W, H, u, v);
            const float r = ref[ry * W + reflect101(x + dx, W)];
            s += b;
            s2 += b * b;
            srb += r * b;
        }
    }
    const float mb = s * inv_n;
    const float vb = s2 * inv_n - mb * mb;
    const float cov = srb * inv_n - mr * mb;
    const bool ok = inside && (vb > 2e-6f) && (vr > 2e-6f);
    float c = 1.0f;
    if (ok) {
        const float ncc = cov / sqrtf(fmaxf(vr * vb, 1e-12f));
        c = 1.0f - ncc;
    }
    cost[at] = c;
    good[at] = ok ? (unsigned char)1 : (unsigned char)0;
}

// ---------------------------------------------------------------------------
// Fused MVS refinement: project every depth candidate inside the kernel
// ---------------------------------------------------------------------------
// One call covers all depth offsets of one (view, neighbour, refinement pass).
// The projection maps used by ncc_maps are computed here from the per-pixel
// rays and the camera pair, so the host does not project millions of points
// and does not copy a map array per offset.

__device__ __forceinline__ bool ug_project_pixel(const float *__restrict__ rays,
                                                 const float *__restrict__ Ra,
                                                 const float *__restrict__ ta,
                                                 const float *__restrict__ Rb,
                                                 const float *__restrict__ tb,
                                                 int W, int px, int py, float qq,
                                                 float f, float cx, float cy, float k1,
                                                 float &u, float &v) {
    const size_t a = (size_t)py * W + px;
    const float Z = 1.0f / qq;
    const float xc = rays[3 * a] * Z - ta[0];
    const float yc = rays[3 * a + 1] * Z - ta[1];
    const float zc = rays[3 * a + 2] * Z - ta[2];
    // world point: Xw = Ra^T (Xc - ta)
    const float X = Ra[0] * xc + Ra[3] * yc + Ra[6] * zc;
    const float Y = Ra[1] * xc + Ra[4] * yc + Ra[7] * zc;
    const float Zc = Ra[2] * xc + Ra[5] * yc + Ra[8] * zc;
    const float xb = Rb[0] * X + Rb[1] * Y + Rb[2] * Zc + tb[0];
    const float yb = Rb[3] * X + Rb[4] * Y + Rb[5] * Zc + tb[1];
    const float zb = Rb[6] * X + Rb[7] * Y + Rb[8] * Zc + tb[2];
    if (zb <= 1e-9f) return false;
    const float xn = xb / zb, yn = yb / zb;
    const float r2 = xn * xn + yn * yn;
    const float s = 1.0f + k1 * r2;
    u = f * xn * s + cx;
    v = f * yn * s + cy;
    return true;
}

__global__ void ncc_refine_kernel(const float *__restrict__ ref,
                                  const float *__restrict__ nb,
                                  const float *__restrict__ meanc,
                                  const float *__restrict__ varc,
                                  int W, int H, int win,
                                  const float *__restrict__ rays,
                                  const float *__restrict__ q,
                                  float qlo, float qhi, float step, int noff,
                                  const float *__restrict__ Ra,
                                  const float *__restrict__ ta,
                                  const float *__restrict__ Rb,
                                  const float *__restrict__ tb,
                                  float f, float cx, float cy, float k1,
                                  float *__restrict__ cost,
                                  unsigned char *__restrict__ good) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const size_t at = (size_t)y * W + x;
    const float q0 = q[at];
    const float mr = meanc[at], vr = varc[at];
    const int rr = win >> 1;
    const int nw = win * win;
    const float inv_n = 1.0f / (float)nw;
    const int half = noff >> 1;
    const int xl = x > 0 ? x - 1 : x, xr = x < W - 1 ? x + 1 : x;
    const int yu = y > 0 ? y - 1 : y, yd = y < H - 1 ? y + 1 : y;

    for (int p = 0; p < noff; ++p) {
        const float qq = fminf(fmaxf(q0 + (float)(p - half) * step,
                                     qlo * 0.8f), qhi * 1.25f);
        float u, v;
        const size_t out = ((size_t)p * H + y) * W + x;
        bool ok = ug_project_pixel(rays, Ra, ta, Rb, tb, W, x, y, qq,
                                   f, cx, cy, k1, u, v);
        ok = ok && u >= 0.0f && u <= (float)(W - 1) &&
             v >= 0.0f && v <= (float)(H - 1);
        if (!ok) {
            cost[out] = 1.0f;
            good[out] = 0;
            continue;
        }
        float ux1, vx1, ux2, vx2, uy1, vy1, uy2, vy2;
        bool okx1 = ug_project_pixel(rays, Ra, ta, Rb, tb, W, xr, y, qq,
                                     f, cx, cy, k1, ux1, vx1);
        okx1 = okx1 && ux1 >= 0.0f && ux1 <= (float)(W - 1) &&
               vx1 >= 0.0f && vx1 <= (float)(H - 1);
        bool okx2 = ug_project_pixel(rays, Ra, ta, Rb, tb, W, xl, y, qq,
                                     f, cx, cy, k1, ux2, vx2);
        okx2 = okx2 && ux2 >= 0.0f && ux2 <= (float)(W - 1) &&
               vx2 >= 0.0f && vx2 <= (float)(H - 1);
        bool oky1 = ug_project_pixel(rays, Ra, ta, Rb, tb, W, x, yd, qq,
                                     f, cx, cy, k1, uy1, vy1);
        oky1 = oky1 && uy1 >= 0.0f && uy1 <= (float)(W - 1) &&
               vy1 >= 0.0f && vy1 <= (float)(H - 1);
        bool oky2 = ug_project_pixel(rays, Ra, ta, Rb, tb, W, x, yu, qq,
                                     f, cx, cy, k1, uy2, vy2);
        oky2 = oky2 && uy2 >= 0.0f && uy2 <= (float)(W - 1) &&
               vy2 >= 0.0f && vy2 <= (float)(H - 1);
        const float dudx = 0.5f * (san(okx1 ? ux1 : u, u) - san(okx2 ? ux2 : u, u));
        const float dvdx = 0.5f * (san(okx1 ? vx1 : v, v) - san(okx2 ? vx2 : v, v));
        const float dudy = 0.5f * (san(oky1 ? uy1 : u, u) - san(oky2 ? uy2 : u, u));
        const float dvdy = 0.5f * (san(oky1 ? vy1 : v, v) - san(oky2 ? vy2 : v, v));

        float s = 0.0f, s2 = 0.0f, srb = 0.0f;
        for (int dy = -rr; dy <= rr; ++dy) {
            const int ry = reflect101(y + dy, H);
            const float fdvy = (float)dy;
            for (int dx = -rr; dx <= rr; ++dx) {
                const float fdx = (float)dx;
                const float uu = u + dudx * fdx + dudy * fdvy;
                const float vv = v + dvdx * fdx + dvdy * fdvy;
                const float b = sample_bilinear_zero(nb, W, H, uu, vv);
                const float r = ref[ry * W + reflect101(x + dx, W)];
                s += b;
                s2 += b * b;
                srb += r * b;
            }
        }
        const float mb = s * inv_n;
        const float vb = s2 * inv_n - mb * mb;
        const float cov = srb * inv_n - mr * mb;
        const bool good_px = (vb > 2e-6f) && (vr > 2e-6f);
        float c = 1.0f;
        if (good_px) c = 1.0f - cov / sqrtf(fmaxf(vr * vb, 1e-12f));
        cost[out] = c;
        good[out] = good_px ? (unsigned char)1 : (unsigned char)0;
    }
}

// ---------------------------------------------------------------------------
// Orthophoto: project one view onto the ground grid
// ---------------------------------------------------------------------------
// Every thread owns one orthophoto pixel.  It projects the DSM point into the
// camera, tests visibility against the view's depth map, weights the view by
// incidence angle, range and border distance, and returns the colour sample.
// The host only accumulates the best view and the weighted mean.

__global__ void ortho_view_kernel(const float *__restrict__ world,
                                  const float *__restrict__ normal,
                                  const unsigned char *__restrict__ img,
                                  const float *__restrict__ depth,
                                  int W, int H, int Ww, int Hw,
                                  const float *__restrict__ R,
                                  const float *__restrict__ t,
                                  float f, float cx, float cy, float k1,
                                  const float *__restrict__ C, float feather,
                                  float *__restrict__ wgt,
                                  unsigned char *__restrict__ col) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const size_t idx = (size_t)y * W + x;
    const float Px = world[3 * idx], Py = world[3 * idx + 1], Pz = world[3 * idx + 2];
    wgt[idx] = 0.0f;
    col[3 * idx] = 0; col[3 * idx + 1] = 0; col[3 * idx + 2] = 0;

    const float xc = R[0] * Px + R[1] * Py + R[2] * Pz + t[0];
    const float yc = R[3] * Px + R[4] * Py + R[5] * Pz + t[1];
    const float zc = R[6] * Px + R[7] * Py + R[8] * Pz + t[2];
    if (zc <= 1e-9f) return;
    const float xn = xc / zc, yn = yc / zc;
    const float r2 = xn * xn + yn * yn;
    const float u = f * xn * (1.0f + k1 * r2) + cx;
    const float v = f * yn * (1.0f + k1 * r2) + cy;
    if (!(u > 1.0f && u < (float)(Ww - 2) && v > 1.0f && v < (float)(Hw - 2)))
        return;

    const int du = min(max((int)(u + 0.5f), 0), Ww - 1);
    const int dv = min(max((int)(v + 0.5f), 0), Hw - 1);
    const float q = depth[(size_t)dv * Ww + du];
    if (q <= 0.0f) return;
    const float zobs = 1.0f / q;
    if (fabsf(zc - zobs) / zobs >= 0.08f) return;

    float vx = Px - C[0], vy = Py - C[1], vz = Pz - C[2];
    const float dist = sqrtf(vx * vx + vy * vy + vz * vz);
    if (dist <= 1e-9f) return;
    vx /= dist; vy /= dist; vz /= dist;
    const float cosang = fabsf(normal[3 * idx] * vx + normal[3 * idx + 1] * vy +
                              normal[3 * idx + 2] * vz);
    if (cosang <= 0.25f) return;
    const float border = fminf(fminf(u, v), fminf((float)(Ww - 1) - u, (float)(Hw - 1) - v));
    const float feath = fminf(fmaxf(border / fmaxf(feather, 1.0f), 0.0f), 1.0f);
    wgt[idx] = cosang * cosang * feath / fmaxf(dist, 1e-6f);

    const int x0 = (int)u, y0 = (int)v;
    const int x1 = x0 < Ww - 1 ? x0 + 1 : x0;
    const int y1 = y0 < Hw - 1 ? y0 + 1 : y0;
    const float fx = u - (float)x0, fy = v - (float)y0;
    for (int c = 0; c < 3; ++c) {
        const float p00 = img[((size_t)y0 * Ww + x0) * 3 + c];
        const float p10 = img[((size_t)y0 * Ww + x1) * 3 + c];
        const float p01 = img[((size_t)y1 * Ww + x0) * 3 + c];
        const float p11 = img[((size_t)y1 * Ww + x1) * 3 + c];
        const float val = (1.0f - fy) * ((1.0f - fx) * p00 + fx * p10) +
                          fy * ((1.0f - fx) * p01 + fx * p11);
        col[3 * idx + c] = (unsigned char)fminf(fmaxf(val + 0.5f, 0.0f), 255.0f);
    }
}

static float *o_world = NULL, *o_normal = NULL, *o_depth = NULL;
static float *o_w = NULL, *o_par = NULL;
static unsigned char *o_img = NULL, *o_col = NULL;
static size_t o_npix = 0, o_nimg = 0;

static float *r_ref = NULL, *r_nb = NULL, *r_mean = NULL, *r_var = NULL;
static float *r_rays = NULL, *r_q = NULL, *r_cost = NULL, *r_par = NULL;
static unsigned char *r_good = NULL;
static size_t r_npix = 0, r_ncap = 0;

// ---------------------------------------------------------------------------
// Host launchers (C linkage for ctypes)
// ---------------------------------------------------------------------------

extern "C" int ug_desc_top2(const float *A, int na, const float *B, int nb, int d,
                            int *idx1, int *idx2, float *dist1, float *dist2) {
    if (na <= 0 || nb <= 0 || d <= 0) return 0;
    float *dA = NULL, *dB = NULL, *dD = NULL, *dd1 = NULL, *dd2 = NULL;
    int *di1 = NULL, *di2 = NULL;
    cudaError_t err = cudaSuccess;
    CHECK(cudaMalloc(&dA, (size_t)na * d * sizeof(float)));
    CHECK(cudaMalloc(&dB, (size_t)nb * d * sizeof(float)));
    CHECK(cudaMalloc(&dD, (size_t)na * nb * sizeof(float)));
    CHECK(cudaMalloc(&dd1, (size_t)na * sizeof(float)));
    CHECK(cudaMalloc(&dd2, (size_t)na * sizeof(float)));
    CHECK(cudaMalloc(&di1, (size_t)na * sizeof(int)));
    CHECK(cudaMalloc(&di2, (size_t)na * sizeof(int)));
    if ((err = cudaMemcpy(dA, A, (size_t)na * d * sizeof(float), cudaMemcpyHostToDevice)) != cudaSuccess) goto done;
    if ((err = cudaMemcpy(dB, B, (size_t)nb * d * sizeof(float), cudaMemcpyHostToDevice)) != cudaSuccess) goto done;
    {
        dim3 block(TD, TD);
        dim3 grid((nb + TD - 1) / TD, (na + TD - 1) / TD);
        dist_kernel<<<grid, block>>>(dA, na, dB, nb, d, dD);
        if ((err = cudaGetLastError()) != cudaSuccess) goto done;
        const int warps = 8;
        row_top2_kernel<<<dim3((na + warps - 1) / warps), warps * 32>>>(dD, na, nb, di1, di2, dd1, dd2);
        if ((err = cudaGetLastError()) != cudaSuccess) goto done;
        if ((err = cudaDeviceSynchronize()) != cudaSuccess) goto done;
    }
    if ((err = cudaMemcpy(idx1, di1, (size_t)na * sizeof(int), cudaMemcpyDeviceToHost)) != cudaSuccess) goto done;
    if ((err = cudaMemcpy(idx2, di2, (size_t)na * sizeof(int), cudaMemcpyDeviceToHost)) != cudaSuccess) goto done;
    if ((err = cudaMemcpy(dist1, dd1, (size_t)na * sizeof(float), cudaMemcpyDeviceToHost)) != cudaSuccess) goto done;
    err = cudaMemcpy(dist2, dd2, (size_t)na * sizeof(float), cudaMemcpyDeviceToHost);
done:
    cudaFree(dA); cudaFree(dB); cudaFree(dD);
    cudaFree(di1); cudaFree(di2); cudaFree(dd1); cudaFree(dd2);
    return (int)err;
}

// The dense stage calls this kernel about a hundred times per reconstruction;
// the buffers are kept on the device so only the data moves.
static float *g_ref = NULL, *g_nb = NULL, *g_mean = NULL, *g_var = NULL;
static float *g_cost = NULL, *g_hs = NULL;
static unsigned char *g_good = NULL;
static size_t g_npix = 0, g_nplanes = 0;

extern "C" int ug_ncc_planes(const float *ref, const float *nb,
                             const float *meanc, const float *varc,
                             int W, int H, int win,
                             const float *Hs, int nplanes,
                             float *cost, unsigned char *good) {
    if (W <= 0 || H <= 0 || nplanes <= 0 || win < 1) return 0;
    cudaError_t err = cudaSuccess;
    const size_t npix = (size_t)W * H;
    if (npix > g_npix || (size_t)nplanes > g_nplanes) {
        const size_t cap_pix = npix > g_npix ? npix : g_npix;
        const size_t cap_pl = (size_t)nplanes > g_nplanes ? (size_t)nplanes : g_nplanes;
        cudaFree(g_ref); cudaFree(g_nb); cudaFree(g_mean); cudaFree(g_var);
        cudaFree(g_cost); cudaFree(g_good); cudaFree(g_hs);
        g_ref = g_nb = g_mean = g_var = g_cost = g_hs = NULL;
        g_good = NULL;
        g_npix = 0;
        g_nplanes = 0;
        CHECK(cudaMalloc(&g_ref, cap_pix * sizeof(float)));
        CHECK(cudaMalloc(&g_nb, cap_pix * sizeof(float)));
        CHECK(cudaMalloc(&g_mean, cap_pix * sizeof(float)));
        CHECK(cudaMalloc(&g_var, cap_pix * sizeof(float)));
        CHECK(cudaMalloc(&g_cost, cap_pix * cap_pl * sizeof(float)));
        CHECK(cudaMalloc(&g_good, cap_pix * cap_pl));
        CHECK(cudaMalloc(&g_hs, cap_pl * 9 * sizeof(float)));
        g_npix = cap_pix;
        g_nplanes = cap_pl;
    }
    if ((err = cudaMemcpy(g_ref, ref, npix * sizeof(float), cudaMemcpyHostToDevice)) != cudaSuccess) return (int)err;
    if ((err = cudaMemcpy(g_nb, nb, npix * sizeof(float), cudaMemcpyHostToDevice)) != cudaSuccess) return (int)err;
    if ((err = cudaMemcpy(g_mean, meanc, npix * sizeof(float), cudaMemcpyHostToDevice)) != cudaSuccess) return (int)err;
    if ((err = cudaMemcpy(g_var, varc, npix * sizeof(float), cudaMemcpyHostToDevice)) != cudaSuccess) return (int)err;
    if ((err = cudaMemcpy(g_hs, Hs, (size_t)nplanes * 9 * sizeof(float), cudaMemcpyHostToDevice)) != cudaSuccess) return (int)err;
    {
        dim3 block(16, 16);
        dim3 grid((W + 15) / 16, (H + 15) / 16);
        ncc_planes_kernel<<<grid, block>>>(g_ref, g_nb, g_mean, g_var, W, H, win,
                                           g_hs, nplanes, g_cost, g_good);
        if ((err = cudaGetLastError()) != cudaSuccess) return (int)err;
        if ((err = cudaDeviceSynchronize()) != cudaSuccess) return (int)err;
    }
    if ((err = cudaMemcpy(cost, g_cost, npix * nplanes * sizeof(float),
                          cudaMemcpyDeviceToHost)) != cudaSuccess) return (int)err;
    return (int)cudaMemcpy(good, g_good, npix * nplanes, cudaMemcpyDeviceToHost);
}

static float *m_ref = NULL, *m_nb = NULL, *m_mean = NULL, *m_var = NULL;
static float *m_x = NULL, *m_y = NULL, *m_cost = NULL;
static unsigned char *m_good = NULL;
static size_t m_npix = 0;

extern "C" int ug_ncc_maps(const float *ref, const float *nb,
                          const float *meanc, const float *varc,
                          int W, int H, int win,
                          const float *mapx, const float *mapy,
                          float *cost, unsigned char *good) {
    if (W <= 0 || H <= 0 || win < 3) return -1;
    cudaError_t err = cudaSuccess;
    const size_t npix = (size_t)W * H;
    if (npix > m_npix) {
        cudaFree(m_ref); cudaFree(m_nb); cudaFree(m_mean); cudaFree(m_var);
        cudaFree(m_x); cudaFree(m_y); cudaFree(m_cost); cudaFree(m_good);
        m_ref = m_nb = m_mean = m_var = m_x = m_y = m_cost = NULL;
        m_good = NULL;
        CHECK(cudaMalloc(&m_ref, npix * sizeof(float)));
        CHECK(cudaMalloc(&m_nb, npix * sizeof(float)));
        CHECK(cudaMalloc(&m_mean, npix * sizeof(float)));
        CHECK(cudaMalloc(&m_var, npix * sizeof(float)));
        CHECK(cudaMalloc(&m_x, npix * sizeof(float)));
        CHECK(cudaMalloc(&m_y, npix * sizeof(float)));
        CHECK(cudaMalloc(&m_cost, npix * sizeof(float)));
        CHECK(cudaMalloc(&m_good, npix));
        m_npix = npix;
    }
    if ((err = cudaMemcpy(m_ref, ref, npix * sizeof(float), cudaMemcpyHostToDevice)) != cudaSuccess) return (int)err;
    if ((err = cudaMemcpy(m_nb, nb, npix * sizeof(float), cudaMemcpyHostToDevice)) != cudaSuccess) return (int)err;
    if ((err = cudaMemcpy(m_mean, meanc, npix * sizeof(float), cudaMemcpyHostToDevice)) != cudaSuccess) return (int)err;
    if ((err = cudaMemcpy(m_var, varc, npix * sizeof(float), cudaMemcpyHostToDevice)) != cudaSuccess) return (int)err;
    if ((err = cudaMemcpy(m_x, mapx, npix * sizeof(float), cudaMemcpyHostToDevice)) != cudaSuccess) return (int)err;
    if ((err = cudaMemcpy(m_y, mapy, npix * sizeof(float), cudaMemcpyHostToDevice)) != cudaSuccess) return (int)err;
    {
        dim3 block(16, 16);
        dim3 grid((W + 15) / 16, (H + 15) / 16);
        ncc_maps_kernel<<<grid, block>>>(m_ref, m_nb, m_mean, m_var, W, H, win,
                                         m_x, m_y, m_cost, m_good);
        if ((err = cudaGetLastError()) != cudaSuccess) return (int)err;
        if ((err = cudaDeviceSynchronize()) != cudaSuccess) return (int)err;
    }
    if ((err = cudaMemcpy(cost, m_cost, npix * sizeof(float), cudaMemcpyDeviceToHost)) != cudaSuccess) return (int)err;
    return (int)cudaMemcpy(good, m_good, npix, cudaMemcpyDeviceToHost);
}

extern "C" int ug_ncc_refine(const float *ref, const float *nb,
                              const float *meanc, const float *varc,
                              int W, int H, int win,
                              const float *rays, const float *q,
                              float qlo, float qhi, float step, int noff,
                              const float *Ra, const float *ta,
                              const float *Rb, const float *tb,
                              float f, float cx, float cy, float k1,
                              float *cost, unsigned char *good) {
    if (W <= 0 || H <= 0 || win < 3 || noff < 1 || noff > 31) return -1;
    cudaError_t err = cudaSuccess;
    const size_t npix = (size_t)W * H;
    const size_t need = npix * (size_t)noff;
    if (need > r_ncap) {
        cudaFree(r_cost); cudaFree(r_good);
        r_cost = NULL; r_good = NULL;
        CHECK(cudaMalloc(&r_cost, need * sizeof(float)));
        CHECK(cudaMalloc(&r_good, need));
        r_ncap = need;
    }
    if (r_par == NULL) CHECK(cudaMalloc(&r_par, 24 * sizeof(float)));
    if (npix > r_npix) {
        cudaFree(r_ref); cudaFree(r_nb); cudaFree(r_mean); cudaFree(r_var);
        cudaFree(r_rays); cudaFree(r_q);
        r_ref = r_nb = r_mean = r_var = r_rays = r_q = NULL;
        CHECK(cudaMalloc(&r_ref, npix * sizeof(float)));
        CHECK(cudaMalloc(&r_nb, npix * sizeof(float)));
        CHECK(cudaMalloc(&r_mean, npix * sizeof(float)));
        CHECK(cudaMalloc(&r_var, npix * sizeof(float)));
        CHECK(cudaMalloc(&r_rays, npix * 3 * sizeof(float)));
        CHECK(cudaMalloc(&r_q, npix * sizeof(float)));
        r_npix = npix;
    }
    if ((err = cudaMemcpy(r_ref, ref, npix * sizeof(float), cudaMemcpyHostToDevice)) != cudaSuccess) return (int)err;
    if ((err = cudaMemcpy(r_nb, nb, npix * sizeof(float), cudaMemcpyHostToDevice)) != cudaSuccess) return (int)err;
    if ((err = cudaMemcpy(r_mean, meanc, npix * sizeof(float), cudaMemcpyHostToDevice)) != cudaSuccess) return (int)err;
    if ((err = cudaMemcpy(r_var, varc, npix * sizeof(float), cudaMemcpyHostToDevice)) != cudaSuccess) return (int)err;
    if ((err = cudaMemcpy(r_rays, rays, npix * 3 * sizeof(float), cudaMemcpyHostToDevice)) != cudaSuccess) return (int)err;
    if ((err = cudaMemcpy(r_q, q, npix * sizeof(float), cudaMemcpyHostToDevice)) != cudaSuccess) return (int)err;
    if ((err = cudaMemcpy(r_par, Ra, 9 * sizeof(float), cudaMemcpyHostToDevice)) != cudaSuccess) return (int)err;
    if ((err = cudaMemcpy(r_par + 9, ta, 3 * sizeof(float), cudaMemcpyHostToDevice)) != cudaSuccess) return (int)err;
    if ((err = cudaMemcpy(r_par + 12, Rb, 9 * sizeof(float), cudaMemcpyHostToDevice)) != cudaSuccess) return (int)err;
    if ((err = cudaMemcpy(r_par + 21, tb, 3 * sizeof(float), cudaMemcpyHostToDevice)) != cudaSuccess) return (int)err;
    {
        dim3 block(16, 16);
        dim3 grid((W + 15) / 16, (H + 15) / 16);
        ncc_refine_kernel<<<grid, block>>>(r_ref, r_nb, r_mean, r_var, W, H, win,
                                           r_rays, r_q, qlo, qhi, step, noff,
                                           r_par, r_par + 9, r_par + 12, r_par + 21,
                                           f, cx, cy, k1, r_cost, r_good);
        if ((err = cudaGetLastError()) != cudaSuccess) return (int)err;
        if ((err = cudaDeviceSynchronize()) != cudaSuccess) return (int)err;
    }
    if ((err = cudaMemcpy(cost, r_cost, need * sizeof(float), cudaMemcpyDeviceToHost)) != cudaSuccess) return (int)err;
    return (int)cudaMemcpy(good, r_good, need, cudaMemcpyDeviceToHost);
}

extern "C" int ug_ortho_view(const float *world, const float *normal,
                              const unsigned char *img, const float *depth,
                              int W, int H, int Ww, int Hw,
                              const float *R, const float *t,
                              float f, float cx, float cy, float k1,
                              const float *C, float feather,
                              float *wgt, unsigned char *col) {
    if (W <= 0 || H <= 0 || Ww <= 2 || Hw <= 2) return -1;
    cudaError_t err = cudaSuccess;
    const size_t npix = (size_t)W * H;
    const size_t nimg = (size_t)Ww * Hw;
    if (npix > o_npix) {
        cudaFree(o_world); cudaFree(o_normal); cudaFree(o_w); cudaFree(o_col);
        o_world = o_normal = o_w = NULL; o_col = NULL;
        CHECK(cudaMalloc(&o_world, npix * 3 * sizeof(float)));
        CHECK(cudaMalloc(&o_normal, npix * 3 * sizeof(float)));
        CHECK(cudaMalloc(&o_w, npix * sizeof(float)));
        CHECK(cudaMalloc(&o_col, npix * 3));
        o_npix = npix;
    }
    if (nimg > o_nimg) {
        cudaFree(o_img); cudaFree(o_depth);
        o_img = NULL; o_depth = NULL;
        CHECK(cudaMalloc(&o_img, nimg * 3));
        CHECK(cudaMalloc(&o_depth, nimg * sizeof(float)));
        o_nimg = nimg;
    }
    if (o_par == NULL) CHECK(cudaMalloc(&o_par, 15 * sizeof(float)));
    if ((err = cudaMemcpy(o_world, world, npix * 3 * sizeof(float), cudaMemcpyHostToDevice)) != cudaSuccess) return (int)err;
    if ((err = cudaMemcpy(o_normal, normal, npix * 3 * sizeof(float), cudaMemcpyHostToDevice)) != cudaSuccess) return (int)err;
    if ((err = cudaMemcpy(o_img, img, nimg * 3, cudaMemcpyHostToDevice)) != cudaSuccess) return (int)err;
    if ((err = cudaMemcpy(o_depth, depth, nimg * sizeof(float), cudaMemcpyHostToDevice)) != cudaSuccess) return (int)err;
    if ((err = cudaMemcpy(o_par, R, 9 * sizeof(float), cudaMemcpyHostToDevice)) != cudaSuccess) return (int)err;
    if ((err = cudaMemcpy(o_par + 9, t, 3 * sizeof(float), cudaMemcpyHostToDevice)) != cudaSuccess) return (int)err;
    if ((err = cudaMemcpy(o_par + 12, C, 3 * sizeof(float), cudaMemcpyHostToDevice)) != cudaSuccess) return (int)err;
    {
        dim3 block(16, 16);
        dim3 grid((W + 15) / 16, (H + 15) / 16);
        ortho_view_kernel<<<grid, block>>>(o_world, o_normal, o_img, o_depth,
                                           W, H, Ww, Hw, o_par, o_par + 9,
                                           f, cx, cy, k1, o_par + 12, feather,
                                           o_w, o_col);
        if ((err = cudaGetLastError()) != cudaSuccess) return (int)err;
        if ((err = cudaDeviceSynchronize()) != cudaSuccess) return (int)err;
    }
    if ((err = cudaMemcpy(wgt, o_w, npix * sizeof(float), cudaMemcpyDeviceToHost)) != cudaSuccess) return (int)err;
    return (int)cudaMemcpy(col, o_col, npix * 3, cudaMemcpyDeviceToHost);
}

extern "C" int ug_device_name(char *out, int n) {
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) { if (n > 0) out[0] = 0; return (int)err; }
    cudaDeviceProp prop;
    err = cudaGetDeviceProperties(&prop, dev);
    if (err != cudaSuccess) { if (n > 0) out[0] = 0; return (int)err; }
    int i = 0;
    for (; i < n - 1 && prop.name[i]; ++i) out[i] = prop.name[i];
    out[i] = 0;
    return 0;
}
