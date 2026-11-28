// A câmera e a profundidade da cena para os motion vectors do frame gen FSR 3 (DM_FSR3FG_CAMERA_MV=1). O Ocarina of Time não entrega vetores de movimento
// (não usa DLSS), então eles saem da reprojeção da profundidade: com a profundidade de cada pixel e as matrizes do quadro atual e do anterior, o ponto
// do mundo daquele pixel é levado à tela do quadro anterior (fsr3fg/src/camera_mv.comp). Só a câmera se move nessa conta (objetos que andam ficam com o
// fluxo óptico), mas é o movimento que mais pesa ao girar a câmera.
// A câmera: o bloco de constantes da cena, um uniform buffer de 13568 bytes ligado nos slots 9 e 0 (achado com DM_FSR3FG_UBO_SCAN=1, nvn_ubo_scan.c):
// f[0..11] a view 3x4, f[12..27] a view-projection 4x4, f[28..43] a projeção, f[44..55] a view inversa (todas em linhas). É lido da memória do jogo
// (o endereço de buffer do NVN é o ponteiro do host) no primeiro draw de cada alvo de profundidade que tem o bloco ligado.
// A profundidade: o alvo de profundidade com mais draws no quadro (a cena; as sombras e a interface têm menos)
#if defined(__ANDROID__)
#include "vka_fgcam.h"
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define CAM_UBO_SIZE 13568u
#define MAX_DEPTHS 16

typedef struct { uint64_t serial; vka_fgcam f; int has_cam; } entry;
static struct { pthread_mutex_t mu; entry e[MAX_DEPTHS]; int n; } C = {PTHREAD_MUTEX_INITIALIZER};

int vka_fgcam_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("DM_FSR3FG_CAMERA_MV"); on = e && !strcmp(e, "1"); }
    return on;
}

static int readable(const void *a, size_t n) {
    static long ps; if (!ps) ps = sysconf(_SC_PAGESIZE);
    for (uintptr_t pg = (uintptr_t)a & ~(uintptr_t)(ps - 1); pg < (uintptr_t)a + n; pg += (uintptr_t)ps) {
        unsigned char v; if (mincore((void *)pg, (size_t)ps, (void *)&v)) return 0;
    }
    return 1;
}

// O bloco da câmera ligado em algum estágio, slot 9 ou 0: lido e conferido (a projeção tem P32 = -1, P01 = 0 e P11 > 0)
static int camera_of(const vka_dstate *d, vka_fgcam *f) {
    static const int slots[] = {9, 0};
    for (int st = 0; st < VKA_NSTAGE; st++) for (int i = 0; i < 2; i++) {
        vka_range r = d->b.ubo[st][slots[i]];
        if (r.size != CAM_UBO_SIZE || !r.addr) continue;
        const float *m = (const float *)(uintptr_t)r.addr;
        if (!readable(m, 64 * sizeof(float))) continue;
        float p[16]; memcpy(p, m + 28, sizeof p);
        if (fabsf(p[14] + 1.0f) > 1e-3f || fabsf(p[1]) > 1e-3f || !(p[5] > 0.1f) || !(p[0] > 0.1f)) continue;
        memcpy(f->vp, m + 12, sizeof f->vp);
        memcpy(f->inv_view, m + 44, sizeof f->inv_view);
        f->proj[0] = p[0]; f->proj[1] = p[5]; f->proj[2] = p[10]; f->proj[3] = p[11]; f->proj[4] = p[14];
        return 1;
    }
    return 0;
}

void vka_fgcam_draw(const vka_dstate *d, const p_set_rt *rt, int has_rt) {
    if (!vka_fgcam_on() || !has_rt || !rt->depth) return;
    const tex_t *t = rt->depth;
    pthread_mutex_lock(&C.mu);
    int k = 0;
    for (; k < C.n; k++) if (C.e[k].serial == t->serial) break;
    if (k == C.n) {
        if (C.n == MAX_DEPTHS) { pthread_mutex_unlock(&C.mu); return; }
        C.n++; memset(&C.e[k], 0, sizeof C.e[k]); C.e[k].serial = t->serial; C.e[k].f.depth = *t;
    }
    C.e[k].f.draws++;
    if (!C.e[k].has_cam) C.e[k].has_cam = camera_of(d, &C.e[k].f);
    pthread_mutex_unlock(&C.mu);
}

int vka_fgcam_take(vka_fgcam *out) {
    if (!vka_fgcam_on()) return 0;
    pthread_mutex_lock(&C.mu);
    int best = -1;
    for (int k = 0; k < C.n; k++) if (best < 0 || C.e[k].f.draws > C.e[best].f.draws) best = k;
    int ok = best >= 0 && C.e[best].has_cam;
    if (ok) *out = C.e[best].f;
    static unsigned frames;   // a cada 300 quadros: o jogo inicializa o alvo de profundidade de novo todo quadro (o serial muda sempre)
    if (best >= 0 && ++frames % 300 == 1) {
        const nvn_texdesc *td = &C.e[best].f.depth.d;
        VLOG("fsr3 camera mv: depth serial %llu %ux%u format %d (%u draws of %d depth targets), camera %s", (unsigned long long)C.e[best].serial, td->width, td->height,
             td->format, C.e[best].f.draws, C.n, C.e[best].has_cam ? "found" : "missing");
    }
    C.n = 0;
    pthread_mutex_unlock(&C.mu);
    return ok;
}
#endif
