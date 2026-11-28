// DM_FSR3FG_UBO_SCAN=1 (diagnóstico do frame gen FSR 3): procura a matriz de projeção da cena nos uniform buffers que o jogo liga e atualiza, para achar o bloco de
// constantes da câmera. A view de câmera+0x08 ficou fixa ao girar e a varredura perto dos objetos da câmera (DM_FSR3FG_CAMERA_LOG=2) não achou nada; o bloco que
// leva a projeção quase sempre leva a view (ou a view-projection) junto. Assinatura: m11 = 1/tan(fov/2) ≈ 2.145 (tan 0.466, medido no Ocarina of Time) e m00 entre
// 0.5 e 2.5 (depende do aspecto, que o widescreen muda), com m01 e m10 ≈ 0 — m00 e m11 ficam nos índices 0 e 5 tanto em linha quanto em coluna. Para cada bloco
// novo (estágio, slot, tamanho, deslocamento) loga a primeira vez e depois a cada 60 quadros, até 16 vezes, 64 floats em volta da projeção: girando a câmera,
// os floats que mudam junto são a view. O endereço de buffer do NVN é o ponteiro do host (nvnBufferGetAddress: pool->mem + off); cada página é conferida com mincore
#include "../../host/dm.h"
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

uint64_t dm_nvn_frame_count(void);

#define SCAN_MAX_BYTES 4096   // os blocos de câmera ficam no começo; um UBO grande (64 KB) não é varrido inteiro
#define KEYS 32
#define DUMPS_PER_KEY 16

static int scan_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("DM_FSR3FG_UBO_SCAN"); on = e && !strcmp(e, "1"); }
    return on;
}
static int range_ok(uintptr_t a, size_t n) {
    static long ps; if (!ps) ps = sysconf(_SC_PAGESIZE);
    uintptr_t pg = a & ~(uintptr_t)(ps - 1), end = a + n;
    for (; pg < end; pg += (uintptr_t)ps) { unsigned char v; if (mincore((void *)pg, (size_t)ps, (void *)&v)) return 0; }
    return 1;
}
static int proj_at(const float *f, size_t i) {
    return fabsf(f[i + 5] - 2.145f) < 0.01f && f[i] > 0.5f && f[i] < 2.5f && fabsf(f[i + 1]) < 1e-3f && fabsf(f[i + 4]) < 1e-3f;
}

static void scan_block(int st, int slot, const float *f, size_t n, size_t nf);
static struct { int st, slot; uint32_t size, off; uint64_t last; int dumps; } g_keys[KEYS];
static int g_nkeys;

// st: estágio NVN (ou -1 para nvnCommandBufferUpdateUniformBuffer), slot: o binding (ou -1), base: o começo do bloco, n: seu tamanho
void dm_nvn_ubo_scan(int st, int slot, const void *base, size_t n) {
    if (!scan_on() || !base || n < 64) return;
    size_t len = n < SCAN_MAX_BYTES ? n : SCAN_MAX_BYTES;
    if (!range_ok((uintptr_t)base, len)) return;
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;   // o jogo grava comandos em várias threads: quem chega com a varredura ocupada pula esta
    if (pthread_mutex_trylock(&mu)) return;
    scan_block(st, slot, (const float *)base, n, len / 4);
    pthread_mutex_unlock(&mu);
}
static void scan_block(int st, int slot, const float *f, size_t n, size_t nf) {
    for (size_t i = 0; i + 6 <= nf; i++) {
        if (!proj_at(f, i)) continue;
        uint64_t fr = dm_nvn_frame_count();
        int k = 0;
        for (; k < g_nkeys; k++) if (g_keys[k].st == st && g_keys[k].slot == slot && g_keys[k].size == (uint32_t)n && g_keys[k].off == (uint32_t)(i * 4)) break;
        if (k == g_nkeys) {
            if (g_nkeys == KEYS) return;
            g_keys[g_nkeys++] = (typeof(g_keys[0])){st, slot, (uint32_t)n, (uint32_t)(i * 4), 0, 0};
            LOG("oot ubo scan: new block st=%d slot=%d size=%zu proj at +0x%zx (m00 %.4f m11 %.4f)", st, slot, n, i * 4, f[i], f[i + 5]);
        }
        if (g_keys[k].dumps >= DUMPS_PER_KEY || (g_keys[k].dumps && fr < g_keys[k].last + 60)) return;
        g_keys[k].last = fr; g_keys[k].dumps++;
        size_t s0 = i >= 32 ? i - 32 : 0, d = s0 + 64 < nf ? s0 + 64 : nf;   // 32 floats antes da projeção e 32 a partir dela
        for (size_t r = s0; r < d; r += 16) {   // 16 floats por linha de log, com o índice do primeiro
            char line[16 * 16 + 1]; size_t p = 0;
            for (size_t j = r; j < r + 16 && j < d && p < sizeof line - 16; j++) p += (size_t)snprintf(line + p, sizeof line - p, " %.5g", f[j]);
            LOG("oot ubo scan: frame=%llu st=%d slot=%d size=%zu f[%zu..]%s", (unsigned long long)fr, st, slot, n, r, line);
        }
        return;
    }
}
