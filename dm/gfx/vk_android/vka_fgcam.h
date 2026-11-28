// A câmera e a profundidade da cena de cada quadro para os motion vectors do frame gen FSR 3 (vka_fgcam.c, DM_FSR3FG_CAMERA_MV=1)
#pragma once
#include "vka.h"

typedef struct {
    tex_t depth;                // o alvo de profundidade com mais draws no quadro (cópia do objeto: o jogo pode copiar o NVNtexture por valor)
    float inv_view[12];         // a view inversa 3x4 (linhas): mundo = M * (view, 1)
    float vp[16];               // a view-projection 4x4 (linhas): clip = VP * (mundo, 1)
    float proj[5];              // P00, P11, P22, P23, P32 da projeção
    uint32_t draws;
} vka_fgcam;

int vka_fgcam_on(void);
void vka_fgcam_draw(const vka_dstate *d, const p_set_rt *rt, int has_rt);   // vka_exec.c, antes de cada draw do replay
int vka_fgcam_take(vka_fgcam *out);   // no present: a câmera e a profundidade do quadro que acabou (1 = as duas), e recomeça a contagem
