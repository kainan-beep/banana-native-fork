// lsfg_pacer.c depois de um engasgo (um quadro do jogo acima de 100 ms). Com multiplicador fixo (sem alvo de fps) não há o que estabilizar: o par
// descontínuo cai, e a geração volta no quadro seguinte com intervalo normal. Antes, o pacer parava de gerar por 1 s (STABILIZATION_DURATION),
// uns 20 quadros a 20 fps, e o frame gen do FSR 3 no Ocarina caía de 20 → 40 para 20 → ~28 fps no giro de câmera. Com alvo de fps a pausa de
// 1 s continua (o controlador mede a base de novo). Uso: clang -O1 -Wall -I../vk_android/lsfg -o t_lsfg_pacer t_lsfg_pacer.c ../vk_android/lsfg/lsfg_pacer.c && ./t_lsfg_pacer
#include "lsfg.h"
#include <stdio.h>

static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FALHA %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

// n quadros a cada dt segundos; devolve quantos geraram pelo menos um quadro
static int run(lsfg_pacer *p, double *now, int n, double dt, int target, size_t *last) {
    int gen = 0;
    for (int i = 0; i < n; i++) { *now += dt; lsfg_plan pl = lsfg_pacer_plan(p, 3, 2, target, *now); *last = pl.generations; if (pl.generations) gen++; }
    return gen;
}

int main(void) {
    lsfg_pacer p; size_t last = 0; double now = 100.0;
    // x2 fixo a 20 fps: aquece, gera 1 por quadro
    lsfg_pacer_reset(&p);
    run(&p, &now, 30, 0.05, 0, &last);
    CHECK(last == 1, "x2 fixo estável gera 1: %zu", last);
    // o engasgo: esse quadro não gera (o par é descontínuo)
    run(&p, &now, 1, 0.15, 0, &last);
    CHECK(last == 0, "o quadro do engasgo não gera: %zu", last);
    // volta em até 2 quadros normais, não 1 s depois
    int back = -1;
    for (int i = 0; i < 20 && back < 0; i++) { run(&p, &now, 1, 0.05, 0, &last); if (last == 1) back = i + 1; }
    CHECK(back > 0 && back <= 2, "x2 fixo volta a gerar em até 2 quadros depois do engasgo: %d", back);

    // com alvo de 60 fps a pausa de estabilização continua (0 gerados nos quadros logo depois do engasgo)
    lsfg_pacer_reset(&p); now = 200.0;
    run(&p, &now, 40, 0.05, 60, &last);
    run(&p, &now, 1, 0.15, 60, &last);
    int during = run(&p, &now, 10, 0.05, 60, &last);   // 0,5 s, dentro do 1 s
    CHECK(during == 0, "com alvo de fps, nada é gerado durante a estabilização: %d", during);

    printf(fails ? "t_lsfg_pacer: %d falhas\n" : "t_lsfg_pacer: ok\n", fails);
    return fails != 0;
}
