// Frame generation com o FSR 3 da AMD (vka_fsr3fg.c): a mesma forma de lsfg_chain.c, para vka_framegen.c usar um ou outro (DM_FG_BACKEND=fsr3)
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <vulkan/vulkan.h>

#define FSR3FG_MAX_GENERATIONS 3

typedef struct fsr3fg_chain fsr3fg_chain;

int fsr3fg_ready(void);                 // os pipelines, uma vez; 0 se o aparelho não tem o que os passes usam (fsr3fg_why diz o quê)
const char *fsr3fg_why(void);
fsr3fg_chain *fsr3fg_chain_new(VkExtent2D e, size_t gens, const VkImage *outs, const VkImageView *out_views);
void fsr3fg_chain_free(fsr3fg_chain *c);   // a GPU já terminou com ela
VkImage fsr3fg_chain_input(fsr3fg_chain *c, uint64_t count);   // a imagem RGBA8 em que o quadro count é copiado (layout GENERAL)
void fsr3fg_chain_begin(fsr3fg_chain *c, VkCommandBuffer cb);   // antes dessa cópia, em todo quadro (na primeira vez passa as imagens a GENERAL)
VkImage fsr3fg_chain_probe(fsr3fg_chain *c, VkExtent2D *ext);   // uma imagem R8 pequena do quadro, para a detecção de quadro parado
void fsr3fg_chain_shared(fsr3fg_chain *c, VkCommandBuffer cb, uint64_t count);   // depois da cópia: o fluxo óptico do quadro count
void fsr3fg_chain_generate(fsr3fg_chain *c, VkCommandBuffer cb, uint64_t count, size_t ngen);   // os ngen quadros gerados, nas saídas
// DM_LSFG_DUMP=<n> (vka_framegen.c fg_dump): as imagens do quadro count para o dump em PNG, no tipo de lsfg.h (lsfg_dbg_img: img, ext, fmt, name)
int fsr3fg_chain_debug_images(fsr3fg_chain *c, uint64_t count, void *out, int max);
void fsr3fg_chain_reset_interp(fsr3fg_chain *c);   // depois de um engasgo: a próxima interpolação recomeça (o reset do SDK)
// Os motion vectors de câmera do quadro (DM_FSR3FG_CAMERA_MV, vka_fgcam.c), em todo quadro antes de fsr3fg_chain_generate: a profundidade da cena (VK_NULL_HANDLE =
// sem câmera neste quadro) e as matrizes dele (linhas): a view inversa 3x4, a view-projection 4x4 e P00, P11, P22, P23, P32 da projeção
void fsr3fg_chain_camera(fsr3fg_chain *c, VkImageView depth, const float inv_view[12], const float vp[16], const float proj[5]);
