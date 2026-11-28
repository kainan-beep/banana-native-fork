// Frame generation com o FSR 3 da AMD (FidelityFX SDK 1.1.4, MIT) no lugar do LSFG, sem Lossless.dll (DM_FG_BACKEND=fsr3, vka_framegen.c).
// Os shaders são os passes GLSL do SDK sem modificação (fsr3fg/*.h, gerados por dm/tools/fsr3fg_shaders.py); aqui fica o que o SDK faz no C++
// (ffx_opticalflow.cpp, ffx_frameinterpolation.cpp): as imagens internas, as constantes e a ordem dos passes. Cada passe é um pipeline de compute com
// push descriptors, como em vka_fsr3.c (o upscaler do mesmo SDK). A API imita lsfg_chain.c, para vka_framegen.c trocar um pelo outro.
//
// Etapa atual: o fluxo óptico completo (luma, pirâmide, detecção de troca de cena, busca/filtro/escala em 7 níveis). A interpolação ainda não existe:
// fsr3fg_chain_generate copia o quadro atual para as saídas (o jogo aparece com quadros repetidos, sem erro de imagem). DM_FSR3FG_STATS=<n> (padrão 60)
// escreve no log, a cada n quadros, o movimento médio e máximo que o fluxo óptico mediu e o valor de troca de cena, para validar o fluxo antes da interpolação.
#if defined(__ANDROID__)
#include "vka.h"
#include "vka_fsr3fg.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fsr3fg/of_prepare_luma.h"
#include "fsr3fg/of_luminance_pyramid.h"
#include "fsr3fg/of_scd_histogram.h"
#include "fsr3fg/of_scd_divergence.h"
#include "fsr3fg/of_search.h"
#include "fsr3fg/of_filter.h"
#include "fsr3fg/of_scale.h"

// Os passes e os tipos de binding na ordem do shader (docs/fsr3fg/bindings.txt): T imagem amostrada, I imagem de armazenamento, U bloco uniforme
enum { P_LUMA, P_PYR, P_HIST, P_DIV, P_SEARCH, P_FILTER, P_SCALE, P_N };
static const char *const g_kinds[P_N] = {"TIU", "IIIIIIIUU", "TIU", "IIIIU", "TTIIU", "TIU", "TTTIIU"};
static const struct { const uint32_t *code; size_t size; } g_code[P_N] = {
    {FSR3FG_OF_PREPARE_LUMA_SPV, sizeof FSR3FG_OF_PREPARE_LUMA_SPV},
    {FSR3FG_OF_LUMINANCE_PYRAMID_SPV, sizeof FSR3FG_OF_LUMINANCE_PYRAMID_SPV},
    {FSR3FG_OF_SCD_HISTOGRAM_SPV, sizeof FSR3FG_OF_SCD_HISTOGRAM_SPV},
    {FSR3FG_OF_SCD_DIVERGENCE_SPV, sizeof FSR3FG_OF_SCD_DIVERGENCE_SPV},
    {FSR3FG_OF_SEARCH_SPV, sizeof FSR3FG_OF_SEARCH_SPV},
    {FSR3FG_OF_FILTER_SPV, sizeof FSR3FG_OF_FILTER_SPV},
    {FSR3FG_OF_SCALE_SPV, sizeof FSR3FG_OF_SCALE_SPV},
};
static const char *const g_names[P_N] = {"prepare luma", "luminance pyramid", "scd histogram", "scd divergence", "search", "filter", "scale"};

// cbOF e cbOF_SPD (std140, 32 bytes cada; ffx_opticalflow_callbacks_glsl.h)
typedef struct { int32_t res[2]; uint32_t level, level_count, frame_index, transfer; float min_max_lum[2]; } of_consts;
typedef struct { uint32_t mips, num_work_groups, work_group_offset[2], num_work_groups_pyramid, pad[3]; } of_spd;
_Static_assert(sizeof(of_consts) == 32, "cbOF");
_Static_assert(sizeof(of_spd) == 32, "cbOF_SPD");

#define OF_LEVELS 7               // OpticalFlowMaxPyramidLevels, e as 7 iterações do algoritmo avançado
#define OF_HIST_BINS 256
#define OF_HIST_PER_DIM 3
#define OF_HIST_SHIFTS 3
#define SLOT 256u                 // um bloco de constantes por slot (o alinhamento de offset do Adreno é 64)
#define SLOTS_PER_FRAME (OF_LEVELS + 2)   // as constantes base, as de cada nível e as do SPD
#define RING 8u                   // quadros em voo no máximo (NFG de vka_framegen.c é menor)

typedef struct { VkImage img; VkDeviceMemory mem; VkImageView view; uint32_t w, h; } fg_tex;

struct fsr3fg_chain {
    VkExtent2D e;
    fg_tex in_rgba[2];                    // o quadro do jogo, copiado por vka_framegen.c (RGBA8), alternando entre os dois
    fg_tex luma[2][OF_LEVELS];            // OPTICAL_FLOW_INPUT_{1,2} e seus níveis (R8_UINT, w >> nível)
    fg_tex flow[2][OF_LEVELS];            // OPTICAL_FLOW_{1,2} e seus níveis (R16G16_SINT, blocos de 8x8, metade a cada nível)
    fg_tex vec, scd_out;                  // os recursos compartilhados: o vetor final (R16G16_SINT) e a saída de troca de cena (R32_UINT, 3x1)
    fg_tex hist, prev_hist, scd_temp;     // R32_UINT 2304x1, R32_SFLOAT 2304x1, R32_UINT 3x1
    VkImage outs[FSR3FG_MAX_GENERATIONS]; size_t gens;
    VkExtent2D lvl[OF_LEVELS];            // o tamanho do fluxo em cada nível
    uint32_t frame_index, resource_frame; int reset, begun;
    // As estatísticas (DM_FSR3FG_STATS): o vetor final e a saída de troca de cena copiados para um buffer visível ao host
    VkBuffer sbuf; VkDeviceMemory smem; uint8_t *smap; uint64_t stats_count; int stats_pending;
};

static struct {
    int state;   // 0 não tentado, 1 pronto, -1 falhou
    VkDescriptorSetLayout dsl[P_N]; VkPipelineLayout lay[P_N]; VkPipeline pipe[P_N];
    VkBuffer ubo; VkDeviceMemory ubo_mem; uint8_t *ubo_map; uint32_t ring;
    char why[160];
} G;

static void tex_free(fg_tex *t) {
    if (t->view) vk.vkDestroyImageView(V.dev, t->view, NULL);
    if (t->img) vk.vkDestroyImage(V.dev, t->img, NULL);
    if (t->mem) vk.vkFreeMemory(V.dev, t->mem, NULL);
    memset(t, 0, sizeof *t);
}
static int tex_make(fg_tex *t, VkFormat fmt, uint32_t w, uint32_t h, VkImageUsageFlags extra) {
    t->w = w ? w : 1; t->h = h ? h : 1;
    VkImageCreateInfo ci = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = fmt, .extent = {t->w, t->h, 1}, .mipLevels = 1,
                            .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
                            .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | extra};
    if (vk.vkCreateImage(V.dev, &ci, NULL, &t->img)) return 0;
    VkMemoryRequirements mr; vk.vkGetImageMemoryRequirements(V.dev, t->img, &mr);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = vka_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0)};
    if (ai.memoryTypeIndex == UINT32_MAX || vk.vkAllocateMemory(V.dev, &ai, NULL, &t->mem) || vk.vkBindImageMemory(V.dev, t->img, t->mem, 0)) return 0;
    VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = t->img, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = fmt,
                                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    return vk.vkCreateImageView(V.dev, &vi, NULL, &t->view) == VK_SUCCESS;
}

// O que os passes precisam do aparelho: push descriptors, os recursos de imagem de armazenamento que o SPIR-V declara e cada formato interno como imagem amostrada + de armazenamento
static const VkFormat g_fmts[] = {VK_FORMAT_R8_UINT, VK_FORMAT_R16G16_SINT, VK_FORMAT_R32_UINT, VK_FORMAT_R32_SFLOAT, VK_FORMAT_R8G8B8A8_UNORM};
static const char *missing(void) {
    if (!V.push_desc || !vk.vkCmdPushDescriptorSetKHR) return "push descriptors (VK_KHR_push_descriptor)";
    if (V.max_push < 12) return "12 push descriptors per set";
    VkPhysicalDeviceFeatures pf; vk.vkGetPhysicalDeviceFeatures(V.pd, &pf);
    if (!pf.shaderStorageImageExtendedFormats) return "shaderStorageImageExtendedFormats";
    if (!pf.shaderStorageImageWriteWithoutFormat) return "shaderStorageImageWriteWithoutFormat";
    for (size_t i = 0; i < sizeof g_fmts / sizeof *g_fmts; i++) {
        VkFormatProperties fp; vk.vkGetPhysicalDeviceFormatProperties(V.pd, g_fmts[i], &fp);
        VkFormatFeatureFlags need = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
        if ((fp.optimalTilingFeatures & need) != need) { static char b[64]; snprintf(b, sizeof b, "storage format %d", g_fmts[i]); return b; }
    }
    return NULL;
}

static void teardown(void) {
    for (int p = 0; p < P_N; p++) {
        if (G.pipe[p]) vk.vkDestroyPipeline(V.dev, G.pipe[p], NULL);
        if (G.lay[p]) vk.vkDestroyPipelineLayout(V.dev, G.lay[p], NULL);
        if (G.dsl[p]) vk.vkDestroyDescriptorSetLayout(V.dev, G.dsl[p], NULL);
        G.pipe[p] = VK_NULL_HANDLE; G.lay[p] = VK_NULL_HANDLE; G.dsl[p] = VK_NULL_HANDLE;
    }
    if (G.ubo_map) vk.vkUnmapMemory(V.dev, G.ubo_mem);
    if (G.ubo) vk.vkDestroyBuffer(V.dev, G.ubo, NULL);
    if (G.ubo_mem) vk.vkFreeMemory(V.dev, G.ubo_mem, NULL);
    G.ubo_map = NULL; G.ubo = VK_NULL_HANDLE; G.ubo_mem = VK_NULL_HANDLE;
}

int fsr3fg_ready(void) {
    if (G.state) return G.state > 0;
    G.state = -1;
    const char *miss = missing();
    if (miss) { snprintf(G.why, sizeof G.why, "the GPU lacks %s", miss); VRED("FSR 3 frame generation: %s", G.why); return 0; }
    VkResult r = VK_SUCCESS;
    for (int p = 0; p < P_N && !r; p++) {
        VkDescriptorSetLayoutBinding b[16]; uint32_t n = 0;
        for (const char *k = g_kinds[p]; *k; k++, n++)
            b[n] = (VkDescriptorSetLayoutBinding){n, *k == 'T' ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : *k == 'I' ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                                                  1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
        VkDescriptorSetLayoutCreateInfo dci = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, .bindingCount = n, .pBindings = b};
        r = vk.vkCreateDescriptorSetLayout(V.dev, &dci, NULL, &G.dsl[p]);
        VkPipelineLayoutCreateInfo li = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &G.dsl[p]};
        if (!r) r = vk.vkCreatePipelineLayout(V.dev, &li, NULL, &G.lay[p]);
        VkShaderModuleCreateInfo mi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = g_code[p].size, .pCode = g_code[p].code};
        VkShaderModule m = VK_NULL_HANDLE;
        if (!r) r = vk.vkCreateShaderModule(V.dev, &mi, NULL, &m);
        VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main"}, .layout = G.lay[p]};
        if (!r) r = vk.vkCreateComputePipelines(V.dev, VK_NULL_HANDLE, 1, &ci, NULL, &G.pipe[p]);
        if (m) vk.vkDestroyShaderModule(V.dev, m, NULL);
        if (r) VRED("FSR 3 frame generation: pass %s: %d", g_names[p], r);
    }
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = (VkDeviceSize)RING * SLOTS_PER_FRAME * SLOT, .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT};
    if (!r) r = vk.vkCreateBuffer(V.dev, &bi, NULL, &G.ubo);
    VkMemoryRequirements mr = {0}; if (!r) vk.vkGetBufferMemoryRequirements(V.dev, G.ubo, &mr);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size,
        .memoryTypeIndex = vka_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0)};
    if (!r && ai.memoryTypeIndex == UINT32_MAX) r = VK_ERROR_OUT_OF_DEVICE_MEMORY;
    if (!r) r = vk.vkAllocateMemory(V.dev, &ai, NULL, &G.ubo_mem);
    if (!r) r = vk.vkBindBufferMemory(V.dev, G.ubo, G.ubo_mem, 0);
    if (!r) r = vk.vkMapMemory(V.dev, G.ubo_mem, 0, VK_WHOLE_SIZE, 0, (void **)&G.ubo_map);
    if (r) { snprintf(G.why, sizeof G.why, "setup failed (%d)", r); VRED("FSR 3 frame generation: %s", G.why); teardown(); return 0; }
    G.state = 1;
    VLOG("FSR 3 frame generation ready (optical flow only for now: generated frames repeat the game frame; DM_FSR3FG_STATS=<frames> logs the measured motion)");
    return 1;
}
const char *fsr3fg_why(void) { return G.why[0] ? G.why : "not tried"; }

static void pass(VkCommandBuffer cb, int p, const VkImageView *views, uint32_t ubo_off, uint32_t ubo2_off, uint32_t gx, uint32_t gy, uint32_t gz) {
    VkWriteDescriptorSet w[16]; VkDescriptorImageInfo ii[16]; VkDescriptorBufferInfo bi[2]; uint32_t n = 0, nb = 0, ni = 0;
    for (const char *k = g_kinds[p]; *k; k++, n++) {
        w[n] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = n, .descriptorCount = 1};
        if (*k == 'U') {   // os blocos do passe em ordem: cbOF, depois cbOF_SPD (a pirâmide)
            bi[nb] = (VkDescriptorBufferInfo){G.ubo, nb == 0 ? ubo_off : ubo2_off, SLOT};
            w[n].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; w[n].pBufferInfo = &bi[nb++];
        } else {
            ii[ni] = (VkDescriptorImageInfo){VK_NULL_HANDLE, views[ni], VK_IMAGE_LAYOUT_GENERAL};
            w[n].descriptorType = *k == 'T' ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; w[n].pImageInfo = &ii[ni++];
        }
    }
    vk.vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, G.pipe[p]);
    vk.vkCmdPushDescriptorSetKHR(cb, VK_PIPELINE_BIND_POINT_COMPUTE, G.lay[p], 0, n, w);
    vk.vkCmdDispatch(cb, gx ? gx : 1, gy ? gy : 1, gz ? gz : 1);
    VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    vk.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    if (vka_gp_active) vka_gp_mark(cb, "fsr3fg-pass", 2000 + p);   // DM_VK_GPUPROF: cada passe um passo
}
static uint32_t dc(uint32_t v, uint32_t t) { return (v + t - 1) / t; }

// O vetor final e a troca de cena: do quadro anterior em que foram copiados, lidos quando o slot dele já terminou (vka_framegen.c espera a fence do slot antes de reusá-lo)
static void stats_read(fsr3fg_chain *c) {
    if (!c->stats_pending || !c->smap) return;
    c->stats_pending = 0;
    uint32_t w = c->lvl[0].width, h = c->lvl[0].height; const int16_t *v = (const int16_t *)c->smap; const uint32_t *scd = (const uint32_t *)(c->smap + (size_t)w * h * 4);
    double sum = 0, mx = 0; uint32_t moving = 0;
    for (uint32_t i = 0; i < w * h; i++) {
        double m = sqrt((double)v[2 * i] * v[2 * i] + (double)v[2 * i + 1] * v[2 * i + 1]);
        sum += m; if (m > mx) mx = m; if (m >= 1.0) moving++;
    }
    VLOG("FSR 3 optical flow at frame %llu: mean motion %.2f px, max %.1f px, %.1f%% of the %ux%u blocks moving; scene change output %u %u %u",
         (unsigned long long)c->stats_count, sum / (w * h), mx, 100.0 * moving / (w * h), w, h, scd[0], scd[1], scd[2]);
}

fsr3fg_chain *fsr3fg_chain_new(VkExtent2D e, size_t gens, const VkImage *outs) {
    if (!fsr3fg_ready()) return NULL;
    fsr3fg_chain *c = calloc(1, sizeof *c);
    if (!c) return NULL;
    c->e = e; c->gens = gens > FSR3FG_MAX_GENERATIONS ? FSR3FG_MAX_GENERATIONS : gens;
    for (size_t i = 0; i < c->gens; i++) c->outs[i] = outs[i];
    // O tamanho do fluxo: blocos de 8x8 no nível 0, metade (arredondando para cima) em cada nível seguinte (GetOpticalFlowTextureSize, FFX_ALIGN_UP)
    c->lvl[0] = (VkExtent2D){dc(e.width, 8), dc(e.height, 8)};
    for (int l = 1; l < OF_LEVELS; l++) c->lvl[l] = (VkExtent2D){dc(c->lvl[l - 1].width, 2), dc(c->lvl[l - 1].height, 2)};
    int ok = 1;
    for (int s = 0; s < 2 && ok; s++) {
        ok = tex_make(&c->in_rgba[s], VK_FORMAT_R8G8B8A8_UNORM, e.width, e.height, 0);
        for (int l = 0; l < OF_LEVELS && ok; l++)
            ok = tex_make(&c->luma[s][l], VK_FORMAT_R8_UINT, e.width >> l, e.height >> l, 0) &&
                 tex_make(&c->flow[s][l], VK_FORMAT_R16G16_SINT, c->lvl[l].width, c->lvl[l].height, 0);
    }
    uint32_t hw = OF_HIST_BINS * OF_HIST_PER_DIM * OF_HIST_PER_DIM;
    ok = ok && tex_make(&c->vec, VK_FORMAT_R16G16_SINT, c->lvl[0].width, c->lvl[0].height, 0) && tex_make(&c->scd_out, VK_FORMAT_R32_UINT, 3, 1, 0) &&
         tex_make(&c->hist, VK_FORMAT_R32_UINT, hw, 1, 0) && tex_make(&c->prev_hist, VK_FORMAT_R32_SFLOAT, hw, 1, 0) && tex_make(&c->scd_temp, VK_FORMAT_R32_UINT, 3, 1, 0);
    if (ok && VKA_ENV("DM_FSR3FG_STATS", 60) > 0) {   // o buffer das estatísticas (sem ele, nada de estatísticas; o resto funciona)
        VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = (VkDeviceSize)c->lvl[0].width * c->lvl[0].height * 4 + 16, .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT};
        VkResult r = vk.vkCreateBuffer(V.dev, &bi, NULL, &c->sbuf);
        VkMemoryRequirements mr = {0}; if (!r) vk.vkGetBufferMemoryRequirements(V.dev, c->sbuf, &mr);
        VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size,
            .memoryTypeIndex = r ? UINT32_MAX : vka_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0)};
        if (!r && ai.memoryTypeIndex == UINT32_MAX) r = VK_ERROR_OUT_OF_DEVICE_MEMORY;
        if (!r) r = vk.vkAllocateMemory(V.dev, &ai, NULL, &c->smem);
        if (!r) r = vk.vkBindBufferMemory(V.dev, c->sbuf, c->smem, 0);
        if (!r) r = vk.vkMapMemory(V.dev, c->smem, 0, VK_WHOLE_SIZE, 0, (void **)&c->smap);
        if (r) { VRED("FSR 3 frame generation: stats buffer %d (no stats)", r); c->smap = NULL; }
    }
    if (!ok) { VRED("FSR 3 frame generation: internal images for %ux%u could not be made", e.width, e.height); fsr3fg_chain_free(c); return NULL; }
    c->reset = 1;
    VLOG("FSR 3 frame generation chain: %ux%u, optical flow %ux%u in %d levels, up to %zu generated frames", e.width, e.height, c->lvl[0].width, c->lvl[0].height, OF_LEVELS, c->gens);
    return c;
}

void fsr3fg_chain_free(fsr3fg_chain *c) {
    if (!c) return;
    for (int s = 0; s < 2; s++) {
        tex_free(&c->in_rgba[s]);
        for (int l = 0; l < OF_LEVELS; l++) { tex_free(&c->luma[s][l]); tex_free(&c->flow[s][l]); }
    }
    tex_free(&c->vec); tex_free(&c->scd_out); tex_free(&c->hist); tex_free(&c->prev_hist); tex_free(&c->scd_temp);
    if (c->smap) vk.vkUnmapMemory(V.dev, c->smem);
    if (c->sbuf) vk.vkDestroyBuffer(V.dev, c->sbuf, NULL);
    if (c->smem) vk.vkFreeMemory(V.dev, c->smem, NULL);
    free(c);
}

VkImage fsr3fg_chain_input(fsr3fg_chain *c, uint64_t count) { return c->in_rgba[count & 1].img; }

// Antes da cópia do quadro para a entrada (vka_framegen.c): na primeira vez, as entradas e as saídas passam a GENERAL, o layout em que a cópia e o present as usam
void fsr3fg_chain_begin(fsr3fg_chain *c, VkCommandBuffer cb) {
    if (c->begun) return;
    c->begun = 1;
    for (int s = 0; s < 2; s++) vka_img_barrier(cb, c->in_rgba[s].img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    for (size_t i = 0; i < c->gens; i++) vka_img_barrier(cb, c->outs[i], VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    vka_barrier(cb);
}

// A imagem pequena que vka_framegen.c compara byte a byte para achar quadros parados: o nível 3 da luma do quadro (R8, 1/8 do tamanho)
VkImage fsr3fg_chain_probe(fsr3fg_chain *c, VkExtent2D *ext) {
    fg_tex *t = &c->luma[c->resource_frame & 1][3];
    *ext = (VkExtent2D){t->w, t->h};
    return t->img;
}

static void clear(VkCommandBuffer cb, fg_tex *t) {
    VkClearColorValue z = {{0}};
    VkImageSubresourceRange all = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vk.vkCmdClearColorImage(cb, t->img, VK_IMAGE_LAYOUT_GENERAL, &z, 1, &all);
}

// O fluxo óptico do quadro count contra o anterior (ffx_opticalflow.cpp dispatch). Grava o vetor final em c->vec e a troca de cena em c->scd_out
void fsr3fg_chain_shared(fsr3fg_chain *c, VkCommandBuffer cb, uint64_t count) {
    stats_read(c);
    const uint32_t w = c->e.width, h = c->e.height;
    if (c->reset) {   // a primeira vez: todas as imagens para GENERAL, e as que o SDK limpa a zero
        fg_tex *all[] = {&c->vec, &c->scd_out, &c->hist, &c->prev_hist, &c->scd_temp};
        for (size_t i = 0; i < sizeof all / sizeof *all; i++) vka_img_barrier(cb, all[i]->img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        for (int s = 0; s < 2; s++) for (int l = 0; l < OF_LEVELS; l++) {
            vka_img_barrier(cb, c->luma[s][l].img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
            vka_img_barrier(cb, c->flow[s][l].img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        }
        vka_barrier(cb);
        clear(cb, &c->scd_temp); clear(cb, &c->scd_out); clear(cb, &c->hist); clear(cb, &c->prev_hist);
        for (int s = 0; s < 2; s++) for (int l = 0; l < OF_LEVELS; l++) clear(cb, &c->luma[s][l]);
        vka_barrier(cb);
        c->frame_index = 0; c->resource_frame = 0; c->reset = 0;
    } else c->frame_index++;

    // As constantes deste quadro num slot do anel: as base, uma cópia por nível (o nível muda entre os passes) e as do SPD
    uint32_t base = (G.ring++ % RING) * SLOTS_PER_FRAME * SLOT;
    of_consts k = {{(int32_t)w, (int32_t)h}, 0, OF_LEVELS, c->frame_index, 0 /* sRGB: a cor entra como está */, {0.0f, 1.0f}};
    memcpy(G.ubo_map + base, &k, sizeof k);
    for (int l = 0; l < OF_LEVELS; l++) { k.level = (uint32_t)l; memcpy(G.ubo_map + base + (1 + l) * SLOT, &k, sizeof k); }
    // ffxSpdSetup com o retângulo inteiro e 4 mips
    uint32_t gx = (w - 1) / 64 + 1, gy = (h - 1) / 64 + 1;
    of_spd sp = {4, gx * gy, {0, 0}, gx * gy, {0}};
    const uint32_t spd_off = base + (1 + OF_LEVELS) * SLOT;
    memcpy(G.ubo_map + spd_off, &sp, sizeof sp);

    const int odd = (int)(c->resource_frame & 1), cur = odd ? 1 : 0, prv = odd ? 0 : 1;
    // 1. a luma do quadro: a cor (o quadro copiado para in_rgba) no nível 0 da luma
    vka_img_barrier(cb, c->in_rgba[count & 1].img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);
    { VkImageView v[] = {c->in_rgba[count & 1].view, c->luma[cur][0].view}; pass(cb, P_LUMA, v, base, 0, dc(dc(w, 2), 16), dc(dc(h, 2), 16), 1); }
    // 2. a pirâmide da luma (níveis 1 a 6)
    { VkImageView v[OF_LEVELS]; for (int l = 0; l < OF_LEVELS; l++) v[l] = c->luma[cur][l].view; pass(cb, P_PYR, v, base, spd_off, gx, gy, 1); }
    // 3. troca de cena: histograma do quadro e divergência contra o anterior
    { VkImageView v[] = {c->luma[cur][0].view, c->hist.view}; pass(cb, P_HIST, v, base, 0, dc((w / 4) / OF_HIST_PER_DIM, 32), 16, OF_HIST_PER_DIM * OF_HIST_PER_DIM); }
    { VkImageView v[] = {c->hist.view, c->prev_hist.view, c->scd_temp.view, c->scd_out.view}; pass(cb, P_DIV, v, base, 0, OF_HIST_PER_DIM * OF_HIST_PER_DIM, OF_HIST_SHIFTS, 1); }
    // 4. do nível mais grosso ao mais fino: busca, filtro e (fora do nível 0) a escala para o próximo nível
    for (int l = OF_LEVELS - 1; l >= 0; l--) {
        const int odd_l = l & 1, A = (odd != odd_l) ? 1 : 0, B = 1 - A;
        const uint32_t kl = base + (1 + l) * SLOT;
        const uint32_t lw = w >> l ? w >> l : 1, lh = h >> l ? h >> l : 1;
        { VkImageView v[] = {c->luma[cur][l].view, c->luma[prv][l].view, c->flow[A][l].view, c->scd_out.view};
          pass(cb, P_SEARCH, v, kl, 0, dc(dc(lw, 4) * 16, 64), dc(lh, 16), 1); }
        { VkImageView v[] = {c->flow[A][l].view, l == 0 ? c->vec.view : c->flow[B][l].view};
          pass(cb, P_FILTER, v, kl, 0, dc(c->lvl[l].width, 16), dc(c->lvl[l].height, 4), 1); }
        if (l > 0) {
            VkImageView v[] = {c->luma[cur][l].view, c->luma[prv][l].view, c->flow[B][l].view, c->flow[B][l - 1].view, c->scd_out.view};
            pass(cb, P_SCALE, v, kl, 0, dc(c->lvl[l - 1].width, 4), dc(c->lvl[l - 1].height, 4), 1);
        }
    }
    c->resource_frame++;
    // As estatísticas: o vetor final e a saída de troca de cena para o buffer, lidos na próxima chamada (o slot já terminou)
    int every = VKA_ENV("DM_FSR3FG_STATS", 60);
    if (c->smap && every > 0 && count % (uint64_t)every == 0) {
        VkBufferImageCopy r1 = {0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {c->lvl[0].width, c->lvl[0].height, 1}};
        VkBufferImageCopy r2 = {(VkDeviceSize)c->lvl[0].width * c->lvl[0].height * 4, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {3, 1, 1}};
        vk.vkCmdCopyImageToBuffer(cb, c->vec.img, VK_IMAGE_LAYOUT_GENERAL, c->sbuf, 1, &r1);
        vk.vkCmdCopyImageToBuffer(cb, c->scd_out.img, VK_IMAGE_LAYOUT_GENERAL, c->sbuf, 1, &r2);
        VkMemoryBarrier hb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT};
        vk.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hb, 0, NULL, 0, NULL);
        c->stats_pending = 1; c->stats_count = count;
    }
}

// Ainda sem interpolação: cada saída recebe o quadro atual (o jogo aparece com quadros repetidos)
void fsr3fg_chain_generate(fsr3fg_chain *c, VkCommandBuffer cb, uint64_t count, size_t ngen) {
    VkImageCopy cp = {{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {c->e.width, c->e.height, 1}};
    vka_barrier(cb);
    for (size_t i = 0; i < ngen && i < c->gens; i++)
        vk.vkCmdCopyImage(cb, c->in_rgba[count & 1].img, VK_IMAGE_LAYOUT_GENERAL, c->outs[i], VK_IMAGE_LAYOUT_GENERAL, 1, &cp);
}
#endif
