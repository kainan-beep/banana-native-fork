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
#include "fsr3fg/fi_setup.h"
#include "fsr3fg/fi_reconstruct_previous_depth.h"
#include "fsr3fg/fi_game_motion_vector_field.h"
#include "fsr3fg/fi_game_vector_field_inpainting_pyramid.h"
#include "fsr3fg/fi_optical_flow_vector_field.h"
#include "fsr3fg/fi_disocclusion_mask.h"
#include "fsr3fg/fi_interpolation.h"
#include "fsr3fg/fi_inpainting_pyramid.h"
#include "fsr3fg/fi_inpainting.h"
#include "fsr3fg/alpha_one.h"
#include "fsr3fg/camera_mv.h"
#include "fsr3fg/fi_reconstruct_and_dilate.h"
#include <float.h>

// Os passes e os tipos de binding na ordem do shader (docs/fsr3fg/bindings.txt): T imagem amostrada, I imagem de armazenamento, U bloco uniforme,
// B storage buffer, - um número de binding que o shader não declara. Os passes da interpolação têm ainda o sampler linear no binding 1000
enum { P_LUMA, P_PYR, P_HIST, P_DIV, P_SEARCH, P_FILTER, P_SCALE,
       P_FI_SETUP, P_FI_RPD, P_FI_GMV, P_FI_GPYR, P_FI_OFV, P_FI_DISO, P_FI_INTERP, P_FI_IPYR, P_FI_INPAINT, P_ALPHA, P_MV, P_FI_RD, P_N };
#define P_FI_FIRST P_FI_SETUP
#define PYR_VIEWS 13   // rw_inpainting_pyramid0..12
static const char *const g_kinds[P_N] = {"TIU", "IIIIIIIUU", "TIU", "IIIIU", "TTIIU", "TIU", "TTTIIU",
    "TIIIIIBU", "TTTTIU", "TTTTTIIU", "TTB" "IIIIIIIIIIIII" "UU", "TTTTT-IIU", "TTTTTTTIU", "TTTTTTTTBIU", "TB" "IIIIIIIIIIIII" "UU", "TTTT---IU", "IIIIB", "TIIU", "TTIIIU"};
static const struct { const uint32_t *code; size_t size; } g_code[P_N] = {
    {FSR3FG_OF_PREPARE_LUMA_SPV, sizeof FSR3FG_OF_PREPARE_LUMA_SPV},
    {FSR3FG_OF_LUMINANCE_PYRAMID_SPV, sizeof FSR3FG_OF_LUMINANCE_PYRAMID_SPV},
    {FSR3FG_OF_SCD_HISTOGRAM_SPV, sizeof FSR3FG_OF_SCD_HISTOGRAM_SPV},
    {FSR3FG_OF_SCD_DIVERGENCE_SPV, sizeof FSR3FG_OF_SCD_DIVERGENCE_SPV},
    {FSR3FG_OF_SEARCH_SPV, sizeof FSR3FG_OF_SEARCH_SPV},
    {FSR3FG_OF_FILTER_SPV, sizeof FSR3FG_OF_FILTER_SPV},
    {FSR3FG_OF_SCALE_SPV, sizeof FSR3FG_OF_SCALE_SPV},
    {FSR3FG_FI_SETUP_SPV, sizeof FSR3FG_FI_SETUP_SPV},
    {FSR3FG_FI_RECONSTRUCT_PREVIOUS_DEPTH_SPV, sizeof FSR3FG_FI_RECONSTRUCT_PREVIOUS_DEPTH_SPV},
    {FSR3FG_FI_GAME_MOTION_VECTOR_FIELD_SPV, sizeof FSR3FG_FI_GAME_MOTION_VECTOR_FIELD_SPV},
    {FSR3FG_FI_GAME_VECTOR_FIELD_INPAINTING_PYRAMID_SPV, sizeof FSR3FG_FI_GAME_VECTOR_FIELD_INPAINTING_PYRAMID_SPV},
    {FSR3FG_FI_OPTICAL_FLOW_VECTOR_FIELD_SPV, sizeof FSR3FG_FI_OPTICAL_FLOW_VECTOR_FIELD_SPV},
    {FSR3FG_FI_DISOCCLUSION_MASK_SPV, sizeof FSR3FG_FI_DISOCCLUSION_MASK_SPV},
    {FSR3FG_FI_INTERPOLATION_SPV, sizeof FSR3FG_FI_INTERPOLATION_SPV},
    {FSR3FG_FI_INPAINTING_PYRAMID_SPV, sizeof FSR3FG_FI_INPAINTING_PYRAMID_SPV},
    {FSR3FG_FI_INPAINTING_SPV, sizeof FSR3FG_FI_INPAINTING_SPV},
    {FSR3FG_ALPHA_ONE_SPV, sizeof FSR3FG_ALPHA_ONE_SPV},
    {FSR3FG_CAMERA_MV_SPV, sizeof FSR3FG_CAMERA_MV_SPV},
    {FSR3FG_FI_RECONSTRUCT_AND_DILATE_SPV, sizeof FSR3FG_FI_RECONSTRUCT_AND_DILATE_SPV},
};
static const char *const g_names[P_N] = {"prepare luma", "luminance pyramid", "scd histogram", "scd divergence", "search", "filter", "scale",
    "fi setup", "fi reconstruct previous depth", "fi game motion vector field", "fi game vector field inpainting pyramid", "fi optical flow vector field",
    "fi disocclusion mask", "fi interpolation", "fi inpainting pyramid", "fi inpainting", "alpha one", "camera mv", "fi reconstruct and dilate"};

// cbFI (std140, 176 bytes; ffx_frameinterpolation_callbacks_glsl.h) e cbInpaintingPyramid (16 bytes)
typedef struct {
    int32_t render_size[2], display_size[2]; float display_size_rcp[2], camera_near, camera_far;
    int32_t upscaler_target_size[2], mode, reset; float device_to_view_depth[4];
    float delta_time; int32_t hudless_attached, distortion_field_size[2];
    float optical_flow_scale[2]; int32_t optical_flow_block_size; uint32_t dispatch_flags;
    int32_t max_render_size[2], optical_flow_half_res_mode, num_instances;
    int32_t interpolation_rect_base[2], interpolation_rect_size[2];
    float debug_bar_color[3]; uint32_t back_buffer_transfer_function;
    float min_max_luminance[2], tan_half_fov; int32_t pad1;
    float jitter[2], motion_vector_scale[2];
} fi_consts;
_Static_assert(sizeof(fi_consts) == 176, "cbFI");
typedef struct { uint32_t mips, num_work_groups, work_group_offset[2]; } fi_pyr;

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
#define SLOTS_PER_FRAME (OF_LEVELS + 5)   // fluxo óptico: as base, as de cada nível e as do SPD; interpolação: cbFI e as duas pirâmides
#define RING 16u                  // entradas do anel: cada quadro usa duas (fluxo óptico e interpolação); vka_framegen.c tem até 3 quadros em voo (NFG)

typedef struct { VkImage img; VkDeviceMemory mem; VkImageView view; uint32_t w, h; } fg_tex;

struct fsr3fg_chain {
    VkExtent2D e, of_e;                   // o quadro, e o tamanho em que o fluxo óptico roda (metade com DM_FSR3FG_FLOW_HALF, o padrão)
    fg_tex of_rgba;                       // o quadro reduzido ao tamanho do fluxo (só com of_e menor que e)
    fg_tex in_rgba[2];                    // o quadro do jogo, copiado por vka_framegen.c (RGBA8), alternando entre os dois
    fg_tex luma[2][OF_LEVELS];            // OPTICAL_FLOW_INPUT_{1,2} e seus níveis (R8_UINT, w >> nível)
    fg_tex flow[2][OF_LEVELS];            // OPTICAL_FLOW_{1,2} e seus níveis (R16G16_SINT, blocos de 8x8, metade a cada nível)
    fg_tex vec, scd_out;                  // os recursos compartilhados: o vetor final (R16G16_SINT) e a saída de troca de cena (R32_UINT, 3x1)
    fg_tex hist, prev_hist, scd_temp;     // R32_UINT 2304x1, R32_SFLOAT 2304x1, R32_UINT 3x1
    VkImage outs[FSR3FG_MAX_GENERATIONS]; VkImageView out_views[FSR3FG_MAX_GENERATIONS]; size_t gens;
    // A interpolação (ffx_frameinterpolation.cpp): render = display = o quadro (o jogo não dá vetores nem profundidade: os vetores do jogo e a profundidade
    // ficam zerados, longe; o fluxo óptico faz o trabalho)
    fg_tex fi_out;   // a saída da interpolação, interna: só o passe final (alfa 1) escreve na saída que a tela mostra
    fg_tex dmv, ddepth, recon_prev, recon_interp, gmvx, gmvy, ofx, ofy, diso, distortion, confidence;
    VkImage pyr; VkDeviceMemory pyr_mem; VkImageView pyr_view, pyr_lv[PYR_VIEWS]; uint32_t pyr_levels, pyr_w, pyr_h;   // a pirâmide de inpainting (RGBA16F, metade, com mips)
    VkBuffer counters; VkDeviceMemory counters_mem;   // os 2 contadores (8 bytes)
    int fi_valid;   // há um quadro anterior para interpolar (senão o reset dos constantes)
    uint64_t last_count; int have_last; unsigned restarts;   // restarts: quadros gerados como cópia por falta de par (no log das estatísticas)   // o último quadro que passou pelo fluxo óptico: um pulo na sequência é uma descontinuidade (o SDK exige frameID + 1)
    VkExtent2D lvl[OF_LEVELS];            // o tamanho do fluxo em cada nível
    uint32_t frame_index, resource_frame; int reset, begun;
    int probe_set;   // o conjunto de luma que o último fluxo óptico escreveu: a imagem de verificação de quadro parado é a desse quadro
    // As estatísticas (DM_FSR3FG_STATS): o vetor final e a saída de troca de cena copiados para um buffer visível ao host
    VkBuffer sbuf; VkDeviceMemory smem; uint8_t *smap; uint64_t stats_count; int stats_pending;
    // Os motion vectors de câmera (DM_FSR3FG_CAMERA_MV, vka_fgcam.c): a profundidade e as matrizes deste quadro (cam_depth nulo = sem), e a view-projection do anterior
    VkImageView cam_depth; float cam_inv_view[12], cam_vp[16], cam_proj[5], prev_vp[16]; int have_prev_vp;
    // A entrada crua do reconstruct_and_dilate do SDK (camera_mv escreve aqui; ele dilata para dmv / ddepth e reconstrói recon_prev); cam_used: o último quadro teve câmera
    fg_tex mv_raw, depth_raw; int cam_used;
};

static struct {
    int state;   // 0 não tentado, 1 pronto, -1 falhou
    VkDescriptorSetLayout dsl[P_N]; VkPipelineLayout lay[P_N]; VkPipeline pipe[P_N];
    VkBuffer ubo; VkDeviceMemory ubo_mem; uint8_t *ubo_map; uint32_t ring;
    VkSampler linear;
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
static const VkFormat g_fmts[] = {VK_FORMAT_R8_UINT, VK_FORMAT_R16G16_SINT, VK_FORMAT_R32_UINT, VK_FORMAT_R32_SFLOAT, VK_FORMAT_R8G8B8A8_UNORM,
                                  VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_R8G8_UNORM, VK_FORMAT_R16G16B16A16_SFLOAT};
static const char *missing(void) {
    if (!V.push_desc || !vk.vkCmdPushDescriptorSetKHR) return "push descriptors (VK_KHR_push_descriptor)";
    if (V.max_push < 19) return "19 push descriptors per set";   // a maior: a pirâmide do campo do jogo (2 + 1 + 13 + 2) e o sampler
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
    if (G.linear) vk.vkDestroySampler(V.dev, G.linear, NULL);
    G.ubo_map = NULL; G.ubo = VK_NULL_HANDLE; G.ubo_mem = VK_NULL_HANDLE; G.linear = VK_NULL_HANDLE;
}

int fsr3fg_ready(void) {
    if (G.state) return G.state > 0;
    G.state = -1;
    const char *miss = missing();
    if (miss) { snprintf(G.why, sizeof G.why, "the GPU lacks %s", miss); VRED("FSR 3 frame generation: %s", G.why); return 0; }
    VkResult r = VK_SUCCESS;
    VkSamplerCreateInfo si = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .maxAnisotropy = 1, .maxLod = VK_LOD_CLAMP_NONE};
    if (!G.linear) r = vk.vkCreateSampler(V.dev, &si, NULL, &G.linear);
    for (int p = 0; p < P_N && !r; p++) {
        VkDescriptorSetLayoutBinding b[32]; uint32_t n = 0, bn = 0;
        for (const char *k = g_kinds[p]; *k; k++, bn++) {
            if (*k == '-') continue;
            b[n++] = (VkDescriptorSetLayoutBinding){bn, *k == 'T' ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : *k == 'I' ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                      : *k == 'B' ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
        }
        if (p >= P_FI_FIRST) b[n++] = (VkDescriptorSetLayoutBinding){1000, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, &G.linear};   // s_LinearClamp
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
    VLOG("FSR 3 frame generation ready (optical flow and interpolation; DM_FSR3FG_STATS=<frames> logs the measured motion, DM_FSR3FG_RESET=1 interpolates without the preparation passes)");
    return 1;
}
const char *fsr3fg_why(void) { return G.why[0] ? G.why : "not tried"; }

static VkBuffer g_pass_buf;   // o storage buffer ('B') do próximo passe: os contadores da interpolação
static void pass(VkCommandBuffer cb, int p, const VkImageView *views, uint32_t ubo_off, uint32_t ubo2_off, uint32_t gx, uint32_t gy, uint32_t gz) {
    VkWriteDescriptorSet w[32]; VkDescriptorImageInfo ii[32]; VkDescriptorBufferInfo bi[4]; uint32_t n = 0, nb = 0, ni = 0, b = 0, nu = 0;   // nu: os blocos uniformes já ligados (nb conta também o storage buffer)
    for (const char *k = g_kinds[p]; *k; k++, b++) {
        if (*k == '-') continue;   // um binding que o shader não declara
        w[n] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = b, .descriptorCount = 1};
        if (*k == 'U') {   // os blocos do passe em ordem: cbOF / cbFI, depois cbOF_SPD / cbInpaintingPyramid. Contados à parte: um 'B' antes do 'U' (fi setup,
            // fi interpolation, as pirâmides) fazia o cbFI receber ubo2_off (0 nessas chamadas: a entrada 0 do anel, de outro quadro)
            bi[nb] = (VkDescriptorBufferInfo){G.ubo, nu++ == 0 ? ubo_off : ubo2_off, SLOT};
            w[n].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; w[n].pBufferInfo = &bi[nb++];
        } else if (*k == 'B') {
            bi[nb] = (VkDescriptorBufferInfo){g_pass_buf, 0, VK_WHOLE_SIZE};
            w[n].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[n].pBufferInfo = &bi[nb++];
        } else {
            ii[ni] = (VkDescriptorImageInfo){VK_NULL_HANDLE, views[ni], VK_IMAGE_LAYOUT_GENERAL};
            w[n].descriptorType = *k == 'T' ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; w[n].pImageInfo = &ii[ni++];
        }
        n++;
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
// Lidos só 4 quadros depois da cópia: vka_framegen.c espera a fence de um slot (NFG = 3) antes de reusá-lo, então só aí a cópia certamente terminou
static void stats_read(fsr3fg_chain *c, uint64_t count) {
    if (!c->stats_pending || !c->smap || count < c->stats_count + 4) return;
    c->stats_pending = 0;
    uint32_t w = c->lvl[0].width, h = c->lvl[0].height; const int16_t *v = (const int16_t *)c->smap; const uint32_t *scd = (const uint32_t *)(c->smap + (size_t)w * h * 4);
    double sum = 0, mx = 0; uint32_t moving = 0;
    for (uint32_t i = 0; i < w * h; i++) {
        double m = sqrt((double)v[2 * i] * v[2 * i] + (double)v[2 * i + 1] * v[2 * i + 1]);
        sum += m; if (m > mx) mx = m; if (m >= 1.0) moving++;
    }
    VLOG("FSR 3 optical flow at frame %llu: mean motion %.2f px, max %.1f px, %.1f%% of the %ux%u blocks moving; scene change output %u %u %u; %u restarts so far",
         (unsigned long long)c->stats_count, sum / (w * h), mx, 100.0 * moving / (w * h), w, h, scd[0], scd[1], scd[2], c->restarts);
}

// A pirâmide de inpainting: RGBA16F, metade do quadro, todos os mips (mipCount 0 no SDK), uma view por mip (os passes ligam 13: os que passam do último repetem o último)
static int pyr_make(fsr3fg_chain *c) {
    uint32_t w = c->e.width / 2 ? c->e.width / 2 : 1, h = c->e.height / 2 ? c->e.height / 2 : 1, m = w > h ? w : h, levels = 1;
    while ((1u << levels) <= m) levels++;
    c->pyr_w = w; c->pyr_h = h; c->pyr_levels = levels;
    VkImageCreateInfo ci = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = VK_FORMAT_R16G16B16A16_SFLOAT, .extent = {w, h, 1}, .mipLevels = levels,
                            .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
                            .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT};
    if (vk.vkCreateImage(V.dev, &ci, NULL, &c->pyr)) return 0;
    VkMemoryRequirements mr; vk.vkGetImageMemoryRequirements(V.dev, c->pyr, &mr);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = vka_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0)};
    if (ai.memoryTypeIndex == UINT32_MAX || vk.vkAllocateMemory(V.dev, &ai, NULL, &c->pyr_mem) || vk.vkBindImageMemory(V.dev, c->pyr, c->pyr_mem, 0)) return 0;
    VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = c->pyr, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_R16G16B16A16_SFLOAT,
                                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, levels, 0, 1}};
    if (vk.vkCreateImageView(V.dev, &vi, NULL, &c->pyr_view)) return 0;
    for (uint32_t i = 0; i < levels && i < PYR_VIEWS; i++) {
        vi.subresourceRange.baseMipLevel = i; vi.subresourceRange.levelCount = 1;
        if (vk.vkCreateImageView(V.dev, &vi, NULL, &c->pyr_lv[i])) return 0;
    }
    return 1;
}
static int counters_make(fsr3fg_chain *c) {
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = 64, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    if (vk.vkCreateBuffer(V.dev, &bi, NULL, &c->counters)) return 0;
    VkMemoryRequirements mr; vk.vkGetBufferMemoryRequirements(V.dev, c->counters, &mr);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = vka_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0)};
    return ai.memoryTypeIndex != UINT32_MAX && !vk.vkAllocateMemory(V.dev, &ai, NULL, &c->counters_mem) && !vk.vkBindBufferMemory(V.dev, c->counters, c->counters_mem, 0);
}

fsr3fg_chain *fsr3fg_chain_new(VkExtent2D e, size_t gens, const VkImage *outs, const VkImageView *out_views) {
    if (!fsr3fg_ready()) return NULL;
    fsr3fg_chain *c = calloc(1, sizeof *c);
    if (!c) return NULL;
    c->e = e; c->gens = gens > FSR3FG_MAX_GENERATIONS ? FSR3FG_MAX_GENERATIONS : gens;
    for (size_t i = 0; i < c->gens; i++) { c->outs[i] = outs[i]; c->out_views[i] = out_views[i]; }
    // O tamanho do fluxo: blocos de 8x8 no nível 0, metade (arredondando para cima) em cada nível seguinte (GetOpticalFlowTextureSize, FFX_ALIGN_UP)
    // O fluxo óptico em meia resolução (DM_FSR3FG_FLOW_HALF=0: inteira, ao montar a cadeia): o tamanho do fluxo que a interpolação lê vem só de opticalFlowScale
    // (GetOpticalFlowSize no shader), então basta a escala ser 1 / o tamanho do fluxo; os vetores ficam em pixels desse tamanho e viram UV do mesmo jeito
    c->of_e = VKA_ENV("DM_FSR3FG_FLOW_HALF", 1) ? (VkExtent2D){e.width / 2, e.height / 2} : e;
    // Múltiplo de 8: o shader acha o tamanho do fluxo truncando (GetOpticalFlowSize: int((1 / opticalFlowScale) / blockSize)) e a textura arredonda para cima;
    // com 540 linhas o shader via 67 blocos e a textura tinha 68 (a imagem dos vetores esticada ~1,5 %, a última linha perdida)
    c->of_e.width &= ~7u; c->of_e.height &= ~7u;
    if (c->of_e.width < 64) c->of_e.width = 64;
    if (c->of_e.height < 64) c->of_e.height = 64;
    c->lvl[0] = (VkExtent2D){dc(c->of_e.width, 8), dc(c->of_e.height, 8)};
    for (int l = 1; l < OF_LEVELS; l++) c->lvl[l] = (VkExtent2D){dc(c->lvl[l - 1].width, 2), dc(c->lvl[l - 1].height, 2)};
    int ok = 1;
    for (int s = 0; s < 2 && ok; s++) {
        ok = tex_make(&c->in_rgba[s], VK_FORMAT_R8G8B8A8_UNORM, e.width, e.height, 0);
        for (int l = 0; l < OF_LEVELS && ok; l++)
            ok = tex_make(&c->luma[s][l], VK_FORMAT_R8_UINT, c->of_e.width >> l, c->of_e.height >> l, 0) &&
                 tex_make(&c->flow[s][l], VK_FORMAT_R16G16_SINT, c->lvl[l].width, c->lvl[l].height, 0);
    }
    uint32_t hw = OF_HIST_BINS * OF_HIST_PER_DIM * OF_HIST_PER_DIM;
    ok = ok && tex_make(&c->vec, VK_FORMAT_R16G16_SINT, c->lvl[0].width, c->lvl[0].height, 0) && tex_make(&c->scd_out, VK_FORMAT_R32_UINT, 3, 1, 0) &&
         tex_make(&c->hist, VK_FORMAT_R32_UINT, hw, 1, 0) && tex_make(&c->prev_hist, VK_FORMAT_R32_SFLOAT, hw, 1, 0) && tex_make(&c->scd_temp, VK_FORMAT_R32_UINT, 3, 1, 0);
    if (ok && c->of_e.width != e.width) ok = tex_make(&c->of_rgba, VK_FORMAT_R8G8B8A8_UNORM, c->of_e.width, c->of_e.height, 0);
    const uint32_t w = e.width, h = e.height;
    ok = ok && tex_make(&c->fi_out, VK_FORMAT_R8G8B8A8_UNORM, w, h, 0) && tex_make(&c->dmv, VK_FORMAT_R16G16_SFLOAT, w, h, 0) && tex_make(&c->ddepth, VK_FORMAT_R32_SFLOAT, w, h, 0) &&
         tex_make(&c->recon_prev, VK_FORMAT_R32_UINT, w, h, 0) && tex_make(&c->recon_interp, VK_FORMAT_R32_UINT, w, h, 0) &&
         tex_make(&c->mv_raw, VK_FORMAT_R16G16_SFLOAT, w, h, 0) && tex_make(&c->depth_raw, VK_FORMAT_R32_SFLOAT, w, h, 0) &&
         tex_make(&c->gmvx, VK_FORMAT_R32_UINT, w, h, 0) && tex_make(&c->gmvy, VK_FORMAT_R32_UINT, w, h, 0) &&
         tex_make(&c->ofx, VK_FORMAT_R32_UINT, w, h, 0) && tex_make(&c->ofy, VK_FORMAT_R32_UINT, w, h, 0) &&
         tex_make(&c->diso, VK_FORMAT_R8G8_UNORM, w, h, 0) && tex_make(&c->distortion, VK_FORMAT_R8G8_UNORM, 1, 1, 0) &&
         tex_make(&c->confidence, VK_FORMAT_R32_UINT, 1, 1, 0) && pyr_make(c) && counters_make(c);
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
    VLOG("FSR 3 frame generation chain: %ux%u, optical flow at %ux%u (%ux%u blocks) in %d levels, up to %zu generated frames", e.width, e.height, c->of_e.width, c->of_e.height,
         c->lvl[0].width, c->lvl[0].height, OF_LEVELS, c->gens);
    return c;
}

void fsr3fg_chain_free(fsr3fg_chain *c) {
    if (!c) return;
    for (int s = 0; s < 2; s++) {
        tex_free(&c->in_rgba[s]);
        for (int l = 0; l < OF_LEVELS; l++) { tex_free(&c->luma[s][l]); tex_free(&c->flow[s][l]); }
    }
    tex_free(&c->of_rgba);
    tex_free(&c->vec); tex_free(&c->scd_out); tex_free(&c->hist); tex_free(&c->prev_hist); tex_free(&c->scd_temp);
    fg_tex *fi[] = {&c->fi_out, &c->mv_raw, &c->depth_raw, &c->dmv, &c->ddepth, &c->recon_prev, &c->recon_interp, &c->gmvx, &c->gmvy, &c->ofx, &c->ofy, &c->diso, &c->distortion, &c->confidence};
    for (size_t i = 0; i < sizeof fi / sizeof *fi; i++) tex_free(fi[i]);
    for (int i = 0; i < PYR_VIEWS; i++) if (c->pyr_lv[i]) vk.vkDestroyImageView(V.dev, c->pyr_lv[i], NULL);
    if (c->pyr_view) vk.vkDestroyImageView(V.dev, c->pyr_view, NULL);
    if (c->pyr) vk.vkDestroyImage(V.dev, c->pyr, NULL);
    if (c->pyr_mem) vk.vkFreeMemory(V.dev, c->pyr_mem, NULL);
    if (c->counters) vk.vkDestroyBuffer(V.dev, c->counters, NULL);
    if (c->counters_mem) vk.vkFreeMemory(V.dev, c->counters_mem, NULL);
    if (c->smap) vk.vkUnmapMemory(V.dev, c->smem);
    if (c->sbuf) vk.vkDestroyBuffer(V.dev, c->sbuf, NULL);
    if (c->smem) vk.vkFreeMemory(V.dev, c->smem, NULL);
    free(c);
}

VkImage fsr3fg_chain_input(fsr3fg_chain *c, uint64_t count) { return c->in_rgba[count & 1].img; }
void fsr3fg_chain_reset_interp(fsr3fg_chain *c) { c->fi_valid = 0; c->have_prev_vp = 0; }   // a próxima interpolação sem os passes de preparação (reset)
// Em todo quadro (com ou sem quadros gerados): a câmera do quadro anterior passa a ser a "anterior", e a deste fica guardada
void fsr3fg_chain_camera(fsr3fg_chain *c, VkImageView depth, const float inv_view[12], const float vp[16], const float proj[5]) {
    c->have_prev_vp = depth && c->cam_depth;
    if (c->have_prev_vp) memcpy(c->prev_vp, c->cam_vp, sizeof c->prev_vp);
    c->cam_depth = depth;
    if (!depth) return;
    memcpy(c->cam_inv_view, inv_view, sizeof c->cam_inv_view); memcpy(c->cam_vp, vp, sizeof c->cam_vp); memcpy(c->cam_proj, proj, sizeof c->cam_proj);
}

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
    fg_tex *t = &c->luma[c->probe_set][3];   // (vka_framegen.c a lê depois do fluxo óptico do quadro, quando resource_frame já avançou)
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
    stats_read(c, count);
    // O SDK reinicia o frame generation quando o frameID não avança exatamente 1 (ffx_frame_interpolation_dispatch_description): aqui, um quadro do jogo
    // que não passou pelo fluxo óptico (a cadeia foi pulada) deixa o quadro anterior sem par, e a próxima interpolação não é feita (fi_valid)
    if (c->have_last && count != c->last_count + 1) c->reset = 1;   // como o SDK: histogramas, luma e troca de cena limpos (sem isso o histograma comparava N com N-2: corte falso)
    c->last_count = count; c->have_last = 1;
    const uint32_t w = c->of_e.width, h = c->of_e.height;
    if (c->reset) {   // a primeira vez: todas as imagens para GENERAL, e as que o SDK limpa a zero
        if (c->of_rgba.img) vka_img_barrier(cb, c->of_rgba.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        fg_tex *all[] = {&c->vec, &c->scd_out, &c->hist, &c->prev_hist, &c->scd_temp};
        for (size_t i = 0; i < sizeof all / sizeof *all; i++) vka_img_barrier(cb, all[i]->img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        for (int s = 0; s < 2; s++) for (int l = 0; l < OF_LEVELS; l++) {
            vka_img_barrier(cb, c->luma[s][l].img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
            vka_img_barrier(cb, c->flow[s][l].img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        }
        vka_barrier(cb);
        clear(cb, &c->scd_temp); clear(cb, &c->scd_out); clear(cb, &c->hist); clear(cb, &c->prev_hist);
        for (int s = 0; s < 2; s++) for (int l = 0; l < OF_LEVELS; l++) clear(cb, &c->luma[s][l]);
        vka_img_barrier(cb, c->fi_out.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        fg_tex *fi[] = {&c->mv_raw, &c->depth_raw, &c->dmv, &c->ddepth, &c->recon_prev, &c->recon_interp, &c->gmvx, &c->gmvy, &c->ofx, &c->ofy, &c->diso, &c->distortion, &c->confidence};
        for (size_t i = 0; i < sizeof fi / sizeof *fi; i++) vka_img_barrier(cb, fi[i]->img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        vka_img_barrier(cb, c->pyr, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        vka_barrier(cb);
        // Os vetores do jogo zerados, a profundidade no "longe" (0 com profundidade invertida) e o campo de distorção neutro: a interpolação segue só o fluxo óptico
        for (size_t i = 0; i < sizeof fi / sizeof *fi; i++) clear(cb, fi[i]);
        { VkClearColorValue z = {{0}}; VkImageSubresourceRange all = {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, 1};
          vk.vkCmdClearColorImage(cb, c->pyr, VK_IMAGE_LAYOUT_GENERAL, &z, 1, &all); }
        vk.vkCmdFillBuffer(cb, c->counters, 0, VK_WHOLE_SIZE, 0);
        vka_barrier(cb);
        c->fi_valid = 0;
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
    VkImageView color = c->in_rgba[count & 1].view;
    if (c->of_rgba.img) {   // o quadro reduzido ao tamanho do fluxo (filtro linear)
        VkImageBlit bl = {{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {{0, 0, 0}, {(int32_t)c->e.width, (int32_t)c->e.height, 1}},
                          {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {{0, 0, 0}, {(int32_t)w, (int32_t)h, 1}}};
        vka_barrier(cb);
        vk.vkCmdBlitImage(cb, c->in_rgba[count & 1].img, VK_IMAGE_LAYOUT_GENERAL, c->of_rgba.img, VK_IMAGE_LAYOUT_GENERAL, 1, &bl, VK_FILTER_LINEAR);
        vka_barrier(cb);
        color = c->of_rgba.view;
    }
    { VkImageView v[] = {color, c->luma[cur][0].view}; pass(cb, P_LUMA, v, base, 0, dc(dc(w, 2), 16), dc(dc(h, 2), 16), 1); }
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
    c->probe_set = cur;
    c->resource_frame++;
    // As estatísticas: o vetor final e a saída de troca de cena para o buffer, lidos na próxima chamada (o slot já terminou)
    int every = VKA_ENV("DM_FSR3FG_STATS", 60);
    if (c->smap && every > 0 && !c->stats_pending && count % (uint64_t)every == 0) {
        VkBufferImageCopy r1 = {0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {c->lvl[0].width, c->lvl[0].height, 1}};
        VkBufferImageCopy r2 = {(VkDeviceSize)c->lvl[0].width * c->lvl[0].height * 4, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {3, 1, 1}};
        vk.vkCmdCopyImageToBuffer(cb, c->vec.img, VK_IMAGE_LAYOUT_GENERAL, c->sbuf, 1, &r1);
        vk.vkCmdCopyImageToBuffer(cb, c->scd_out.img, VK_IMAGE_LAYOUT_GENERAL, c->sbuf, 1, &r2);
        VkMemoryBarrier hb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT};
        vk.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hb, 0, NULL, 0, NULL);
        c->stats_pending = 1; c->stats_count = count;
    }
}

// As imagens do dump (DM_LSFG_DUMP): o quadro anterior e o atual (RGBA8); vka_framegen.c junta os gerados. O layout é o de lsfg_dbg_img (lsfg.h)
typedef struct { VkImage img; VkExtent2D ext; VkFormat fmt; const char *name; } dbg_img;
int fsr3fg_chain_debug_images(fsr3fg_chain *c, uint64_t count, void *out, int max) {
    dbg_img *o = out; int n = 0;
    if (n < max) o[n++] = (dbg_img){c->in_rgba[(count + 1) & 1].img, c->e, VK_FORMAT_R8G8B8A8_UNORM, "prev"};
    if (n < max) o[n++] = (dbg_img){c->in_rgba[count & 1].img, c->e, VK_FORMAT_R8G8B8A8_UNORM, "cur"};
    return n;
}

// ffxSpdSetup sem mips dados: blocos de 64x64 sobre o retângulo, mips = floor(log2(maior lado)), no máximo 12
static fi_pyr spd_setup(uint32_t w, uint32_t h, uint32_t *gx, uint32_t *gy) {
    *gx = (w - 1) / 64 + 1; *gy = (h - 1) / 64 + 1;
    uint32_t m = w > h ? w : h, mips = 0;
    while ((2u << mips) <= m) mips++;   // floor(log2(m))
    if (mips > 12) mips = 12;
    return (fi_pyr){mips, *gx * *gy, {0, 0}};
}

// A interpolação (ffx_frameinterpolation.cpp ffxFrameInterpolationDispatch): o quadro no meio entre o anterior e o atual, em outs[0]. Os vetores do jogo
// e a profundidade estão zerados (o Ocarina não os entrega): o campo do fluxo óptico decide o movimento, a máscara de desoclusão e o inpainting cobrem os buracos.
// Mais de um quadro gerado (x3, x4) repete o do meio: a interpolação do FSR 3 tem uma posição só
void fsr3fg_chain_generate(fsr3fg_chain *c, VkCommandBuffer cb, uint64_t count, size_t ngen) {
    if (!ngen || !c->gens) return;
    const uint32_t w = c->e.width, h = c->e.height;
    const int reset = !c->fi_valid || VKA_ENV("DM_FSR3FG_RESET", 0);
    // DM_FSR3FG_SKIP=<máscara> (ao vivo, para depurar): 1 sem a desoclusão, 2 sem a pirâmide do campo do jogo, 4 sem o inpainting (pirâmide e passe),
    // 8 a saída é o quadro atual copiado por cima no fim (compara a cadência sem a interpolação)
    const int skip = VKA_ENV("DM_FSR3FG_SKIP", 0);
    const uint32_t base = (G.ring++ % RING) * SLOTS_PER_FRAME * SLOT, k_fi = base, k_gpyr = base + SLOT, k_ipyr = base + 2 * SLOT;
    // As constantes: profundidade invertida, não infinita, perto 0,1 e longe 1000, campo de visão vertical de 1 rad (só a reprojeção da profundidade os usa, e a profundidade é constante)
    const float near_ = 0.1f, far_ = 1000.0f, fov = 1.0f, aspect = (float)w / (float)h;
    float fmin = far_, fmax = near_;   // invertida: os dois trocam (setupDeviceDepthToViewSpaceDepthParams)
    float q = fmax / (fmin - fmax), cot = cosf(0.5f * fov) / sinf(0.5f * fov);
    fi_consts k = {0};
    k.render_size[0] = k.display_size[0] = k.upscaler_target_size[0] = k.max_render_size[0] = k.interpolation_rect_size[0] = (int32_t)w;
    k.render_size[1] = k.display_size[1] = k.upscaler_target_size[1] = k.max_render_size[1] = k.interpolation_rect_size[1] = (int32_t)h;
    k.display_size_rcp[0] = 1.0f / w; k.display_size_rcp[1] = 1.0f / h; k.camera_near = near_; k.camera_far = far_;
    k.reset = reset;
    k.device_to_view_depth[0] = -q; k.device_to_view_depth[1] = q * fmin; k.device_to_view_depth[2] = 1.0f / (cot / aspect); k.device_to_view_depth[3] = 1.0f / cot;
    k.delta_time = 33.3f;
    k.distortion_field_size[0] = k.distortion_field_size[1] = 1;
    // + 0,5: 1 / (1 / 640.f) pode sair 639,9999 e o int() do shader daria 79 blocos em vez de 80 (a diferença na UV é de 0,08 %)
    k.optical_flow_scale[0] = 1.0f / (c->of_e.width + 0.5f); k.optical_flow_scale[1] = 1.0f / (c->of_e.height + 0.5f); k.optical_flow_block_size = 8;   // como ffx_fsr3.cpp: o fluxo em pixels (do tamanho do fluxo), levado a UV
    k.num_instances = 1;
    k.min_max_luminance[1] = 1.0f;
    k.tan_half_fov = tanf(atanf(tanf(fov / 2) * aspect));
    k.motion_vector_scale[0] = k.motion_vector_scale[1] = 1.0f;
    // Com a câmera do jogo (vka_fgcam.c) e o quadro anterior dela: vetores de câmera e profundidade de verdade, com as constantes da projeção do jogo
    // (perspectiva estilo GL de plano longe infinito; a profundidade que o passe grava é a invertida infinita, como vka_fsr3.c configura o upscaler)
    const int cam = c->cam_depth && c->have_prev_vp && c->fi_valid;
    const uint32_t k_mv = base + 3 * SLOT;
    if (cam) {
        const float *P = c->cam_proj, cnear = P[3] / (P[2] - 1.0f), ccot = P[1], caspect = P[1] / P[0];
        k.camera_near = cnear; k.camera_far = 25000.0f;
        k.device_to_view_depth[0] = -1.0f * (0.0f + FLT_EPSILON); k.device_to_view_depth[1] = cnear;
        k.device_to_view_depth[2] = 1.0f / (ccot / caspect); k.device_to_view_depth[3] = 1.0f / ccot;
        k.tan_half_fov = tanf(atanf((1.0f / ccot) * caspect));
        struct { float inv_view[12], prev_vp[16], proj[4], misc[4], near_[4]; } mk = {0};
        memcpy(mk.inv_view, c->cam_inv_view, sizeof mk.inv_view); memcpy(mk.prev_vp, c->prev_vp, sizeof mk.prev_vp); memcpy(mk.proj, P, 4 * sizeof(float));
        mk.misc[0] = P[4]; mk.misc[1] = (float)VKA_ENV("DM_FSR3FG_MV_NDC", 0); mk.misc[2] = (float)VKA_ENV("DM_FSR3FG_MV_YUP", 1); mk.misc[3] = (float)VKA_ENV("DM_FSR3FG_MV_DFLIP", 0);
        mk.near_[0] = cnear;
        memcpy(G.ubo_map + k_mv, &mk, sizeof mk);
    }
    memcpy(G.ubo_map + k_fi, &k, sizeof k);
    uint32_t ggx, ggy, igx, igy;
    fi_pyr gp = spd_setup(w, h, &ggx, &ggy), ip = spd_setup(w, h, &igx, &igy);
    memcpy(G.ubo_map + k_gpyr, &gp, sizeof gp); memcpy(G.ubo_map + k_ipyr, &ip, sizeof ip);

    const VkImageView cur = c->in_rgba[count & 1].view, prev = c->in_rgba[(count + 1) & 1].view, out = c->fi_out.view;
    VkImageView pyr[PYR_VIEWS];
    for (int i = 0; i < PYR_VIEWS; i++) pyr[i] = c->pyr_lv[(uint32_t)i < c->pyr_levels ? (uint32_t)i : c->pyr_levels - 1];
    const uint32_t rx = dc(w, 8), ry = dc(h, 8), ofx_ = dc(c->lvl[0].width, 8), ofy_ = dc(c->lvl[0].height, 8);
    g_pass_buf = c->counters;
    vka_barrier(cb);   // o fluxo óptico (shared) e a cópia do quadro, antes
    // Sem par válido (o primeiro quadro, ou depois de um pulo, um engasgo ou uma troca de cadeia): o quadro gerado é o atual, e a interpolação recomeça no próximo.
    // Antes saía o "reset" do SDK (só o passe de interpolação, com os campos zerados), uma imagem crua que piscava
    if (!c->fi_valid && !VKA_ENV("DM_FSR3FG_RESET", 0)) {
        VkImageCopy cc = {{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {w, h, 1}};
        vk.vkCmdCopyImage(cb, c->in_rgba[count & 1].img, VK_IMAGE_LAYOUT_GENERAL, c->fi_out.img, VK_IMAGE_LAYOUT_GENERAL, 1, &cc);
        vka_barrier(cb);
        { VkImageView v[] = {c->fi_out.view, c->out_views[0], c->in_rgba[count & 1].view, c->scd_out.view}; pass(cb, P_ALPHA, v, 0, 0, rx, ry, 1); }
        c->fi_valid = 1; c->restarts++;
        VkImageCopy cp = {{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {w, h, 1}};
        if (ngen > 1) vka_barrier(cb);
        for (size_t i = 1; i < ngen && i < c->gens; i++) vk.vkCmdCopyImage(cb, c->outs[0], VK_IMAGE_LAYOUT_GENERAL, c->outs[i], VK_IMAGE_LAYOUT_GENERAL, 1, &cp);
        return;
    }
    { VkImageView v[] = {c->scd_out.view, c->gmvx.view, c->gmvy.view, c->ofx.view, c->ofy.view, c->diso.view}; pass(cb, P_FI_SETUP, v, k_fi, 0, rx, ry, 1); }
    if (!reset) {
        // Com vetores do jogo zerados e profundidade constante (o Ocarina não os entrega), três preparações não mudam nada (DM_FSR3FG_FULL=1 as roda, para A/B e
        // para quando houver vetores e profundidade de verdade):
        //  - reconstruct_previous_depth: atomicMax de 0 sobre 0, recon_interp continua 0;
        //  - a pirâmide do campo do jogo: o campo do jogo tem entrada válida em todo pixel (vetor zero), e LoadInpaintedGameFieldMv nunca a lê;
        //  - a máscara de desoclusão: com a profundidade toda igual, ComputeDepthClip dá 0 e a máscara sai (1, 1) em todo pixel. Ela vira um preenchimento com
        //    (1, 1): só pular o passe deixaria a máscara (0, 0) do setup, e a interpolação tomaria tudo por desocluído (peso de inpainting 1 na tela toda)
        const int full = VKA_ENV("DM_FSR3FG_FULL", 0) || cam;
        if (cam) {   // os vetores de câmera crus, depois o reconstruct_and_dilate do SDK: vetores e profundidade dilatados e a profundidade reconstruída do quadro anterior
            { VkImageView v[] = {c->cam_depth, c->mv_raw.view, c->depth_raw.view}; pass(cb, P_MV, v, k_mv, 0, rx, ry, 1); }
            clear(cb, &c->recon_prev);
            vka_barrier(cb);
            { VkImageView v[] = {c->mv_raw.view, c->depth_raw.view, c->recon_prev.view, c->dmv.view, c->ddepth.view}; pass(cb, P_FI_RD, v, k_fi, 0, rx, ry, 1); }
        } else if (c->cam_used) {   // a câmera sumiu: sem vetores e profundidade velhos do último quadro que a teve
            clear(cb, &c->dmv); clear(cb, &c->ddepth); clear(cb, &c->recon_prev);
            vka_barrier(cb);
        }
        c->cam_used = cam;
        if (full) {
            clear(cb, &c->recon_interp);
            vka_barrier(cb);
            { VkImageView v[] = {c->dmv.view, c->ddepth.view, cur, c->distortion.view, c->recon_interp.view}; pass(cb, P_FI_RPD, v, k_fi, 0, rx, ry, 1); }
        }
        { VkImageView v[] = {c->dmv.view, c->ddepth.view, prev, cur, c->distortion.view, c->gmvx.view, c->gmvy.view}; pass(cb, P_FI_GMV, v, k_fi, 0, rx, ry, 1); }
        if (full && !(skip & 2)) { VkImageView v[2 + PYR_VIEWS] = {c->gmvx.view, c->gmvy.view}; memcpy(v + 2, pyr, sizeof pyr); pass(cb, P_FI_GPYR, v, k_fi, k_gpyr, ggx, ggy, 1); }
        { VkImageView v[] = {c->vec.view, c->confidence.view, c->ddepth.view, prev, cur, c->ofx.view, c->ofy.view}; pass(cb, P_FI_OFV, v, k_fi, 0, ofx_, ofy_, 1); }
        if (full && !(skip & 1)) { VkImageView v[] = {c->gmvx.view, c->gmvy.view, c->recon_prev.view, c->ddepth.view, c->recon_interp.view, c->pyr_view, c->distortion.view, c->diso.view};
          pass(cb, P_FI_DISO, v, k_fi, 0, rx, ry, 1); }
        else if (!full) {
            VkClearColorValue one = {{1.0f, 1.0f, 0.0f, 0.0f}};
            VkImageSubresourceRange all = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vk.vkCmdClearColorImage(cb, c->diso.img, VK_IMAGE_LAYOUT_GENERAL, &one, 1, &all);
            vka_barrier(cb);
        }
    }
    { VkImageView v[] = {c->gmvx.view, c->gmvy.view, c->ofx.view, c->ofy.view, prev, cur, c->diso.view, c->pyr_view, out}; pass(cb, P_FI_INTERP, v, k_fi, 0, rx, ry, 1); }
    if (!(skip & 4)) {
        { VkImageView v[1 + PYR_VIEWS] = {out}; memcpy(v + 1, pyr, sizeof pyr); pass(cb, P_FI_IPYR, v, k_fi, k_ipyr, igx, igy, 1); }
        { VkImageView v[] = {c->scd_out.view, c->pyr_view, cur, cur, out}; pass(cb, P_FI_INPAINT, v, k_fi, 0, rx, ry, 1); }
    }
    if (skip & 8) {
        VkImageCopy cc = {{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {w, h, 1}};
        vka_barrier(cb); vk.vkCmdCopyImage(cb, c->in_rgba[count & 1].img, VK_IMAGE_LAYOUT_GENERAL, c->fi_out.img, VK_IMAGE_LAYOUT_GENERAL, 1, &cc); vka_barrier(cb);
    }
    // O alfa da saída a 1 (o SDK grava nele o peso do inpainting: um quadro gerado transparente aparecia preto na tela)
    { VkImageView v[] = {out, c->out_views[0], cur, c->scd_out.view}; pass(cb, P_ALPHA, v, 0, 0, rx, ry, 1); }
    c->fi_valid = 1;
    // x3 / x4: as outras saídas repetem o quadro do meio
    VkImageCopy cp = {{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {w, h, 1}};
    if (ngen > 1) vka_barrier(cb);
    for (size_t i = 1; i < ngen && i < c->gens; i++) vk.vkCmdCopyImage(cb, c->outs[0], VK_IMAGE_LAYOUT_GENERAL, c->outs[i], VK_IMAGE_LAYOUT_GENERAL, 1, &cp);
}
#endif
