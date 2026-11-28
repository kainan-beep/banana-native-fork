#!/usr/bin/env python3
"""Gera o SPIR-V do frame generation do FSR 3 (fluxo óptico + interpolação) em dm/gfx/vk_android/fsr3fg/*.h, a partir do FidelityFX SDK da AMD (MIT), sem modificar os shaders.
O SDK é fixado na tag v1.1.4 (o mesmo commit de dm/tools/fsr3_shaders.py); os passes GLSL de sdk/src/backends/vk/shaders/{opticalflow,frameinterpolation} são compilados
com glslc contra os headers de GPU do SDK (sdk/include/FidelityFX/gpu), com um conjunto único de defines (FLAGS). Alvo SPIR-V 1.3 (vulkan1.1), como o upscaler.
Uso: fsr3fg_shaders.py [--sdk DIR] [--glslc PATH] [--out DIR]
  --sdk    um checkout do FidelityFX-SDK em SDK_COMMIT (padrão: baixa só as pastas necessárias desse commit com git, num diretório temporário)
  --glslc  o binário glslc (padrão: do PATH)
  --out    onde os headers vão (padrão: dm/gfx/vk_android/fsr3fg)"""
import argparse, os, shutil, subprocess, sys, tempfile

SDK_URL = 'https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK.git'
SDK_TAG = 'v1.1.4'
SDK_COMMIT = 'c6efa6bf7f2027b3ec94f28578bb5965eabb9e55'
GPU_DIR = 'sdk/include/FidelityFX/gpu'
PASS_DIRS = ('sdk/src/backends/vk/shaders/opticalflow', 'sdk/src/backends/vk/shaders/frameinterpolation')

# Sem meia precisão (o Adreno tem FP16, mas o upscaler do projeto também roda sem ela: um caminho só para validar);
# cor HDR na entrada do fluxo óptico (a imagem da janela é lida como linear); profundidade invertida; vetores do jogo em resolução de render, sem jitter
FLAGS = [
    '-DFFX_GPU=1', '-DFFX_GLSL=1', '-DFFX_HALF=0',
    '-DFFX_OPTICALFLOW_OPTION_HDR_COLOR_INPUT=0',
    '-DFFX_FRAMEINTERPOLATION_OPTION_INVERTED_DEPTH=1',
    '-DFFX_FRAMEINTERPOLATION_OPTION_LOW_RES_MOTION_VECTORS=1',
    '-DFFX_FRAMEINTERPOLATION_OPTION_JITTER_MOTION_VECTORS=0',
]
# (nome do header, pasta 0 = opticalflow / 1 = frameinterpolation, arquivo do passe sem extensão)
PASSES = [
    ('of_prepare_luma', 0, 'ffx_opticalflow_prepare_luma_pass'),
    ('of_luminance_pyramid', 0, 'ffx_opticalflow_compute_luminance_pyramid_pass'),
    ('of_scd_histogram', 0, 'ffx_opticalflow_generate_scd_histogram_pass'),
    ('of_scd_divergence', 0, 'ffx_opticalflow_compute_scd_divergence_pass'),
    ('of_search', 0, 'ffx_opticalflow_compute_optical_flow_advanced_pass_v5'),
    ('of_filter', 0, 'ffx_opticalflow_filter_optical_flow_pass_v5'),
    ('of_scale', 0, 'ffx_opticalflow_scale_optical_flow_advanced_pass_v5'),
    ('fi_setup', 1, 'ffx_frameinterpolation_setup_pass'),
    ('fi_reconstruct_and_dilate', 1, 'ffx_frameinterpolation_reconstruct_and_dilate_pass'),
    ('fi_reconstruct_previous_depth', 1, 'ffx_frameinterpolation_reconstruct_previous_depth_pass'),
    ('fi_game_motion_vector_field', 1, 'ffx_frameinterpolation_game_motion_vector_field_pass'),
    ('fi_optical_flow_vector_field', 1, 'ffx_frameinterpolation_optical_flow_vector_field_pass'),
    ('fi_disocclusion_mask', 1, 'ffx_frameinterpolation_disocclusion_mask_pass'),
    ('fi_interpolation', 1, 'ffx_frameinterpolation_pass'),
    ('fi_inpainting_pyramid', 1, 'ffx_frameinterpolation_compute_inpainting_pyramid_pass'),
    ('fi_game_vector_field_inpainting_pyramid', 1, 'ffx_frameinterpolation_compute_game_vector_field_inpainting_pyramid_pass'),
    ('fi_inpainting', 1, 'ffx_frameinterpolation_inpainting_pass'),
    ('fi_debug_view', 1, 'ffx_frameinterpolation_debug_view_pass'),
]


def fetch_sdk(dest):
    def git(*a):
        subprocess.run(['git', *a], cwd=dest, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    os.makedirs(dest, exist_ok=True)
    git('init', '-q')
    git('remote', 'add', 'origin', SDK_URL)
    git('config', 'core.sparseCheckout', 'true')
    with open(os.path.join(dest, '.git', 'info', 'sparse-checkout'), 'w') as f:
        f.write('\n'.join([GPU_DIR, *PASS_DIRS]) + '\n')
    git('fetch', '--depth', '1', 'origin', SDK_COMMIT)
    git('checkout', '-q', 'FETCH_HEAD')


def header(name, words):
    sym = 'FSR3FG_' + name.upper() + '_SPV'
    lines = ['// Gerado por dm/tools/fsr3fg_shaders.py a partir do FidelityFX SDK %s (MIT): não edite à mão' % SDK_TAG,
             '#include <stdint.h>', 'static const uint32_t %s[] = {' % sym]
    for i in range(0, len(words), 8):
        lines.append('    ' + ','.join('0x%08x' % w for w in words[i:i + 8]) + ',')
    lines.append('};')
    return '\n'.join(lines) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sdk')
    ap.add_argument('--glslc', default=shutil.which('glslc'))
    ap.add_argument('--out', default=os.path.join(os.path.dirname(__file__), '..', 'gfx', 'vk_android', 'fsr3fg'))
    a = ap.parse_args()
    if not a.glslc:
        sys.exit('glslc não encontrado: instale o shaderc ou use o do NDK (--glslc)')
    tmp = None
    sdk = a.sdk
    if not sdk:
        tmp = tempfile.mkdtemp(prefix='ffx-sdk-')
        sdk = tmp
        fetch_sdk(sdk)
    try:
        os.makedirs(a.out, exist_ok=True)
        gpu = os.path.join(sdk, GPU_DIR)
        for name, d, src in PASSES:
            path = os.path.join(sdk, PASS_DIRS[d], src + '.glsl')
            spv = os.path.join(a.out, name + '.spv.tmp')
            cmd = [a.glslc, '-fshader-stage=compute', '--target-env=vulkan1.1', '-O',
                   '-I' + gpu, '-I' + os.path.join(gpu, 'opticalflow'), '-I' + os.path.join(gpu, 'frameinterpolation'),
                   *FLAGS, path, '-o', spv]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                sys.exit('falhou %s:\n%s' % (name, r.stderr))
            with open(spv, 'rb') as f:
                data = f.read()
            os.remove(spv)
            if len(data) % 4:
                sys.exit('%s: SPIR-V com tamanho que não é múltiplo de 4' % name)
            words = [int.from_bytes(data[i:i + 4], 'little') for i in range(0, len(data), 4)]
            with open(os.path.join(a.out, name + '.h'), 'w') as f:
                f.write(header(name, words))
            print('%-42s %6d palavras' % (name, len(words)))
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    main()
