#!/usr/bin/env python3
"""Confere a tabela de bindings de vka_fsr3fg.c (g_kinds) contra o SPIR-V que o app embute (dm/gfx/vk_android/fsr3fg/*.h).

Cada passe tem uma string de tipos, um caractere por número de binding: T imagem amostrada, I imagem de armazenamento, U bloco uniforme,
B storage buffer, - número que o shader não declara. Os passes da interpolação ainda têm o sampler no binding 1000. Um tipo trocado ou um
número deslocado faz o driver ler a imagem errada sem nenhum erro visível; este teste pega isso antes do celular.

Regras: todo binding que o shader declara tem de existir na tabela com o mesmo tipo; a tabela pode ter bindings que o shader otimizado
(glslc -O) descartou, nunca o contrário. Precisa de spirv-dis no PATH.
Uso: python3 dm/tools/tests/test_fsr3fg_bindings.py"""
import os, re, subprocess, sys, tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
SRC = os.path.join(ROOT, 'dm', 'gfx', 'vk_android', 'vka_fsr3fg.c')
HDR = os.path.join(ROOT, 'dm', 'gfx', 'vk_android', 'fsr3fg')


def c_tables(src):
    # g_kinds: as strings de cada passe (com a concatenação de literais do C); g_code: os símbolos SPIR-V na mesma ordem
    kinds_txt = re.search(r'g_kinds\[P_N\]\s*=\s*\{(.*?)\};', src, re.S).group(1)
    kinds = []
    for item in re.split(r',\s*(?=")', kinds_txt.strip()):
        kinds.append(''.join(re.findall(r'"([^"]*)"', item)))
    code_txt = re.search(r'g_code\[P_N\]\s*=\s*\{(.*?)\n\};', src, re.S).group(1)
    syms = re.findall(r'\{(FSR3FG_[A-Z0-9_]+_SPV),', code_txt)
    return kinds, syms


def spv_words(sym):
    name = sym[len('FSR3FG_'):-len('_SPV')].lower() + '.h'
    txt = open(os.path.join(HDR, name)).read()
    body = txt[txt.index('{') + 1:txt.rindex('}')]
    return [int(x, 16) for x in re.findall(r'0x([0-9a-fA-F]+)', body)]


def reflect(words):
    with tempfile.NamedTemporaryFile(suffix='.spv', delete=False) as f:
        f.write(b''.join(w.to_bytes(4, 'little') for w in words))
        path = f.name
    try:
        d = subprocess.run(['spirv-dis', '--raw-id', path], capture_output=True, text=True, check=True).stdout
    finally:
        os.remove(path)
    binding = {i: int(b) for i, b in re.findall(r'OpDecorate %(\d+) Binding (\d+)', d)}
    types = {}
    for line in d.splitlines():
        m = re.match(r'\s*%(\d+) = (Op\w+)(.*)', line)
        if m:
            types[m.group(1)] = (m.group(2), m.group(3).split())
    block = set(re.findall(r'OpDecorate %(\d+) Block', d)) | set(re.findall(r'OpDecorate %(\d+) BufferBlock', d))
    out = {}
    for var, b in binding.items():
        op, args = types[var]
        assert op == 'OpVariable', (var, op)
        ptr = types[args[0].lstrip('%')]
        storage, pointee = ptr[1][0], ptr[1][1].lstrip('%')
        t = types[pointee]
        if t[0] == 'OpTypeSampler':
            k = 'S'
        elif t[0] == 'OpTypeImage':
            k = 'I' if t[1][5] == '2' else 'T'   # Sampled = 2: imagem de armazenamento
        elif storage == 'StorageBuffer' or pointee in block and 'BufferBlock' in d and storage == 'Uniform' and f'OpDecorate %{pointee} BufferBlock' in d:
            k = 'B'
        elif storage == 'Uniform':
            k = 'U'
        else:
            k = '?'
        out[b] = k
    return out


def c_offsets(src, name):
    # Os deslocamentos de cada campo do struct do C, compilando o typedef dele com o cc do sistema
    end = re.search(r'\}\s*%s;' % name, src).start()                 # o fim deste struct
    start = src.rindex('typedef struct {', 0, end) + len('typedef struct {')   # e o começo mais próximo antes dele (não o primeiro do arquivo)
    body = src[start:end]
    fields = []
    for decl in body.split(';'):
        decl = decl.strip()
        if not decl or decl.startswith('//'):
            continue
        decl = re.sub(r'//.*', '', decl).strip()
        m = re.match(r'(?:\w+\s+)+?(\w[\w\[\]0-9, ]*)$', decl)
        names = [re.sub(r'\[.*', '', x).strip() for x in decl.split(None, 1)[1].split(',')]
        fields += names
    prog = '#include <stdint.h>\n#include <stddef.h>\n#include <stdio.h>\ntypedef struct {%s} %s;\nint main(void){%s return 0;}\n' % (
        body, name, ''.join('printf("%%zu\\n", offsetof(%s, %s));' % (name, f) for f in fields))
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, 'o.c'), 'w').write(prog)
        subprocess.run(['cc', '-o', os.path.join(d, 'o'), os.path.join(d, 'o.c')], check=True)
        out = subprocess.run([os.path.join(d, 'o')], capture_output=True, text=True, check=True).stdout.split()
    return list(zip(fields, map(int, out)))


def spv_block_offsets(words, binding):
    # Os deslocamentos dos membros do bloco uniforme no número de binding dado (o -O apaga os nomes; o binding fica)
    with tempfile.NamedTemporaryFile(suffix='.spv', delete=False) as f:
        f.write(b''.join(w.to_bytes(4, 'little') for w in words))
        path = f.name
    try:
        d = subprocess.run(['spirv-dis', '--raw-id', path], capture_output=True, text=True, check=True).stdout
    finally:
        os.remove(path)
    var = [v for v, b in re.findall(r'OpDecorate %(\d+) Binding (\d+)', d) if int(b) == binding]
    if not var:
        return None
    ptr = re.search(r'%' + var[0] + r' = OpVariable %(\d+)', d).group(1)
    struct = re.search(r'%' + ptr + r' = OpTypePointer \w+ %(\d+)', d).group(1)
    offs = sorted((int(m), int(o)) for m, o in re.findall(r'OpMemberDecorate %' + struct + r' (\d+) Offset (\d+)', d))
    return [o for _, o in offs]


def check_blocks(src):
    # (struct do C, bloco no shader, um passe que o declara com todos os membros)
    # (struct do C, nome do bloco no shader, um passe que o usa, o binding dele nesse passe; docs/fsr3fg/bindings.txt)
    cases = [('of_consts', 'cbOF', 'FSR3FG_OF_SEARCH_SPV', 4), ('of_spd', 'cbOF_SPD', 'FSR3FG_OF_LUMINANCE_PYRAMID_SPV', 8),
             ('fi_consts', 'cbFI', 'FSR3FG_FI_INTERPOLATION_SPV', 10), ('fi_pyr', 'cbInpaintingPyramid', 'FSR3FG_FI_INPAINTING_PYRAMID_SPV', 16)]
    bad = 0
    for cname, bname, sym, binding in cases:
        c = c_offsets(src, cname)
        sp = spv_block_offsets(spv_words(sym), binding)
        if sp is None:
            print('ok    %-10s %s: o shader otimizado não lê este bloco (nada a conferir)' % (cname, bname)); continue
        # Os membros do shader são escalares ou vetores; os do C podem ser arrays de escalares: compara cada início de membro do shader com algum campo do C
        starts = {o for _, o in c}
        miss = [o for o in sp if o not in starts]
        if miss:
            bad += 1; print('FALHA %-10s %s: membros do shader em %s sem campo do C no mesmo deslocamento (C: %s)' % (cname, bname, miss, c))
        else:
            print('ok    %-10s %s: %d membros nos mesmos deslocamentos' % (cname, bname, len(sp)))
    return bad


def check_ubo_order(src, kinds):
    """O 1º bloco uniforme de cada passe é o argumento ubo_off de pass(), o 2º é ubo2_off. A escolha tem de contar só os 'U': com o contador
    de buffers (que inclui o 'B'), fi setup / fi interpolation / as pirâmides ligavam o cbFI no deslocamento errado (0, outra entrada do anel)."""
    body = src[src.index('static void pass('):]
    body = body[:body.index('\n}\n')]
    sel = re.search(r'\{G\.ubo,\s*(\w+)\+\+\s*==\s*0\s*\?\s*ubo_off\s*:\s*ubo2_off', body)
    affected = [i for i, k in enumerate(kinds) if 'B' in k and 'U' in k and k.index('B') < k.index('U')]
    if not sel or sel.group(1) == 'nb':
        print('FALHA ubo order: pass() escolhe ubo_off / ubo2_off por um contador que inclui o storage buffer (%d passes com B antes de U)' % len(affected))
        return 1
    print('ok    ubo order: pass() conta os blocos uniformes à parte (%s), %d passes com B antes de U' % (sel.group(1), len(affected)))
    return 0


def main():
    src = open(SRC).read()
    kinds, syms = c_tables(src)
    fi_first = syms.index('FSR3FG_FI_SETUP_SPV')
    if len(kinds) != len(syms):
        print('FALHA: g_kinds tem %d passes e g_code %d' % (len(kinds), len(syms)))
        return 1
    bad = 0
    for p, (k, sym) in enumerate(zip(kinds, syms)):
        shader = reflect(spv_words(sym))
        table = {i: ch for i, ch in enumerate(k) if ch != '-'}
        if p >= fi_first:
            table[1000] = 'S'
        errs = []
        for b, t in sorted(shader.items()):
            if b not in table:
                errs.append('binding %d (%s) no shader, ausente da tabela' % (b, t))
            elif table[b] != t:
                errs.append('binding %d: tabela %s, shader %s' % (b, table[b], t))
        name = sym[len('FSR3FG_'):-len('_SPV')].lower()
        if errs:
            bad += 1
            print('FALHA %-42s %s' % (name, '; '.join(errs)))
        else:
            extra = sorted(set(table) - set(shader))
            print('ok    %-42s %d bindings%s' % (name, len(shader), (', sobram na tabela %s (descartados pelo -O)' % extra) if extra else ''))
    print('%d passes, %d com erro' % (len(kinds), bad))
    bad += check_blocks(src)
    bad += check_ubo_order(src, kinds)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
