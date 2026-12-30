#!/usr/bin/env python3
"""Convert the GSQ-RCO Hy4.1 GGUF main model into the Hy4 INFER checkpoint layout.

Main text weights come from the GGUF. Vision, DFly and the four giant Engram
tables are taken unchanged from the existing INT4 checkpoint. Non-expert
weights are emitted in the exact legacy tensor layout/dtype expected by the
engine. Expert tensors remain in the original GGUF; only offsets are indexed.
"""
import argparse, json, os, re, shutil, struct, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_quant import dequant_rows, fp8_block_quant, f32_to_bf16, bf16_to_f32

if os.environ.get('GGUF_PY'):
    sys.path.insert(0, os.environ['GGUF_PY'])
import gguf

FP8_SCALE_SUFFIX = '.weight_scale'

def load_old_manifest(old_dir):
    old = Path(old_dir)
    idx = json.loads((old / 'model.safetensors.index.json').read_text())
    wm = idx['weight_map']
    tensors = {}
    for shard in sorted(set(wm.values())):
        p = old / shard
        with open(p, 'rb') as f:
            n = struct.unpack('<Q', f.read(8))[0]
            h = json.loads(f.read(n))
        base = 8 + n
        for name, v in h.items():
            if name == '__metadata__':
                continue
            assert wm[name] == shard, (name, shard, wm.get(name))
            s, e = v['data_offsets']
            tensors[name] = dict(shard=shard, dtype=v['dtype'], shape=tuple(v['shape']),
                                 offset=base + s, size=e - s)
    return tensors, idx

def write_safetensors_header(f, specs):
    hdr = {}
    pos = 0
    for name, dtype, shape, size, _ in specs:
        hdr[name] = dict(dtype=dtype, shape=list(shape), data_offsets=[pos, pos + size])
        pos += size
    raw = json.dumps(hdr, separators=(',', ':')).encode()
    pad = (-(8 + len(raw))) % 32
    raw += b' ' * pad
    f.write(struct.pack('<Q', len(raw)))
    f.write(raw)
    return 8 + len(raw), pos

class ShardWriter:
    def __init__(self, out_dir, max_bytes=1600*1024*1024):
        self.out_dir = Path(out_dir)
        self.max_bytes = max_bytes
        self.weight_map = {}
        self.total = 0
        self.pending = []
        self.seq = 0
        self.open_f = None
        self.header_len = 0
        self.cur_size = 0
        self.cur_name = None
    def add(self, name, dtype, shape, size, producer, extra=()):
        # producer(f, data_start) writes exactly size bytes; producer_next writes extras after it
        self.pending.append((name, dtype, shape, size, producer, extra))
        if self.pending and sum(x[3] for x in self.pending) >= self.max_bytes:
            self.flush()
    def flush(self):
        if not self.pending:
            return
        specs = []
        for name, dtype, shape, size, producer, extra in self.pending:
            specs.append((name, dtype, shape, size, producer))
            for en, ed, es, esize, eprod in extra:
                specs.append((en, ed, es, esize, eprod))
        self.seq += 1
        shard_name = f'hy4-main-{self.seq:04d}.safetensors'
        path = self.out_dir / shard_name
        f = open(path, 'wb')
        try:
            start_data, total = write_safetensors_header(f, specs)
            offset = start_data
            for name, dtype, shape, size, producer in specs:
                f.seek(offset)
                wrote = producer(f, offset)
                if wrote != size:
                    raise RuntimeError(f'producer size mismatch {name}: {wrote} != {size}')
                self.weight_map[name] = shard_name
                offset += size
            assert offset == start_data + total
            assert f.tell() <= start_data + total
            f.truncate(start_data + total)
        finally:
            f.close()
        self.total += total
        self.pending = []
    def close(self):
        self.flush()

def old_tensor_copy(old_dir, info):
    path = Path(old_dir) / info['shard']
    def producer(f, off):
        remaining = info['size']
        with open(path, 'rb') as src:
            src.seek(info['offset'])
            while remaining:
                b = src.read(min(16*1024*1024, remaining))
                if not b:
                    raise EOFError(path)
                f.write(b)
                remaining -= len(b)
        return info['size']
    return producer

def src_flat(t):
    # gguf reader tensor data are contiguous in memory/file order
    return np.asarray(t.data).reshape(-1).view(np.uint8)

def gguf_rows(t):
    cols = int(t.shape[0])
    rows = 1
    for d in t.shape[1:]:
        rows *= int(d)
    rb = t.n_bytes // rows
    return rows, cols, rb

def convert_simple_source(t, target_dtype, target_shape, chunk=1024):
    """Return (size, producer) converting one GGUF tensor to BF16/F32 target."""
    rows, cols, rb = gguf_rows(t)
    flat = src_flat(t)
    qtype = t.tensor_type.name
    if target_dtype == 'BF16':
        size = rows * cols * 2
        def producer(f, off):
            done = 0
            if qtype == 'BF16':
                if int(np.prod(target_shape)) != rows * cols or flat.size != size:
                    raise ValueError(f'invalid BF16 tensor: {t.name}')
                return f.write(memoryview(flat))
            for r0 in range(0, rows, chunk):
                r1 = min(rows, r0 + chunk)
                if qtype == 'BF16':
                    x = bf16_to_f32(flat[r0*rb:r1*rb].view('<u2')).reshape(r1-r0, cols)
                elif qtype == 'F32':
                    x = flat[r0*rb:r1*rb].view('<f4').astype(np.float32).reshape(r1-r0, cols)
                else:
                    x = dequant_rows(flat[r0*rb:r1*rb], qtype, r1-r0, cols)
                b = f32_to_bf16(x).tobytes(); f.write(b); done += len(b)
            return done
        return size, producer
    if target_dtype == 'F32':
        size = rows * cols * 4
        def producer(f, off):
            done = 0
            for r0 in range(0, rows, chunk):
                r1 = min(rows, r0 + chunk)
                if qtype == 'F32':
                    b = flat[r0*rb:r1*rb].tobytes()
                elif qtype == 'BF16':
                    b = bf16_to_f32(flat[r0*rb:r1*rb].view('<u2')).reshape(r1-r0, cols).astype(np.float32).tobytes()
                else:
                    b = dequant_rows(flat[r0*rb:r1*rb], qtype, r1-r0, cols).tobytes()
                f.write(b); done += len(b)
            return done
        return size, producer
    raise ValueError(target_dtype)

def convert_fp8(t, old_shape):
    rows, cols, rb = gguf_rows(t)
    assert tuple(old_shape) == (rows, cols), (t.name, old_shape, (rows, cols))
    flat = src_flat(t)
    qtype = t.tensor_type.name
    codes = bytearray()
    scales = []
    for r0 in range(0, rows, 128):
        r1 = r0 + 128
        x = dequant_rows(flat[r0*rb:r1*rb], qtype, 128, cols) if qtype not in ('F32','BF16') else (
            flat[r0*rb:r1*rb].view('<f4').astype(np.float32).reshape(128, cols) if qtype == 'F32' else bf16_to_f32(flat[r0*rb:r1*rb].view('<u2')).reshape(128, cols))
        c, s = fp8_block_quant(x)
        codes.extend(c.tobytes())
        scales.append(s)
    scales = np.concatenate(scales).astype(np.uint16)
    return bytes(codes), scales

def parse_old_main(name):
    if name.startswith('model.layers.'):
        m = re.match(r'^model\.layers\.(\d+)\.(.+)$', name)
        return int(m.group(1)), m.group(2)
    return None, name

def gguf_for(layer, rest):
    # simple name map, layer is int
    mapping = {
        'input_layernorm.weight': f'blk.{layer}.attn_norm.weight',
        'post_attention_layernorm.weight': f'blk.{layer}.ffn_norm.weight',
        'self_attn.post_proj_norm.weight': f'blk.{layer}.post_attention_norm.weight',
        'self_attn.q_a_proj.weight': f'blk.{layer}.attn_q_a.weight',
        'self_attn.q_a_layernorm.weight': f'blk.{layer}.attn_q_a_norm.weight',
        'self_attn.kv_a_proj_with_mqa.weight': f'blk.{layer}.attn_kv_a_mqa.weight',
        'self_attn.kv_a_layernorm.weight': f'blk.{layer}.attn_kv_a_norm.weight',
        'self_attn.q_b_proj.weight': f'blk.{layer}.attn_q_b.weight',
        'self_attn.linear_gate.weight': f'blk.{layer}.attn_gate.weight',
        'self_attn.o_proj.weight': f'blk.{layer}.attn_output.weight',
        'self_attn.learnable_sink_param': f'blk.{layer}.attn_sinks.weight',
        'self_attn.compressed_indexer.query_projection.weight': f'blk.{layer}.indexer.attn_q_b.weight',
        'self_attn.compressed_indexer.token_key_projection.weight': f'blk.{layer}.indexer.attn_k.weight',
        'self_attn.compressed_indexer.token_key_norm.weight': f'blk.{layer}.indexer.k_norm.weight',
        'self_attn.compressed_indexer.head_weight_projection.weight': f'blk.{layer}.indexer.proj.weight',
        'self_attn.compressed_indexer.key_gate_projection.weight': f'blk.{layer}.indexer_compressor_gate.weight',
        'self_attn.compressed_indexer.key_value_projection.weight': f'blk.{layer}.indexer_compressor_value.weight',
        'self_attn.compressed_indexer.key_norm.weight': f'blk.{layer}.indexer_compressor_norm.weight',
        'self_attn.compressed_indexer.intra_group_ape': f'blk.{layer}.indexer_compressor_ape.weight',
        'mlp.gate.weight': f'blk.{layer}.ffn_gate_inp.weight',
        'mlp.gate.e_score_correction_bias': f'blk.{layer}.exp_probs_b.bias',
        'mlp.routed_expert_down_proj.weight': f'blk.{layer}.ffn_routed_down.weight',
        'mlp.routed_expert_up_proj.weight': f'blk.{layer}.ffn_routed_up.weight',
        'mlp.shared_experts.gate_proj.weight': f'blk.{layer}.ffn_gate_shexp.weight',
        'mlp.shared_experts.up_proj.weight': f'blk.{layer}.ffn_up_shexp.weight',
        'mlp.shared_experts.down_proj.weight': f'blk.{layer}.ffn_down_shexp.weight',
        'mlp.gate_proj.weight': f'blk.{layer}.ffn_gate.weight',
        'mlp.up_proj.weight': f'blk.{layer}.ffn_up.weight',
        'mlp.down_proj.weight': f'blk.{layer}.ffn_down.weight',
        'mlp.post_fc2_norm.weight': f'blk.{layer}.post_ffw_norm.weight',
        'mlp.combine_output_norm.weight': f'blk.{layer}.post_ffw_norm.weight',
        'hc_attn_layer.hc_pre.hc_fn': f'blk.{layer}.hc_attn_fn.weight',
        'hc_attn_layer.hc_pre.hc_base': f'blk.{layer}.hc_attn_base.weight',
        'hc_attn_layer.hc_pre.hc_scale': f'blk.{layer}.hc_attn_scale.weight',
        'hc_mlp_layer.hc_pre.hc_fn': f'blk.{layer}.hc_ffn_fn.weight',
        'hc_mlp_layer.hc_pre.hc_base': f'blk.{layer}.hc_ffn_base.weight',
        'hc_mlp_layer.hc_pre.hc_scale': f'blk.{layer}.hc_ffn_scale.weight',
    }
    if rest == 'model.embed_tokens.weight':
        return 'token_embd.weight'
    if rest == 'lm_head.weight':
        return 'output.weight'
    if rest == 'model.norm.weight':
        return 'output_norm.weight'
    if rest == 'model.hc_head.hc_head_fn':
        return 'output_hc_fn.weight'
    if rest == 'model.hc_head.hc_head_base':
        return 'output_hc_base.weight'
    if rest == 'model.hc_head.hc_head_scale':
        return 'output_hc_scale.weight'
    return mapping.get(rest)

def kv_b_producer(ts, layer, old_shape, target_dtype):
    assert target_dtype == 'BF16'
    h = old_shape[0] // 448
    assert old_shape == (h*448, 512)
    tk = ts[f'blk.{layer}.attn_k_b.weight']
    tv = ts[f'blk.{layer}.attn_v_b.weight']
    k = np.asarray(tk.data).reshape(-1).view('<u2').reshape(h, 512, 192)
    v = np.asarray(tv.data).reshape(-1).view('<u2').reshape(h, 256, 512)
    # old kv_b rows per head: K_nope rows (192, each 512 latent) then V rows (256, each 512 latent)
    out = np.empty((h, 448, 512), dtype=np.uint16)
    out[:, :192, :] = k.transpose(0, 2, 1)
    out[:, 192:, :] = v
    b = out.reshape(-1).tobytes()
    return len(b), (lambda f, off: (f.write(b), len(b))[1])

def make_non_expert_items(old, gguf_tensors, old_dir):
    """Yield specs (name,dtype,shape,size,producer,extra) for all non-expert tensors."""
    ts = gguf_tensors
    # collect main names
    main_names = []
    for name, info in old.items():
        if name.startswith('model.dfly_layers.') or name.startswith('vit.'):
            continue
        if '.engram_layer.' in name:
            continue
        if name.startswith('model.layers.'):
            rest = name.split('.', 3)[3]
            if rest.startswith('mlp.experts.'):
                continue
            if rest.endswith(FP8_SCALE_SUFFIX):
                continue
            main_names.append(name)
        else:
            if name in ('model.embed_tokens.weight', 'lm_head.weight', 'model.norm.weight',
                        'model.hc_head.hc_head_fn', 'model.hc_head.hc_head_base', 'model.hc_head.hc_head_scale'):
                main_names.append(name)
    main_names.sort()
    produced = set()
    for name in main_names:
        info = old[name]
        layer, rest = parse_old_main(name)
        if layer is not None and rest == 'self_attn.kv_b_proj.weight':
            size, prod = kv_b_producer(ts, layer, info['shape'], info['dtype'])
            yield (name, info['dtype'], info['shape'], size, prod, ())
            produced.add(name); continue
        src_name = gguf_for(layer, rest) if layer is not None else gguf_for(None, name)
        if src_name is None or src_name not in ts:
            raise KeyError(f'no GGUF source for {name} (src={src_name})')
        t = ts[src_name]
        if info['dtype'] == 'F8_E4M3':
            codes, scales = convert_fp8(t, info['shape'])
            sname = name + '_scale'
            sinfo = old[sname]
            # verify sizes
            def mk_codes(b):
                return lambda f, off: (f.write(b), len(b))[1]
            yield (name, 'F8_E4M3', info['shape'], len(codes), mk_codes(codes),
                   ((sname, 'BF16', sinfo['shape'], scales.nbytes, mk_codes(scales.tobytes())),))
            produced.add(name); produced.add(sname)
        elif info['dtype'] in ('BF16', 'F32'):
            # ensure row-major shape matches old shape's number of rows/cols where 2D
            rows, cols, rb = gguf_rows(t)
            if len(info['shape']) == 2:
                assert tuple(info['shape']) == (rows, cols), (name, info['shape'], (rows, cols), src_name)
            elif len(info['shape']) == 3:
                # old [out_h, ...] shapes may be transposed axis listing only; total elements same
                assert int(np.prod(info['shape'])) == rows * cols, (name, info['shape'], (rows, cols))
            size, prod = convert_simple_source(t, info['dtype'], info['shape'])
            yield (name, info['dtype'], info['shape'], size, prod, ())
            produced.add(name)
        else:
            raise ValueError((name, info['dtype']))
    # engravings + lookup table from GGUF/old
    for layer in runtime_engram_layers():
        pre = f'blk.{layer}.'
        opre = f'model.layers.{layer}.engram_layer.'
        kvname = pre + 'engram_kv.weight'
        kv = ts[kvname]
        assert kv.tensor_type.name == 'BF16'
        kvrows = 15360
        rowbytes = 1536 * 2
        flat = src_flat(kv)
        assert flat.size == kvrows * rowbytes
        for j in range(4):
            oname = opre + f'key_projs.{j}.weight'
            oinfo = old[oname]
            chunk = flat[j*3072*rowbytes:(j+1)*3072*rowbytes]
            yield (oname, 'BF16', oinfo['shape'], len(chunk), (lambda b: (lambda f, off: (f.write(b), len(b))[1]))(chunk.tobytes()), ())
        oname = opre + 'value_proj.weight'
        oinfo = old[oname]
        chunk = flat[4*3072*rowbytes:5*3072*rowbytes]
        yield (oname, 'BF16', oinfo['shape'], len(chunk), (lambda b: (lambda f, off: (f.write(b), len(b))[1]))(chunk.tobytes()), ())
        # biases: engram_kv_b F32 [3072,5] = 5 rows of 3072
        kb = ts[pre + 'engram_kv_b.weight']
        kbflat = src_flat(kb).view('<f4').reshape(5, 3072)
        for j in range(5):
            oname = opre + ('value_proj.bias' if j == 4 else f'key_projs.{j}.bias')
            oinfo = old[oname]
            b = f32_to_bf16(kbflat[j]).tobytes()
            yield (oname, 'BF16', oinfo['shape'], len(b), (lambda bb: (lambda f, off: (f.write(bb), len(bb))[1]))(b), ())
        # lookup per head norms [16,96] F32 -> 16 x BF16 [96]
        ln = ts[pre + 'engram_lookup_norm.weight']
        lnrow = src_flat(ln).view('<f4').reshape(16, 96)
        for j in range(16):
            oname = opre + f'lookup_per_head_norms.{j}.weight'
            oinfo = old[oname]
            b = f32_to_bf16(lnrow[j]).tobytes()
            yield (oname, 'BF16', oinfo['shape'], len(b), (lambda bb: (lambda f, off: (f.write(bb), len(bb))[1]))(b), ())
        # folded gate rows -> norm_query; norm_key = ones
        eg = ts[pre + 'engram_gate.weight']
        egrow = src_flat(eg).view('<f4').reshape(4, 3072)
        for j in range(4):
            oname = opre + f'norm_query.{j}.weight'
            oinfo = old[oname]
            b = f32_to_bf16(egrow[j]).tobytes()
            yield (oname, 'BF16', oinfo['shape'], len(b), (lambda bb: (lambda f, off: (f.write(bb), len(bb))[1]))(b), ())
            nkname = opre + f'norm_key.{j}.weight'
            nkinfo = old[nkname]
            ones = np.full(3072, 0x3f80, dtype=np.uint16).tobytes()
            yield (nkname, 'BF16', nkinfo['shape'], len(ones), (lambda bb: (lambda f, off: (f.write(bb), len(bb))[1]))(ones), ())
            scname = opre + f'unified_per_hc_scales.{j}'
            scinfo = old[scname]
            srow = src_flat(ts[pre + 'engram_hc_scale.weight']).view('<f4').reshape(4, 3072)[j]
            sb = f32_to_bf16(srow).tobytes()
            yield (scname, 'BF16', scinfo['shape'], len(sb), (lambda bb: (lambda f, off: (f.write(bb), len(bb))[1]))(sb), ())
        pgname = opre + 'unified_pre_gamma'
        pginfo = old[pgname]
        pgb = f32_to_bf16(src_flat(ts[pre + 'engram_pre_gamma.weight']).view('<f4')).tobytes()
        yield (pgname, 'BF16', pginfo['shape'], len(pgb), (lambda bb: (lambda f, off: (f.write(bb), len(bb))[1]))(pgb), ())
        lt = opre + 'lookup_table'
        ltinfo = old[lt]
        yield (lt, ltinfo['dtype'], ltinfo['shape'], ltinfo['size'], old_tensor_copy(old_dir, ltinfo), ())
    # aux raw tensors
    for name, info in sorted(old.items()):
        if name.startswith('model.dfly_layers.') or name.startswith('vit.'):
            yield (name, info['dtype'], info['shape'], info['size'], old_tensor_copy(old_dir, info), ())

def runtime_engram_layers():
    return (1, 11, 21, 31)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gguf', required=True)
    ap.add_argument('--old', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--index-only', action='store_true')
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    gguf_path = str(Path(args.gguf).resolve())
    t_start = time.monotonic()
    r = gguf.GGUFReader(gguf_path, 'r')
    ts = {t.name: t for t in r.tensors}
    old, _ = load_old_manifest(args.old)
    print(f'GGUF tensors={len(ts)} old tensors={len(old)}', flush=True)
    def is_old_expert(name):
        return name.startswith('model.layers.') and '.mlp.experts.' in name
    def is_giant(name):
        return name.endswith('multi_head_embedding.embedding.weight')
    old_dir = Path(args.old)
    if not args.index_only:
        # copy config/tokenizer metadata
        for fn in old_dir.iterdir():
            if fn.is_file() and not fn.name.endswith('.safetensors') and fn.name not in ('model.safetensors.index.json',):
                shutil.copy2(fn, out / fn.name)
        writer = ShardWriter(out)
        count = 0
        for spec in make_non_expert_items(old, ts, args.old):
            name, dtype, shape, size, prod, extra = spec
            writer.add(name, dtype, shape, size, prod, extra)
            count += 1
            if count % 20 == 0:
                print(f'non-expert tensors queued={count} elapsed={time.monotonic()-t_start:.1f}s', flush=True)
        writer.close()
        wm = dict(writer.weight_map)
        print(f'non-experts written shards={writer.seq} bytes={writer.total/1e9:.2f}GB elapsed={time.monotonic()-t_start:.1f}s', flush=True)
    else:
        wm = {}
        for p in sorted(out.glob('hy4-main-*.safetensors')):
            with open(p, 'rb') as f:
                n = struct.unpack('<Q', f.read(8))[0]
                h = json.loads(f.read(n))
            for name in h:
                if name == '__metadata__': continue
                wm[name] = p.name
    # Symlink giant Engram tables from the unmodified INT4 checkpoint.
    for name, info in old.items():
        if is_giant(name):
            new_shard = 'hy4-engram-' + info['shard']
            dst = out / new_shard
            source = (old_dir / info['shard']).resolve(strict=True)
            if not dst.exists() and not dst.is_symlink():
                os.symlink(source, dst)
            elif not dst.samefile(source):
                raise ValueError(f'unexpected Engram table: {dst}')
    # giant Engram tables
    total_size = 0
    for name, info in old.items():
        if is_giant(name):
            new_shard = 'hy4-engram-' + info['shard']
            wm[name] = new_shard
    expected = {name for name in old if not is_old_expert(name)}
    # verify weight map covers exactly all non-expert old tensor names
    if set(wm) != expected:
        missing = sorted(expected - set(wm))[:10]
        extra = sorted(set(wm) - expected)[:10]
        raise RuntimeError(f'tensor coverage mismatch missing={missing} extra={extra} counts {len(old)} {len(wm)}')
    for shard in sorted(set(wm.values())):
        p = out / shard
        with open(p, 'rb') as f:
            n = struct.unpack('<Q', f.read(8))[0]
            h = json.loads(f.read(n))
        for name, v in h.items():
            if name == '__metadata__': continue
            if wm.get(name) != shard:
                raise RuntimeError(f'header/index mismatch {name} in {shard}')
            total_size += v['data_offsets'][1] - v['data_offsets'][0]
    idx = {'metadata': {'total_size': total_size}, 'weight_map': wm}
    (out / 'model.safetensors.index.json').write_text(json.dumps(idx, indent=1))
    # Compact native expert manifest: offsets point directly into the original
    # GGUF tensor payloads. No dequantization or conversion is performed here.
    manifest = {'gguf': gguf_path, 'experts': {}}
    for layer in range(1, 42):
        entry = {}
        for part, suffix in (('gate','ffn_gate_exps'), ('up','ffn_up_exps'), ('down','ffn_down_exps')):
            t = ts[f'blk.{layer}.{suffix}.weight']
            assert t.tensor_type.name in ('Q2_K','Q3_K','IQ4_XS','Q4_K'), (layer, part, t.tensor_type.name)
            assert list(map(int, t.shape)) == [1536, 1536, 512], (layer, part, t.shape)
            entry[part] = {'offset': int(t.data_offset), 'bytes': int(t.n_bytes),
                           'type': t.tensor_type.name}
        if entry['gate']['type'] != entry['up']['type']:
            raise ValueError(f'mismatched gate/up formats at layer {layer}')
        manifest['experts'][str(layer)] = entry
    (out / 'gguf_experts.json').write_text(json.dumps(manifest, separators=(',', ':')))
    print(f'complete tensors={len(wm)} total_size={total_size} bytes elapsed={time.monotonic()-t_start:.1f}s', flush=True)

if __name__ == '__main__':
    main()
