#!/usr/bin/env python3
"""GGUF quantization helpers for the Hy4.1 GGUF -> native checkpoint converter."""
import numpy as np

QK_K = 256
LUT_IQ4 = np.array([-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113], dtype=np.int8)

_DTYPE = {
 'Q2_K': np.dtype([('scales','u1',(16,)),('qs','u1',(64,)),('d','<f2'),('dmin','<f2')], align=False),
 'Q3_K': np.dtype([('hmask','u1',(32,)),('qs','u1',(64,)),('scales','u1',(12,)),('d','<f2')], align=False),
 'Q4_K': np.dtype([('d','<f2'),('dmin','<f2'),('scales','u1',(12,)),('qs','u1',(128,))], align=False),
 'Q5_K': np.dtype([('d','<f2'),('dmin','<f2'),('scales','u1',(12,)),('qh','u1',(32,)),('qs','u1',(128,))], align=False),
 'IQ4_XS': np.dtype([('d','<f2'),('scales_h','<u2'),('scales_l','u1',(4,)),('qs','u1',(128,))], align=False),
 'Q8_0': np.dtype([('d','<f2'),('qs','i1',(32,))], align=False),
}
BSIZE = {'Q2_K':84,'Q3_K':110,'Q4_K':144,'Q5_K':176,'IQ4_XS':136,'Q8_0':34}

def bf16_to_f32(a):
    a = np.asarray(a, dtype=np.uint16)
    return (a.astype(np.uint32) << 16).view(np.float32)

def f32_to_bf16(x):
    x = np.ascontiguousarray(x, dtype=np.float32)
    u = x.view(np.uint32)
    r = (u + np.uint32(0x7fff) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)
    return r.astype(np.uint16)

def f32_to_e4m3(x):
    x = np.asarray(x, dtype=np.float32)
    sign = ((x.view(np.uint32) >> np.uint32(31)) & np.uint32(1)).astype(np.uint8)
    a = np.minimum(np.abs(x), np.float32(448.0))
    sub = np.rint(a * np.float32(512.0)).astype(np.int32)
    bits = a.view(np.uint32)
    e = ((bits >> np.uint32(23)) & np.uint32(0xff)).astype(np.int32) - 127
    e = np.maximum(e, -6)
    step = np.ldexp(np.ones_like(a), e - 3).astype(np.float32)
    q = np.rint(a / step).astype(np.int32)
    carry = q >= 16
    e = np.where(carry, e + 1, e)
    q = np.where(carry, q >> 1, q)
    norm = (((e + 7) << 3) | (q - 8)).astype(np.int32)
    code = np.where(a < np.float32(1.0/64.0), sub, norm)
    code = np.clip(code, 0, 126).astype(np.uint8)
    return (code | (sign << 7)).astype(np.uint8)

def e4m3_to_f32(code):
    c = np.asarray(code, dtype=np.uint8)
    sign = np.where((c & 0x80) != 0, -1.0, 1.0).astype(np.float32)
    e = (c >> 3) & 0x0f
    m = c & 0x07
    val = np.where(e == 0, m.astype(np.float32) * np.float32(2.0**-9),
                   (1.0 + m.astype(np.float32)/8.0) * np.ldexp(np.ones(c.shape, np.float32), e.astype(np.int32)-7))
    return sign * val

def dequant_rows(raw, qtype, rows, cols):
    """raw: contiguous uint8 bytes for `rows` rows of `cols` values. Returns float32 (rows, cols)."""
    raw = np.asarray(raw, dtype=np.uint8).reshape(-1)
    if qtype == 'BF16':
        return bf16_to_f32(raw.view('<u2')).astype(np.float32).reshape(rows, cols)
    if qtype == 'F32':
        return raw.view('<f4').astype(np.float32).reshape(rows, cols)
    if qtype == 'Q8_0':
        n = cols // 32
        assert raw.size == rows*n*34, (raw.size, rows, cols, qtype)
        a = raw.view(_DTYPE['Q8_0']).reshape(rows, n)
        y = a['qs'].astype(np.float32) * a['d'].astype(np.float32)[..., None]
        return y.reshape(rows, cols)
    assert qtype in ('Q2_K','Q3_K','Q4_K','Q5_K','IQ4_XS'), qtype
    assert cols % 256 == 0
    b = cols // 256
    bs = BSIZE[qtype]
    assert raw.size == rows*b*bs, (raw.size, rows, cols, qtype)
    a = raw.view(_DTYPE[qtype]).reshape(rows, b)
    if qtype == 'Q2_K':
        d = a['d'].astype(np.float32)[..., None]
        dmin = a['dmin'].astype(np.float32)[..., None]
        sc = a['scales'].astype(np.int32)
        sscale = (sc & 15).astype(np.float32) * d
        smin = (sc >> 4).astype(np.float32) * dmin
        qb = a['qs'].reshape(rows, b, 2, 2, 16)
        shifts = np.array([0, 2, 4, 6], dtype=np.uint8)[None,None,None,:,None,None]
        # shape: rows,b,h,j,bh,l
        val = (qb[:,:,:,None,:,:] >> shifts) & 3
        val = val.astype(np.float32).reshape(rows, b, 16, 16)
        y = val * sscale[..., None] - smin[..., None]
        return y.reshape(rows, cols)
    if qtype == 'Q3_K':
        d = a['d'].astype(np.float32)[..., None]
        sc12 = a['scales'].astype(np.uint32)
        aux = np.zeros((rows, b, 4), dtype=np.uint32)
        for k in range(3):
            aux[..., k] = (sc12[..., 4*k] | (sc12[..., 4*k+1] << 8) | (sc12[..., 4*k+2] << 16) | (sc12[..., 4*k+3] << 24))
        tmp = aux[..., 2].copy()
        a0 = aux[..., 0].copy(); a1 = aux[..., 1].copy()
        aux0 = (a0 & np.uint32(0x0f0f0f0f)) | (((tmp >> 0) & np.uint32(0x03030303)) << 4)
        aux1 = (a1 & np.uint32(0x0f0f0f0f)) | (((tmp >> 2) & np.uint32(0x03030303)) << 4)
        aux2 = ((a0 >> 4) & np.uint32(0x0f0f0f0f)) | (((tmp >> 4) & np.uint32(0x03030303)) << 4)
        aux3 = ((a1 >> 4) & np.uint32(0x0f0f0f0f)) | (((tmp >> 6) & np.uint32(0x03030303)) << 4)
        # collect 16 int8 scale bytes in aux order
        sc = np.empty((rows, b, 16), dtype=np.int8)
        for k, w in enumerate((aux0, aux1, aux2, aux3)):
            for j in range(4):
                sc[..., 4*k+j] = ((w >> np.uint32(8*j)) & np.uint32(0xff)).astype(np.uint8).view(np.int8)
        dl = d * (sc.astype(np.float32) - 32.0)
        qb = a['qs'].reshape(rows, b, 2, 2, 16)
        hm = a['hmask'] # rows,b,32
        shifts = np.array([0,2,4,6], dtype=np.uint8)[None,None,None,:,None,None]
        val = ((qb[:,:,:,None,:,:] >> shifts) & 3).astype(np.int8)
        # hm bit index = half*4 + j
        hm6 = hm.reshape(rows, b, 2, 16) # bytehalf, l
        hsel = np.empty((rows, b, 2, 4, 2, 16), dtype=bool)
        for h in range(2):
            for j in range(4):
                hsel[:,:,h,j,:,:] = (hm6 & np.uint8(1 << (h*4+j))) != 0
        val = val - np.where(hsel, 0, 4).astype(np.int8)
        y = val.astype(np.float32).reshape(rows, b, 16, 16) * dl[..., None]
        return y.reshape(rows, cols)
    if qtype in ('Q4_K','Q5_K'):
        d = a['d'].astype(np.float32)[..., None]
        dmin = a['dmin'].astype(np.float32)[..., None]
        q = a['scales'].astype(np.int32)
        sc = np.empty((rows,b,8), dtype=np.int32); mn = np.empty((rows,b,8), dtype=np.int32)
        for j in range(4):
            sc[...,j] = q[...,j] & 63; mn[...,j] = q[...,j+4] & 63
        for j in range(4,8):
            sc[...,j] = (q[...,j+4] & 15) | ((q[...,j-4] >> 6) << 4)
            mn[...,j] = (q[...,j+4] >> 4) | ((q[...,j] >> 6) << 4)
        ds = d * sc.astype(np.float32); dm = dmin * mn.astype(np.float32)
        qs = a['qs'].reshape(rows, b, 4, 32)
        lo = (qs & 15).astype(np.int32); hi = (qs >> 4).astype(np.int32)
        if qtype == 'Q5_K':
            qh = a['qh'] # rows,b,32
            vals = np.empty((rows,b,4,2,32), dtype=np.int32)
            for s in range(4):
                u1 = np.uint8(1 << (2*s)); u2 = np.uint8(2 << (2*s))
                vals[:,:,s,0,:] = lo[:,:,s,:] + np.where((qh & u1) != 0, 16, 0)
                vals[:,:,s,1,:] = hi[:,:,s,:] + np.where((qh & u2) != 0, 16, 0)
            vals = vals.reshape(rows,b,8,32).astype(np.float32)
        else:
            vals = np.stack((lo, hi), axis=3).reshape(rows,b,8,32).astype(np.float32)
        y = vals * ds[..., None] - dm[..., None]
        return y.reshape(rows, cols)
    if qtype == 'IQ4_XS':
        d = a['d'].astype(np.float32)[..., None]
        sh = a['scales_h'].astype(np.int32)
        sl = a['scales_l'].astype(np.int32)
        ls = np.empty((rows,b,8), dtype=np.int32)
        for ib in range(8):
            low = (sl[..., ib//2] >> (4*(ib%2))) & 15
            ls[..., ib] = low | (((sh >> (2*ib)) & 3) << 4)
        dl = d * (ls.astype(np.float32) - 32.0)
        qs = a['qs'].reshape(rows, b, 8, 16).astype(np.int32)
        lo = LUT_IQ4[(qs & 15)].astype(np.float32)
        hi = LUT_IQ4[(qs >> 4)].astype(np.float32)
        vals = np.stack((lo, hi), axis=3).reshape(rows, b, 8, 32)
        y = vals * dl[..., None]
        return y.reshape(rows, cols)
    raise ValueError(qtype)

def fp8_block_quant(x):
    """x float32 (rows,cols), both multiples of 128. Returns (uint8 codes flat, uint16 bf16 scales)."""
    x = np.asarray(x, dtype=np.float32)
    rows, cols = x.shape
    assert rows % 128 == 0 and cols % 128 == 0
    xb = x.reshape(rows//128, 128, cols//128, 128).transpose(0,2,1,3)
    amax = np.max(np.abs(xb), axis=(2,3)).astype(np.float32)
    scale_f = amax / np.float32(448.0)
    scale_bf = f32_to_bf16(scale_f)
    s = bf16_to_f32(scale_bf)
    s = np.where(s == 0, np.float32(1.0), s)
    codes = f32_to_e4m3(xb / s[..., None, None]).transpose(0,2,1,3).reshape(rows, cols)
    return codes.reshape(-1), scale_bf.reshape(-1)
