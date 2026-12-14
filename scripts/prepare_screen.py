"""Build a compact, bounded search matrix for greedy CPU decoding."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
import subprocess
from pathlib import Path
import struct
import tempfile
import time

import weight_cache

MAGIC = b"LMCPUS1\0"
THREE = b"LMCPUS3\0"
DUAL = b"LMCPUH3\0"
SUBSPACE = b"LMCPUP3\0"
AFFINE = b"LMCPUA2\0"
AXIS = b"LMCPUZ2\0"
LATTICE = b"LMCPUL2\0"
FIT = b"LMCPUF3\0"
MIXED = b"LMCPUM3\0"
RANK = 8
HEADER = struct.Struct("<8sIIII40x")
GROUP = 32
KINDS = (8, 14)  # Q8_0, Q6_K


def location(source, bits=4, dual=False, subspace=False, mixed=False, fit=False, axis=False, lattice=False):
    axis = axis or lattice
    subspace = subspace or mixed or fit
    if axis and (bits!=2 or not fit):
        raise ValueError("Use a shared axis with fitted two-bit estimates.")
    if mixed and fit:
        raise ValueError("Choose one calibrated estimate.")
    if bits==2:
        if not fit:
            raise ValueError("Two-bit affine codes require --fit-bound")
        name = "vocabulary-lattice" if lattice else "vocabulary-axis" if axis else "vocabulary-affine"
        return weight_cache.STORE / name / weight_cache.directory(source).name
    if bits not in (3, 4) or ((subspace or dual) and bits != 3):
        raise ValueError("Choose three or four bits. A second bound requires three bits.")
    name = "vocabulary" if bits == 4 else "vocabulary-3-dual" if dual else "vocabulary-3"
    if subspace:
        name = "vocabulary-3-fit" if fit else "vocabulary-mixed" if mixed else "vocabulary-3-subspace"
    return weight_cache.STORE / name / weight_cache.directory(source).name


def size(rows, width, bits=4, dual=False, subspace=False, mixed=False, fit=False, axis=False):
    subspace = subspace or mixed or fit
    matrix = rows*(width//GROUP*(11 if mixed else 4*bits+2) + (16 if subspace else 8 if dual else 4))
    correction = width*4+rows*2 if axis else 0
    return HEADER.size + matrix + ((RANK+1)*width*4 if subspace else 0) + correction


def hash_region(path, offset, length):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        f.seek(offset)
        while length:
            data = f.read(min(4 << 20, length))
            if not data:
                raise ValueError("Truncated output weight.")
            length -= len(data)
            digest.update(data)
    return digest.hexdigest()


def screen_type(bits, dual, subspace, mixed, fit, axis, lattice=False):
    if bits==4:
        return MAGIC
    if bits==2:
        return LATTICE if lattice else AXIS if axis else AFFINE
    if fit or mixed or subspace:
        return FIT if fit else MIXED if mixed else SUBSPACE
    return DUAL if dual else THREE


def verify(source, full=False, bits=4, dual=None, subspace=False, mixed=False, fit=False, axis=False, lattice=False):
    axis = axis or lattice
    subspace = subspace or mixed or fit
    # At run time use the tighter three-bit file when it has been prepared.
    if dual is None:
        dual = bits == 3 and location(source, bits, True).is_dir()
    directory = location(source, bits, dual, subspace, mixed, fit, axis, lattice)
    path = directory / "screen.bin"
    if not path.is_file():
        flag = " --fit-bound" if fit else " --mixed-bound" if mixed else " --subspace-bound" if subspace else " --dual-bound" if dual else ""
        if axis:
            flag += " --lattice" if lattice else " --shared-axis"
        raise ValueError(f"Run prepare_screen.py with --bits {bits}{flag} for {source.name} first.")
    info = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    with path.open("rb") as f:
        header = f.read(HEADER.size)
    if len(header) != HEADER.size:
        raise ValueError("Truncated vocabulary screen.")
    tag, rows, width, group, kind = HEADER.unpack(header)
    if (tag != (screen_type(bits, dual, subspace, mixed, fit, axis, lattice)) or
            not 1024 <= rows <= 1048576 or rows % 8 or group != GROUP
            or kind not in KINDS or not 256 <= width <= 8192 or width % 256
            or size(rows, width, bits, dual, subspace, mixed, fit, axis) != path.stat().st_size or [rows, width, kind] != info["shape"]
            or info["file"] != weight_cache.identity(path) or info["sources"] != weight_cache.sources(source)):
        raise ValueError("Invalid vocabulary screen or changed source weights.")
    if full:
        shard, offset, count = info["region"]
        if (weight_cache.sha256(path) != info["sha256"] or
                hash_region(weight_cache.shards(source)[shard], offset, count) != info["head_sha256"]):
            raise ValueError("Vocabulary screen or output weight checksum mismatch.")
    return path


def basis_rows(data):
    """Bound the residual after splitting the activation into two exact terms."""
    import numpy as np

    data = np.asarray(data, dtype=np.float64)
    if (data.ndim != 2 or data.shape[0] < RANK or data.shape[1] < RANK or
            not np.isfinite(data).all() or np.max(np.abs(data)) > 2**32):
        raise ValueError("Invalid screen calibration activations")
    rms = np.sqrt(np.mean(data*data,axis=0))
    median = np.median(rms)
    if not median > 0:
        raise ValueError("Degenerate screen calibration activations")
    # Any positive diagonal and any finite basis with norm <= 3 work.
    # Calibration only affects the sharpness of the result.
    diagonal = np.clip((rms/median)**(1/3), .25, 4)
    _, _, rows = np.linalg.svd(data/diagonal, full_matrices=False)
    result = np.vstack((diagonal,rows[:RANK])).astype("<f4")
    validate_basis(result, data.shape[1])
    return result


def validate_basis(basis, width):
    import numpy as np

    if (basis.shape != (RANK+1,width) or basis.dtype != np.dtype("<f4") or
            not np.isfinite(basis).all() or np.any(basis[0] < .25) or np.any(basis[0] > 4) or
            np.linalg.norm(basis[1:].astype(np.float64)) > 3):
        raise ValueError("Invalid screen directions or diagonal")


def calibrate(source, width):
    import numpy as np
    import local

    env = os.environ.copy()
    binary = local.runtime("cpu",None,env)
    check = binary.with_name("check-desktop-logits"+binary.suffix)
    threads, mask = local.cpu_options(source,None,None)
    batch = local.batch_options(source,"cpu",threads,mask)
    local.cpu_kernel_options(source,"cpu",env)
    for key in ("LLMCPU_SCREEN","LLMCPU_SCREEN_CHECK","LLMCPU_SCREEN_SIGN"):
        env.pop(key,None)
    weight_cache.options(source,"cpu","auto",env)
    result = subprocess.run([check,source,str(threads),str(batch["threads"]),"--screen-basis"],
                            capture_output=True, env=env, timeout=600,
                            creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    if result.returncode or len(result.stdout) < 12:
        raise RuntimeError(f"Screen calibration failed ({result.returncode}): " +
                           result.stderr.decode(errors="replace")[-1400:])
    tag,k,n = struct.unpack_from("<III",result.stdout)
    if tag != 0x4c435343 or k != width or not 32 <= n <= 192 or len(result.stdout) != 12+4*k*n:
        raise ValueError("Unexpected screen calibration record")
    values = np.frombuffer(result.stdout,dtype="<f4",offset=12).reshape(n,k)
    return basis_rows(values)


def mixed_fit(w, diagonal):
    """Within each 32 columns assign 3 bits to eight coordinates and 2 to the remaining 24."""
    import numpy as np

    d = diagonal.reshape(-1, GROUP)
    order = np.argsort(-d,axis=1,kind="stable")
    high = np.empty_like(order,dtype=bool)
    np.put_along_axis(high, order, np.arange(GROUP)<8, axis=1)
    # Both alphabets have minimum -4. Even codes share the same scale
    # and integer zero point as the denser three-bit alphabet.
    step = np.where(high,np.float32(1),np.float32(2))
    last = 4-step
    importance = d*d
    wd = w*importance
    hi, lo = w.max(-1,keepdims=True), w.min(-1,keepdims=True)
    peak = np.where(hi > -lo,-hi,-lo)
    best = np.full(peak.shape,np.inf,dtype=np.float32)
    codes = np.zeros_like(w)
    scales = np.zeros_like(peak,dtype="<f2")
    for initial in (0.25,0.20,0.15):
        scale = peak*np.float32(initial)
        for _ in range(4):
            q = np.rint(w/np.where(scale==0,1,scale)/step)*step
            np.clip(q,-4,last,out=q)
            numerator = (q*wd).sum(-1,keepdims=True)
            denom = (q*q*importance).sum(-1,keepdims=True)
            scale = numerator/np.where(denom==0,1,denom)
        scale = scale.astype("<f2")
        delta = w-q*scale.astype(np.float32)
        error = (delta*delta*importance).sum(-1,keepdims=True)
        update = error < best
        codes = np.where(update,q,codes)
        scales = np.where(update,scale,scales)
        best = np.minimum(best,error)
    if not np.isfinite(scales).all() or not np.isfinite(best).all():
        raise ValueError("A mixed screen fit is non-finite.")
    return codes,scales,order


def mixed_codes(codes, order):
    import numpy as np

    n,g,_ = codes.shape
    q = np.take_along_axis(codes,order[None],axis=2).reshape(n//8,8,g,8,4)
    a = q[:,:,:,0] | (q[:,:,:,1]<<3) | (q[:,:,:,2]<<5)
    b = (q[:,:,:,3]>>1) | (q[:,:,:,4]<<1) | (q[:,:,:,5]<<3) | (q[:,:,:,6]<<5)
    tail = q[:,:,:,7]>>1
    c = tail[...,0] | (tail[...,1]<<2) | (tail[...,2]<<4) | (tail[...,3]<<6)
    # Groups of four in each dword, with the last group in one byte.
    return np.concatenate((a.reshape(n//8,8,g,4).transpose(0,2,1,3).reshape(n//8,g,32),
                           b.transpose(0,2,1,3).reshape(n//8,g,32),c.transpose(0,2,1)),axis=2)


def fit_binary():
    import local
    binary = local.runtime("cpu", None, os.environ.copy())
    return binary.with_name("fit-screen"+binary.suffix)


def affine_scales(centered, scales):
    """Store one four-bit zero point in the FP16 step's low nibble."""
    import numpy as np

    if (centered.ndim != 3 or centered.shape[-1] != GROUP or centered.dtype != np.int8
            or scales.shape != centered.shape[:2]+(1,) or not np.isfinite(scales).all()):
        raise ValueError("Invalid affine group")
    b = 16 + ((-centered[:,:,:1].astype(np.int16)) & 15)
    raw = centered.astype(np.int16)+b
    if np.any((raw&15)!=0) or raw.min()<0 or raw.max()>48:
        raise ValueError("Invalid two-bit lattice")
    return tagged_scales(scales, b-16, 16, 16)


def tagged_scales(scales, tag, step, stride):
    """Nearest finite binary16 scale with the requested low bits."""
    import numpy as np
    # Compare neighboring encodings as real numbers, including exponent
    # transitions and subnormals. Never create an infinity or flip a sign.
    target = np.abs(scales.astype(np.float64))*step
    if np.any(target>65504.):
        raise ValueError("Affine vocabulary step overflows binary16.")
    center = (target.astype("<f2").view("<u2").astype(np.int32)&-stride)+tag
    best = np.empty_like(center)
    error = np.full(target.shape,np.inf)
    for bits in (center,center-stride,center+stride):
        legal = (bits>=0)&(bits<0x7c00)
        value = np.where(legal,bits,0).astype("<u2").view("<f2")
        dist = np.where(legal,np.abs(value-target),np.inf)
        win = dist<error
        best[win]=bits[win]
        error[win]=dist[win]
    return (best | (np.signbit(scales).astype(np.int32)<<15)).astype("<u2").view("<f2")


def lattice_offsets(scale):
    """Each low bit selects an octet. The fourth parity is always zero."""
    import numpy as np
    tag = (scale.view("<u2")&7).astype(np.int16)
    bit = (tag >> np.arange(4,dtype=np.int16)) & 1
    return np.repeat(7-2*bit,8,axis=2)


def lattice_scales(centered, scales):
    """Use the step's sign to remove one parity bit exactly."""
    import numpy as np
    if (centered.ndim!=3 or centered.shape[-1]!=GROUP or centered.dtype!=np.int8 or
            scales.shape!=centered.shape[:2]+(1,) or not np.isfinite(scales).all()):
        raise ValueError("Invalid octet lattice")
    raw=centered.astype(np.int16)
    if np.any((raw+28)&7) or np.any(np.abs(raw)>28):
        raise ValueError("Invalid lattice code")
    # Negating every numerator and its shared scalar preserves the
    # value while complementing every octet's parity. Choose the sign
    # for which the last octet lies on the even grid.
    flip = ((raw[:,:,24:25]+28)&8)!=0
    q = np.where(flip,-raw,raw)//4
    bits = ((q[:,:,::8]+7)>>1)&1
    tag = (bits[:,:,0:1] | (bits[:,:,1:2]<<1) | (bits[:,:,2:3]<<2))
    scale = tagged_scales(np.where(flip,-scales,scales),tag,4,8)
    codes = q+lattice_offsets(scale)
    if np.any(codes&3) or codes.min()<0 or codes.max()>12:
        raise ValueError("Inconsistent parity inside an octet")
    return q.astype(np.int8),scale


@contextmanager
def fitter(basis, enabled=True, bits=3, lattice=False):
    """Send one bounded-size tile at a time to the offline assembly fitter."""
    if not enabled:
        yield None
        return
    import numpy as np
    if lattice and bits!=2:
        raise ValueError("The shared parity is defined for two-bit estimates.")
    k = basis.shape[1]
    validate_basis(basis,k)
    binary = fit_binary()
    if not binary.is_file():
        raise ValueError("Build fit-screen before fitting the vocabulary estimates.")
    with subprocess.Popen([binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)) as proc:
        def optimize(w):
            n = w.shape[0]
            if not 8 <= n <= 4096 or n % 8 or w.shape != (n,k//GROUP,GROUP):
                raise ValueError("Invalid fit tile")
            proc.stdin.write(struct.pack("<I",n))
            proc.stdin.write(np.ascontiguousarray(w,dtype="<f4").tobytes())
            proc.stdin.flush()
            b = n*k
            raw = proc.stdout.read(b+4*(b//GROUP))
            if len(raw) != b+4*(b//GROUP):
                raise RuntimeError("Short reply from fit-screen")
            codes = np.frombuffer(raw,"i1",b).reshape(w.shape)
            scales = np.frombuffer(raw,"<f4",offset=b).reshape(n,-1,1)
            if lattice:
                return lattice_scales(codes,scales)
            if bits==2:
                return codes,affine_scales(codes,scales)
            scales = scales.astype("<f2")
            if codes.min() < -4 or codes.max() > 3 or not np.isfinite(scales).all():
                raise ValueError("Invalid three-bit code or scale")
            return codes,scales

        try:
            proc.stdin.write(struct.pack("<II",0x33544653 if lattice else 0x32544653 if bits==2 else 0x31544653,k))
            proc.stdin.write(basis.tobytes())
            yield optimize
            proc.stdin.write(struct.pack("<I",0))
            proc.stdin.flush()
            if proc.wait(timeout=60):
                raise RuntimeError("Vocabulary fit failed")
        finally:
            if proc.poll() is None:
                proc.kill()


def shared_direction(sample, diagonal):
    """Approximate the leading right singular vector of W D by power iteration."""
    import numpy as np

    if (sample.ndim!=2 or not len(sample) or diagonal.shape!=(sample.shape[1],)
            or not np.all((diagonal>=.25)&(diagonal<=4)) or not np.isfinite(sample).all()):
        raise ValueError("Invalid rank-one vocabulary sample")
    matrix = np.ascontiguousarray(sample*diagonal,dtype="<f4")
    u = matrix.mean(axis=0,dtype=np.float64)
    if not u.any():
        u = matrix[np.argmax(np.linalg.norm(matrix,axis=1))].astype(np.float64)
    for i in range(7):
        length = np.linalg.norm(u)
        if not 0 < length < np.inf:
            raise ValueError("Degenerate rank-one vocabulary sample")
        u = (u/length).astype("<f4")
        if i < 6:
            u = matrix.T @ (matrix @ u)
    return (u/diagonal).astype("<f4")


def factor_rows(weights, direction, diagonal):
    """Project each original row onto a shared axis in the diagonal metric."""
    import numpy as np

    if (weights.ndim!=2 or direction.shape!=(weights.shape[1],) or diagonal.shape!=direction.shape
            or not np.isfinite(weights).all()):
        raise ValueError("Invalid vocabulary axis shape")
    unit = diagonal.astype(np.float64)*direction
    energy = unit@unit
    if not .999 <= energy <= 1.001:
        raise ValueError("Invalid vocabulary axis length")
    projected = weights @ (unit*diagonal/energy)
    if not np.all(np.abs(projected)<=65504):
        raise ValueError("Vocabulary axis coefficient exceeds binary16")
    return projected.astype("<f2")


def pack_rows(weights, bits=4, dual=False, basis=None, mixed=False, optimizer=None, shift=None, lattice=False):
    """Fit small signed blocks and bound errors against the stored FP16 scales."""
    import numpy as np

    n, width = weights.shape
    if basis is not None:
        dual = True
        validate_basis(basis,width)
    if lattice and (bits!=2 or shift is None):
        raise ValueError("A parity lattice needs its two-bit codes and shared axis")
    if bits==2 and (basis is None or optimizer is None or mixed):
        raise ValueError("Two-bit estimates require an affine fitter and calibrated directions")
    if (bits not in (2, 3, 4) or (dual and bits == 4) or not n or not width or
            n % 8 or width % GROUP or not np.isfinite(weights).all()):
        raise ValueError("Expected finite rows in complete 8 by 32 groups.")
    w = np.asarray(weights, dtype=np.float32).reshape(n, -1, GROUP)
    real = w.astype(np.float64)
    if shift is not None:
        if bits!=2 or shift.shape!=weights.shape or not np.isfinite(shift).all():
            raise ValueError("Invalid shared-axis component")
        shift = shift.astype(np.float64,copy=False).reshape(w.shape)
        w = (real-shift).astype("<f4")
    # Give the larger endpoint the extra negative level. Alternate code
    # updates with least-squares scales, always bounding the stored result.
    bias = 1 << (bits-1)
    if optimizer is not None:
        if mixed or basis is None or bits not in (2,3):
            raise ValueError("Fitting requires a calibrated two- or three-bit screen.")
        q,scale = optimizer(w)
        d = scale.astype(np.float32)
        if lattice:
            raw = 4*(q.astype(np.int16)+lattice_offsets(scale))
            if np.any(raw&15) or raw.min()<0 or raw.max()>48:
                raise ValueError("Inconsistent octet lattice")
        elif bits==2:
            # Fit returns centered numerators. The zero point is
            # independently read back from the final stored FP16 bits.
            d *= np.float32(1/16)
            bias = 16 + (scale.view("<u2")&15).astype(np.int16)
            raw = q.astype(np.int16)+bias
            if np.any(raw&15) or raw.min()<0 or raw.max()>48:
                raise ValueError("Inconsistent affine offset")
    elif mixed:
        if basis is None or bits != 3:
            raise ValueError("Mixed precision requires the calibrated three-bit screen.")
        q,scale,order = mixed_fit(w,basis[0])
        d = scale.astype(np.float32)
    else:
        hi, lo = w.max(-1, keepdims=True), w.min(-1, keepdims=True)
        scale = np.where(hi > -lo, -hi, -lo) / bias
        for _ in range(3):
            q = np.rint(w / np.where(scale == 0, 1, scale)).clip(-bias, bias-1)
            scale = (q*w).sum(-1, keepdims=True)/np.maximum(1, (q*q).sum(-1, keepdims=True))
        scale = scale.astype("<f2")
        if not np.isfinite(scale).all():
            raise ValueError("A screen scale overflows binary16.")
        d = scale.astype(np.float32)
        q = np.rint(w/np.where(d == 0, 1, d)).clip(-bias, bias-1)
    a = (q*d).astype(np.float64)
    # The correction and the coarse dot execute separately. Bound both
    # magnitudes even if the two contributions nearly cancel.
    residual_row = real-a if shift is None else real-a-shift

    def norm(x):
        return np.sqrt(np.einsum("ijk,ijk->i", x, x))

    # For quantized x, |(w-a).x| <= ||w-a|| ||x||. Both dot products use
    # exact integer partial sums and at most 256 scaled blocks. 2^-12
    # leaves room for FP32 products, FMAs and reductions on both sides.
    radius = norm(residual_row) + (norm(real)+norm(a)+(0 if shift is None else norm(shift))) * 2**-12
    if dual:
        # The same residual has a second, independent Hölder bound.
        # It can be tighter when a few activation coordinates dominate.
        def norm3(x):
            return np.cbrt(np.einsum("ijk,ijk,ijk->i", x, x, np.abs(x)))

        radius3 = norm3(residual_row) + (norm3(real)+norm3(a)+(0 if shift is None else norm3(shift))) * 2**-12
        radius = np.column_stack((radius, radius3))
    if basis is not None:
        d = basis[0].astype(np.float64)
        directions = basis[1:].astype(np.float64)
        residual = residual_row.reshape(n,width)*d
        projected = residual @ directions.T
        rd = np.linalg.norm(residual,axis=1)
        rp = np.linalg.norm(projected,axis=1)
        # z=x/d, c=V z, h=z-V.T c. Bound the score error by
        # ||d*r|| ||h|| + ||V (d*r)|| ||c||. The Frobenius cap also
        # implies ||z|| <= ||h|| + 3||c|| for the FP32 rounding terms.
        allowance = (np.linalg.norm(real.reshape(n,width)*d,axis=1) +
                     np.linalg.norm(a.reshape(n,width)*d,axis=1) +
                     (0 if shift is None else np.linalg.norm(shift.reshape(n,width)*d,axis=1)))*2**-12
        radius = np.column_stack((radius,rd+allowance,rp+3*allowance+rd*2**-32))
    radius = np.nextafter(radius.astype("<f4"), np.float32(np.inf))
    if not np.isfinite(radius).all():
        raise ValueError("Non-finite vocabulary error bound.")
    if bits==2:
        q=(raw>>4).astype(np.uint8).reshape(n//8,8,-1,2,4,4)
        codes = q[:,:,:,:,0] | (q[:,:,:,:,1]<<2) | (q[:,:,:,:,2]<<4) | (q[:,:,:,:,3]<<6)
    else:
        q = (q+bias).astype(np.uint8)
    if mixed:
        codes = mixed_codes(q,order)
    elif bits == 4:
        codes = (q[:, :, :16] | (q[:, :, 16:] << 4)).reshape(n//8, 8, -1, 4, 4)
    elif bits==3:
        # In three byte planes, keep six 3-bit codes intact. The high
        # two bits of the first two planes hold the upper bits of the
        # remaining two codes. Plane three has room for their low bits.
        q = q.reshape(n//8, 8, -1, 8, 4)
        codes = q[:, :, :, :6:2] | (q[:, :, :, 1:6:2] << 3)
        codes[:, :, :, 0] |= (q[:, :, :, 6] & 6) << 5
        codes[:, :, :, 1] |= (q[:, :, :, 7] & 6) << 5
        codes[:, :, :, 2] |= ((q[:, :, :, 6] & 1) << 6) | ((q[:, :, :, 7] & 1) << 7)
    # For each 8-row tile, 4 bytes per row per VNNI lane. Contiguous
    # codes precede the compact per-block scales to keep 32-byte alignment.
    length = width//GROUP*(72 if mixed else 32*bits)
    packed = np.empty((n//8,length+width//GROUP*16),dtype=np.uint8)
    packed[:, :length] = (codes if mixed else codes.transpose(0,2,3,1,4)).reshape(n//8,-1)
    scales = scale.reshape(n//8, 8, -1).transpose(0, 2, 1)
    packed[:, length:] = np.ascontiguousarray(scales).view(np.uint8).reshape(n//8, -1)
    return packed, radius


def prepare(source, bits=4, dual=False, subspace=False, mixed=False, fit=False, axis=False, lattice=False):
    axis = axis or lattice
    subspace = subspace or mixed or fit
    import gguf

    start = time.perf_counter()
    inputs = weight_cache.sources(source)
    files = weight_cache.shards(source)
    for index in reversed(range(len(files))):
        reader = gguf.GGUFReader(files[index])
        head = next((t for t in reader.tensors if t.name == "output.weight"), None)
        if head is not None:
            break
    else:
        raise ValueError("This model does not have a separate output matrix.")
    width, rows = map(int, head.shape)
    kind = int(head.tensor_type)
    if (kind not in KINDS or not 1024 <= rows <= 1048576 or rows % 8
            or not 256 <= width <= 8192 or width % 256):
        raise ValueError("Unsupported vocabulary matrix.")
    print(f"{source.name}, {rows} x {width} {head.tensor_type.name}", flush=True)
    folder = location(source, bits, dual, subspace, mixed, fit, axis, lattice)
    basis = calibrate(source, width) if subspace else None
    if axis:
        import numpy as np
        count = min(8192,rows)
        sample = head.data[np.arange(count,dtype=np.int64)*rows//count]
        direction = shared_direction(gguf.dequantize(sample,head.tensor_type),basis[0])
        factors = np.empty(rows,dtype="<f2")
    folder.parent.mkdir(parents=True, exist_ok=True)
    region = [index, int(head.data_offset), int(head.n_bytes)]
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        stage = Path(tmp) / "ready"
        stage.mkdir()
        path = stage / "screen.bin"
        digest = hashlib.sha256()
        with fitter(basis, fit, bits, lattice) as optimizer, path.open("xb") as f:
            tag = screen_type(bits, dual, subspace, mixed, fit, axis, lattice)
            f.write(HEADER.pack(tag, rows, width, GROUP, kind))
            radii = []
            for i in range(0, rows, 1024):
                data = head.data[i:i+1024]
                digest.update(data)
                w = gguf.dequantize(data,head.tensor_type)
                shift = None
                if axis:
                    coefficients = factor_rows(w,direction,basis[0])
                    factors[i:i+len(data)] = coefficients
                    shift = np.outer(coefficients.astype(np.float64),direction)
                tile, radius = pack_rows(w,bits,dual,basis,mixed,optimizer,shift,lattice)
                f.write(tile.tobytes())
                radii.append(radius.tobytes())
            f.writelines(radii)
            if basis is not None:
                f.write(basis.tobytes())
            if axis:
                f.write(direction.tobytes())
                f.write(factors.tobytes())
        if (path.stat().st_size != size(rows, width, bits, dual, subspace, mixed, fit, axis) or
                digest.hexdigest() != hash_region(files[index], *region[1:])):
            raise RuntimeError("Incomplete screen or source weights changed.")
        info = dict(shape=[rows, width, kind], file=weight_cache.identity(path),
                    sources=inputs, sha256=weight_cache.sha256(path),
                    region=region, head_sha256=digest.hexdigest())
        (stage / "manifest.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf-8")
        if folder.exists() or inputs != weight_cache.sources(source):
            raise RuntimeError("Output already exists or source changed during preparation.")
        stage.rename(folder)
    print(f"Screen ready, {size(rows, width, bits, dual, subspace, mixed, fit, axis)/2**20:.1f} MiB, {time.perf_counter()-start:.2f}s", flush=True)


def sign_folder(base):
    """Keep the optional one-bit residuals separate from the hot base matrix."""
    parent = base.parent.parent
    return parent.with_name(parent.name+"-sign") / base.parent.name


def sign_header(base):
    with base.open("rb") as f:
        tag, n, k, _, kind = HEADER.unpack(f.read(HEADER.size))
    if tag not in (FIT, MIXED, AFFINE, AXIS, LATTICE) or k % 256 or k < 256:
        raise ValueError("Residual signs require fitted or mixed vocabulary estimates.")
    lookup = {LATTICE:b"LMCPURL\0", AXIS:b"LMCPURZ\0", AFFINE:b"LMCPURA\0",
              MIXED:b"LMCPURM\0", FIT:b"LMCPUR3\0"}
    return HEADER.pack(lookup[tag], n, k, 256, kind)


def verify_sign(source, base, full=False):
    """The caller verifies the base first, including its GGUF identity."""
    folder = sign_folder(base)
    path = folder / "screen.bin"
    if not path.is_file():
        raise ValueError("Prepare the same vocabulary estimates with --sign first.")
    main = json.loads(base.with_name("manifest.json").read_text(encoding="utf-8"))
    info = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    expected = sign_header(base)
    _, n, k, _, _ = HEADER.unpack(expected)
    with path.open("rb") as f:
        if (f.read(HEADER.size) != expected or path.stat().st_size != HEADER.size+n*(k//8+8)
                or info["file"] != weight_cache.identity(path) or info["sources"] != weight_cache.sources(source)
                or info["base_sha256"] != main["sha256"] or info["head_sha256"] != main["head_sha256"]):
            raise ValueError("Changed or incompatible residual signs, estimates or source weights.")
    if full and weight_cache.sha256(path) != info["sha256"]:
        raise ValueError("Residual sign checksum mismatch.")
    return path


def stored_estimates(packed, basis, mixed, affine=False, lattice=False):
    """Decode the actual code planes and binary16 scales before fitting residuals."""
    import numpy as np

    tiles = len(packed)
    n, k = 8*tiles, basis.shape[1]
    g = k//GROUP
    end = (64 if affine else 72 if mixed else 96)*g
    if packed.shape != (tiles,end+16*g) or packed.dtype != np.uint8:
        raise ValueError("Invalid vocabulary estimate tile")
    d = packed[:,end:].copy().view("<f2").reshape(tiles,g,8).transpose(0,2,1).reshape(n,g,1)
    if affine:
        plane = packed[:,:end].reshape(tiles,g,2,8,4).transpose(0,3,1,2,4)
        fields = np.stack([(plane>>b)&3 for b in (0,2,4,6)],axis=4).reshape(n,g,32)
        if lattice:
            return ((4*fields.astype(np.float64)-lattice_offsets(d))*d).reshape(n,k)
        offset = 16 + (d.view("<u2")&15).astype(np.int16)
        return ((16*fields.astype(np.float64)-offset)*(d.astype(np.float64)/16)).reshape(n,k)
    if mixed:
        plane = packed[:,:end].reshape(tiles,g,72)
        a,b = (v.reshape(tiles,g,8,4).transpose(0,2,1,3).reshape(n,g,4)
               for v in (plane[:,:,:32],plane[:,:,32:64]))
        c = plane[:,:,64:].transpose(0,2,1).reshape(n,g,1)
        fields = [a&7,(a>>3)&7,(a>>6)*2]
        for v in (b,c):
            fields.extend(((v>>shift)&3)*2 for shift in (0,2,4,6))
        sorted_codes = np.concatenate(fields,axis=2)
        order = np.argsort(-basis[0].reshape(g,GROUP),axis=1,kind="stable")
        codes = np.empty_like(sorted_codes)
        np.put_along_axis(codes,order[None],sorted_codes,axis=2)
    else:
        a,b,c = packed[:,:end].reshape(tiles,g,3,8,4).transpose(2,0,3,1,4).reshape(3,n,g,4)
        codes = np.concatenate([a&7,(a>>3)&7,b&7,(b>>3)&7,c&7,(c>>3)&7,
                                ((a>>5)&6)|((c>>6)&1),((b>>5)&6)|(c>>7)],axis=2)
    return ((codes.astype(np.float64)-4)*d).reshape(n,k)


def sign_rows(weights, estimate, basis, shift=None):
    """Minimize ||u-beta sign(u)||_2 over beta and bound the rounded result."""
    import numpy as np

    n,k = weights.shape
    validate_basis(basis,k)
    if k % 256 or not k or estimate.shape != weights.shape:
        raise ValueError("Residual sign rows must contain complete 256-value blocks.")
    d = basis[0].astype(np.float64)
    u = (weights.astype(np.float64)-estimate)*d
    if shift is not None:
        if shift.shape!=weights.shape or not np.isfinite(shift).all():
            raise ValueError("Invalid signed residual projection")
        u -= shift*d
    positive = (u>=0).reshape(n,k//256,8,32)
    planes = np.packbits(positive,axis=2,bitorder="little").reshape(n,k//8)
    beta = np.mean(np.abs(u),axis=1).astype("<f4")
    # This term multiplies ||L t||. The original rd multiplies ||h-Lt||
    # and rp multiplies ||c||, so the triangle inequality still covers
    # the same FP32 products, FMAs and reductions in both score paths.
    allowance = (np.linalg.norm(weights*d,axis=1)+np.linalg.norm(estimate*d,axis=1)+
                 (0 if shift is None else np.linalg.norm(shift*d,axis=1)))*2**-12
    error = np.linalg.norm(np.abs(u)-beta[:,None],axis=1)+allowance
    radius = np.nextafter(error.astype("<f4"),np.float32(np.inf))
    if not np.isfinite(beta).all() or not np.isfinite(radius).all():
        raise ValueError("Non-finite residual sign estimate.")
    return planes,np.column_stack((beta,radius))


def prepare_sign(source, base):
    import gguf
    import numpy as np

    start = time.perf_counter()
    header = sign_header(base)
    tag,n,k,_,kind = HEADER.unpack(header)
    mixed = tag == b"LMCPURM\0"
    lattice = tag == b"LMCPURL\0"
    axis = lattice or tag == b"LMCPURZ\0"
    affine = axis or tag == b"LMCPURA\0"
    main = json.loads(base.with_name("manifest.json").read_text(encoding="utf-8"))
    index, offset, count = main["region"]
    reader = gguf.GGUFReader(weight_cache.shards(source)[index])
    head = next(t for t in reader.tensors if t.name == "output.weight")
    if (int(head.data_offset) != offset or int(head.n_bytes) != count or
            list(map(int,head.shape)) != [k,n] or int(head.tensor_type) != kind):
        raise ValueError("Original vocabulary matrix changed.")
    folder = sign_folder(base)
    folder.parent.mkdir(parents=True,exist_ok=True)
    tile_bytes = k//GROUP*(80 if affine else 88 if mixed else 112)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        stage = Path(tmp) / "ready"
        stage.mkdir()
        path = stage / "screen.bin"
        digest = hashlib.sha256()
        with base.open("rb") as f, path.open("xb") as out:
            f.seek(-4*(RANK+1)*k-(4*k+2*n if axis else 0),2)
            basis = np.fromfile(f,dtype="<f4",count=(RANK+1)*k).reshape(RANK+1,k)
            if axis:
                direction = np.fromfile(f,dtype="<f4",count=k)
                factors = np.fromfile(f,dtype="<f2",count=n)
            validate_basis(basis,k)
            f.seek(HEADER.size)
            out.write(header)
            bounds = []
            for i in range(0,n,1024):
                data = head.data[i:i+1024]
                digest.update(data)
                packed = np.fromfile(f,dtype="u1",count=len(data)//8*tile_bytes).reshape(-1,tile_bytes)
                estimate = stored_estimates(packed,basis,mixed,affine,lattice)
                shift = np.outer(factors[i:i+len(data)].astype(np.float64),direction) if axis else None
                plane,meta = sign_rows(gguf.dequantize(data,head.tensor_type),estimate,basis,shift)
                out.write(plane.tobytes())
                bounds.append(meta.tobytes())
            out.writelines(bounds)
        if (path.stat().st_size != HEADER.size+n*(k//8+8) or digest.hexdigest() != main["head_sha256"] or
                weight_cache.sha256(base) != main["sha256"] or weight_cache.sources(source) != main["sources"]):
            raise RuntimeError("Incomplete signs or changed source matrix.")
        info = dict(sources=main["sources"],file=weight_cache.identity(path),sha256=weight_cache.sha256(path),
                    base_sha256=main["sha256"],head_sha256=digest.hexdigest())
        (stage / "manifest.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")
        stage.rename(folder)
    path = verify_sign(source,base,full=True)
    print(f"Residual signs ready, {path.stat().st_size/2**20:.1f} MiB, {time.perf_counter()-start:.2f}s",flush=True)


def main():
    from local import resolve_model
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=["qwen4", "qwen38", "inkling2"])
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--bits", type=int, choices=[2,3,4], default=4)
    parser.add_argument("--lattice",action="store_true",help="Use a shared parity bit per octet after the rank-one correction")
    parser.add_argument("--shared-axis",action="store_true",help="Split a rank-one component from fitted two-bit estimates")
    parser.add_argument("--sign",action="store_true",help="Add a one-bit residual to fitted or mixed estimates")
    bound = parser.add_mutually_exclusive_group()
    bound.add_argument("--subspace-bound", action="store_true", help="Calibrate eight extra directions from built-in text")
    bound.add_argument("--fit-bound", action="store_true", help="Fit two- or three-bit codes and scales with an eight-direction quadratic penalty")
    bound.add_argument("--mixed-bound", action="store_true", help="Use 3 bits on 8 calibrated columns per 32 and 2 elsewhere")
    bound.add_argument("--dual-bound", action="store_true", help="Add the L3 bound to the three-bit screen")
    args = parser.parse_args()
    args.shared_axis |= args.lattice
    if args.shared_axis and not (args.bits==2 and args.fit_bound):
        parser.error("Use --shared-axis with --bits 2 --fit-bound")
    if args.sign and not (args.fit_bound or args.mixed_bound):
        parser.error("Use --sign with --fit-bound or --mixed-bound")
    args.subspace_bound |= args.mixed_bound or args.fit_bound
    if args.bits==2 and not args.fit_bound:
        parser.error("Use --bits 2 with --fit-bound")
    if (args.dual_bound or args.subspace_bound) and args.bits == 4:
        parser.error("Use the additional bounds with --bits 3")
    if args.subspace_bound:
        for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
            os.environ[key] = "4"
    for name in args.models:
        source = resolve_model(name)
        if args.verify or location(source, args.bits, args.dual_bound, args.subspace_bound, args.mixed_bound, args.fit_bound, args.shared_axis, args.lattice).exists():
            verify(source, full=True, bits=args.bits, dual=args.dual_bound, subspace=args.subspace_bound, mixed=args.mixed_bound, fit=args.fit_bound, axis=args.shared_axis, lattice=args.lattice)
            print(f"Verified {name} vocabulary screen", flush=True)
        else:
            prepare(source, args.bits, args.dual_bound, args.subspace_bound, args.mixed_bound, args.fit_bound, args.shared_axis, args.lattice)
        if args.sign:
            base = verify(source,bits=args.bits,mixed=args.mixed_bound,fit=args.fit_bound,axis=args.shared_axis, lattice=args.lattice)
            if args.verify or sign_folder(base).exists():
                verify_sign(source,base,full=True)
                print(f"Verified {name} residual signs",flush=True)
            else:
                prepare_sign(source,base)


if __name__ == "__main__":
    main()
