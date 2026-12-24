/// Pure CPU RGBA8 mipmap generation, sRGB conversion (with a 4096-entry lookup
/// table verified against exact thresholds), and alpha-coverage preservation.
/// Safe to run on worker threads with zero GPU dependencies.
module engine.graphics.texture_mips;

@safe:

/// Number of mip levels for a full chain down to 1×1.
uint mipCount(uint width, uint height) pure nothrow @nogc {
    uint m = width > height ? width : height;
    uint levels = 1;
    while (m > 1) {
        m >>= 1;
        levels++;
    }
    return levels;
}

/// Size of mip `level` along one axis (never below 1).
uint mipExtent(uint base, uint level) pure nothrow @nogc {
    immutable v = base >> level;
    return v == 0 ? 1 : v;
}

/// Bytes needed for RGBA8 mip levels `1 .. levels` (level 0 excluded).
size_t mipTailBytesRgba8(uint width, uint height, uint levels) pure nothrow @nogc {
    size_t total = 0;
    foreach (l; 1 .. levels)
        total += cast(size_t) mipExtent(width, l) * mipExtent(height, l) * 4;
    return total;
}

/**
 * Downsample one RGBA8 level with a 2×2 box filter. Odd source sizes clamp
 * the second tap to the edge, so non-power-of-two images work. When
 * `normalMap` is set, RGB is decoded as a unit vector, averaged and
 * re-normalized. When `srgb` is set, RGB is averaged in linear light. Alpha is
 * always averaged as is.
 */
void downsampleRgba8(scope const(ubyte)[] src, uint sw, uint sh,
                     scope ubyte[] dst, uint dw, uint dh, bool normalMap, bool srgb = false) pure nothrow @nogc {
    assert(src.length >= cast(size_t) sw * sh * 4 && dst.length >= cast(size_t) dw * dh * 4);
    foreach (y; 0 .. dh) {
        immutable y0 = y * 2 < sh ? y * 2 : sh - 1;
        immutable y1 = y0 + 1 < sh ? y0 + 1 : y0;
        foreach (x; 0 .. dw) {
            immutable x0 = x * 2 < sw ? x * 2 : sw - 1;
            immutable x1 = x0 + 1 < sw ? x0 + 1 : x0;
            immutable size_t a = (cast(size_t) y0 * sw + x0) * 4;
            immutable size_t b = (cast(size_t) y0 * sw + x1) * 4;
            immutable size_t c = (cast(size_t) y1 * sw + x0) * 4;
            immutable size_t d = (cast(size_t) y1 * sw + x1) * 4;
            immutable size_t o = (cast(size_t) y * dw + x) * 4;
            if (normalMap) {
                float[3] n = 0;
                immutable size_t[4] taps = [a, b, c, d];
                foreach (ch; 0 .. 3) {
                    foreach (idx; taps)
                        n[ch] += src[idx + ch] / 127.5f - 1.0f;
                }
                immutable len2 = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
                if (len2 > 1e-12f) {
                    immutable inv = 1.0f / sqrtF(len2);
                    foreach (ch; 0 .. 3) n[ch] *= inv;
                } else {
                    n = [0.0f, 0.0f, 1.0f];
                }
                foreach (ch; 0 .. 3) {
                    float v = (n[ch] * 0.5f + 0.5f) * 255.0f + 0.5f;
                    dst[o + ch] = cast(ubyte)(v < 0 ? 0 : (v > 255 ? 255 : v));
                }
            } else if (srgb) {
                foreach (ch; 0 .. 3)
                    dst[o + ch] = linearToSrgb8((srgb8ToLinear[src[a + ch]] + srgb8ToLinear[src[b + ch]]
                                               + srgb8ToLinear[src[c + ch]] + srgb8ToLinear[src[d + ch]]) * 0.25f);
            } else {
                foreach (ch; 0 .. 3)
                    dst[o + ch] = cast(ubyte)((src[a + ch] + src[b + ch] + src[c + ch] + src[d + ch] + 2) / 4);
            }
            dst[o + 3] = cast(ubyte)((src[a + 3] + src[b + 3] + src[c + 3] + src[d + 3] + 2) / 4);
        }
    }
}

/// Fill `dst` with RGBA8 levels `1 .. levels` packed back to back
/// (`mipTailBytesRgba8` bytes). Level 0 is `src` itself.
void generateMipChainRgba8(scope const(ubyte)[] src, uint width, uint height,
                           scope ubyte[] dst, uint levels, bool normalMap = false,
                           bool srgb = false) pure nothrow @nogc {
    assert(dst.length >= mipTailBytesRgba8(width, height, levels));
    const(ubyte)[] prev = src;
    uint pw = width, ph = height;
    size_t off = 0;
    foreach (l; 1 .. levels) {
        immutable lw = mipExtent(width, l), lh = mipExtent(height, l);
        immutable bytes = cast(size_t) lw * lh * 4;
        downsampleRgba8(prev, pw, ph, dst[off .. off + bytes], lw, lh, normalMap, srgb);
        prev = dst[off .. off + bytes];
        pw = lw;
        ph = lh;
        off += bytes;
    }
}

/// sRGB transfer function of one 8-bit code, decoded to linear light.
immutable float[256] srgb8ToLinear = () {
    float[256] t;
    foreach (i; 0 .. 256) t[i] = srgbToLinear(i / 255.0);
    return t;
}();

/// Linear value where code `i` ends and code `i + 1` begins.
private immutable float[255] srgb8Thresholds = () {
    float[255] t;
    foreach (i; 0 .. 255) t[i] = srgbToLinear((i + 0.5) / 255.0);
    return t;
}();

/// Fraction of the surface that an alpha test at `cutoff` (0..1) keeps when the
/// level is read with bilinear filtering (wrapped), alpha multiplied by `scale`
/// first. Texels alone are not enough: thin shapes such as a wire grid can keep
/// their texel count and still vanish once filtered.
/// Uses a fixed low-discrepancy sample set, so the cost does not grow with size.
float alphaCoverageOf(scope const(ubyte)[] rgba, uint width, uint height, float cutoff,
                      float scale = 1) pure nothrow @nogc {
    if (width == 0 || height == 0) return 0;
    assert(rgba.length == cast(size_t) width * height * 4, "alphaCoverageOf: pixel buffer size mismatch");
    enum uint SAMPLES = 32_768;
    immutable float threshold = cutoff * 255.0f;
    float alphaAt(uint x, uint y) {
        immutable v = rgba[(cast(size_t) y * width + x) * 4 + 3] * scale + 0.5f;
        return cast(uint)(v > 255.0f ? 255.0f : v);
    }
    uint pass = 0;
    foreach (i; 0 .. SAMPLES) {
        // R2 sequence in 32-bit fixed point.
        immutable uint u = 0xC13F_A9A9u * (i + 1), v = 0x91E1_0DA5u * (i + 1);
        immutable ulong px = cast(ulong) u * width, py = cast(ulong) v * height;
        immutable uint x0 = cast(uint)(px >> 32), y0 = cast(uint)(py >> 32);
        immutable float fx = cast(uint) px * (1.0f / 4_294_967_296.0f);
        immutable float fy = cast(uint) py * (1.0f / 4_294_967_296.0f);
        immutable uint x1 = x0 + 1 == width ? 0 : x0 + 1, y1 = y0 + 1 == height ? 0 : y0 + 1;
        immutable float top = alphaAt(x0, y0) * (1 - fx) + alphaAt(x1, y0) * fx;
        immutable float bottom = alphaAt(x0, y1) * (1 - fx) + alphaAt(x1, y1) * fx;
        if (top * (1 - fy) + bottom * fy >= threshold) pass++;
    }
    return cast(float) pass / SAMPLES;
}

/// Rescale the alpha of every level of a packed mip tail so each level keeps
/// `coverage` (`alphaCoverageOf` of level 0) at `cutoff`. RGB is untouched.
void preserveAlphaCoverage(scope ubyte[] tail, uint width, uint height, uint levels,
                           float cutoff, float coverage) pure nothrow @nogc {
    size_t off = 0;
    foreach (l; 1 .. levels) {
        immutable lw = mipExtent(width, l), lh = mipExtent(height, l);
        immutable bytes = cast(size_t) lw * lh * 4;
        auto level = tail[off .. off + bytes];
        off += bytes;
        float errorAt(float scale) {
            return alphaCoverageOf(level, lw, lh, cutoff, scale) - coverage;
        }
        immutable now = errorAt(1);
        // Close enough already (opaque and empty levels end here unchanged).
        if (now > -0.002f && now < 0.002f) continue;
        // Coverage grows with the scale: bisect.
        float lo = now > 0 ? 0 : 1, hi = now > 0 ? 1 : 64;
        foreach (_; 0 .. 12) {
            immutable mid = (lo + hi) * 0.5f;
            if (errorAt(mid) < 0) lo = mid;
            else hi = mid;
        }
        immutable float eLo = errorAt(lo), eHi = errorAt(hi);
        immutable scale = -eLo < eHi ? lo : hi;
        for (size_t i = 3; i < level.length; i += 4) {
            immutable v = level[i] * scale + 0.5f;
            level[i] = cast(ubyte)(v > 255.0f ? 255.0f : v);
        }
    }
}

private float srgbToLinear(double v) pure nothrow @nogc {
    import std.math : pow;
    return cast(float)(v <= 0.04045 ? v / 12.92 : pow((v + 0.055) / 1.055, 2.4));
}

private immutable ubyte[4096] linearToSrgb8Base = () {
    ubyte[4096] lut;
    ubyte c = 0;
    foreach (i; 0 .. 4096) {
        immutable float v = i / 4095.0f;
        while (c < 255 && v >= srgb8Thresholds[c]) c++;
        lut[i] = c;
    }
    return lut;
}();

/// Encode a linear value as the nearest 8-bit sRGB code.
ubyte linearToSrgb8(float v) pure nothrow @nogc {
    if (!(v > 0.0f)) return 0;
    if (v >= 1.0f) return 255;
    immutable size_t idx = cast(size_t)(v * 4095.0f);
    ubyte c = linearToSrgb8Base[idx < 4096 ? idx : 4095];
    while (c < 255 && v >= srgb8Thresholds[c]) c++;
    while (c > 0 && v < srgb8Thresholds[c - 1]) c--;
    return c;
}

private float sqrtF(float v) pure nothrow @nogc {
    import core.math : sqrt;
    return sqrt(v);
}

@("texture.mipCount") pure nothrow @nogc unittest {
    assert(mipCount(1, 1) == 1);
    assert(mipCount(4, 4) == 3);
    assert(mipCount(5, 3) == 3);
    assert(mipCount(1024, 1) == 11);
    assert(mipExtent(5, 1) == 2 && mipExtent(5, 2) == 1 && mipExtent(5, 7) == 1);
    assert(mipTailBytesRgba8(4, 4, 3) == (4 + 1) * 4);
}

@("texture.mipChainBox") @safe unittest {
    ubyte[4 * 4 * 4] src;
    foreach (y; 0 .. 4) foreach (x; 0 .. 4) {
        immutable v = cast(ubyte)(x < 2 ? 0 : 200);
        src[(y * 4 + x) * 4 .. (y * 4 + x) * 4 + 4] = [v, v, v, 255];
    }
    ubyte[(4 + 1) * 4] tail;
    generateMipChainRgba8(src[], 4, 4, tail[], 3);
    assert(tail[0] == 0 && tail[4] == 200 && tail[8] == 0 && tail[12] == 200);
    assert(tail[3] == 255);
    assert(tail[16] == 100 && tail[19] == 255);
}

@("texture.mipChainNpot") @safe unittest {
    ubyte[5 * 3 * 4] src;
    foreach (i; 0 .. 15) src[i * 4 .. i * 4 + 4] = [10, 20, 30, 40];
    ubyte[(2 * 1 + 1) * 4] tail;
    assert(mipTailBytesRgba8(5, 3, 3) == tail.length);
    generateMipChainRgba8(src[], 5, 3, tail[], 3);
    foreach (i; 0 .. 3)
        assert(tail[i * 4 .. i * 4 + 4] == [10, 20, 30, 40]);
}

@("texture.mipChainNormal") @safe unittest {
    ubyte[2 * 2 * 4] src;
    src[0 .. 4] = [217, 128, 217, 255];
    src[4 .. 8] = [38, 128, 217, 255];
    src[8 .. 12] = [217, 128, 217, 255];
    src[12 .. 16] = [38, 128, 217, 255];
    ubyte[4] tail;
    generateMipChainRgba8(src[], 2, 2, tail[], 2, true);
    assert(tail[0] >= 126 && tail[0] <= 129);
    assert(tail[2] >= 253);
}

@("texture.srgbRoundTrip") pure nothrow @nogc unittest {
    foreach (i; 0 .. 256)
        assert(linearToSrgb8(srgb8ToLinear[i]) == i);
    foreach (i; 0 .. 255) {
        immutable th = srgb8Thresholds[i];
        assert(linearToSrgb8(th) == i + 1);
        assert(linearToSrgb8(th * 0.9999f) <= i);
    }
    assert(linearToSrgb8(-1) == 0 && linearToSrgb8(2) == 255);
    assert(linearToSrgb8(float.nan) == 0);
    assert(srgb8ToLinear[128] > 0.2158f && srgb8ToLinear[128] < 0.2159f);
}

@("texture.mipChainSrgb") @safe unittest {
    ubyte[2 * 2 * 4] src = [0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 0];
    ubyte[4] tail;
    generateMipChainRgba8(src[], 2, 2, tail[], 2, false, true);
    assert(tail == [188, 188, 188, 128]);
    foreach (i; 0 .. 4) src[i * 4 .. i * 4 + 4] = [10, 128, 250, 40];
    generateMipChainRgba8(src[], 2, 2, tail[], 2, false, true);
    assert(tail == [10, 128, 250, 40]);
}

@("texture.alphaCoverage") @safe unittest {
    enum N = 64;
    auto src = new ubyte[N * N * 4];
    auto tail = new ubyte[mipTailBytesRgba8(N, N, 7)];
    void check(float cutoff) {
        immutable base = alphaCoverageOf(src, N, N, cutoff);
        generateMipChainRgba8(src, N, N, tail, 7);
        auto kept = tail.dup;
        preserveAlphaCoverage(kept, N, N, 7, cutoff, base);
        size_t off = 0;
        foreach (l; 1 .. 4) {
            immutable e = N >> l;
            immutable c = alphaCoverageOf(kept[off .. off + e * e * 4], e, e, cutoff);
            assert(c > base - 0.05f && c < base + 0.05f);
            off += e * e * 4;
        }
        assert(alphaCoverageOf(tail[off - 8 * 8 * 4 .. off], 8, 8, cutoff) < base * 0.5f);
    }
    uint rng = 0x12345678;
    foreach (i; 0 .. N * N) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        src[i * 4 + 3] = (rng >> 8) % 100 < 30 ? 255 : 0;
    }
    check(0.5f);
    foreach (y; 0 .. N) foreach (x; 0 .. N)
        src[(y * N + x) * 4 + 3] = (x % 32 < 4 || y % 32 < 4) ? 255 : 0;
    check(0.6f);
    foreach (fill; [255, 0]) {
        src[] = cast(ubyte) fill;
        generateMipChainRgba8(src, N, N, tail, 7);
        preserveAlphaCoverage(tail, N, N, 7, 0.5f, alphaCoverageOf(src, N, N, 0.5f));
        foreach (v; tail) assert(v == fill);
    }
}
