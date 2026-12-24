/// GPU texture + sampler wrappers and a minimal in-engine TGA loader.
/// Textures are RGBA8Unorm by default; `TextureDesc.srgb` selects RGBA8UnormSrgb for color maps.
/// KTX2 files hold BC7 / BC5 blocks (`dawnforge-texc`).
module engine.graphics.texture;

import bindings.wgpu;
import bindings.sdl3 : SDL_Surface;
import engine.assets.image :
    decodeImgBytes = decodeImageBytes,
    decodeImgFile  = decodeImageFile,
    decodeSvgBytesSized,
    surfaceToRgba8;
import engine.assets.ktx2 : isKtx2, Ktx2Image, readKtx2, TextureCodec;
import engine.assets.pak : assetExists, isAssetPakMounted, readAssetBytes;
import engine.gpu.context : GpuContext;
public import engine.graphics.texture_mips :
    alphaCoverageOf, downsampleRgba8, generateMipChainRgba8, linearToSrgb8,
    mipCount, mipExtent, mipTailBytesRgba8, preserveAlphaCoverage, srgb8ToLinear;
import core.lifetime : move;
import engine.core.log;

@safe:

/// Filter mode for sampler creation.
enum TextureFilter : uint {
    nearest,
    linear,
}

/// Address/wrap mode at texture edges.
enum TextureWrap : uint {
    clamp,
    repeat,
    mirror,
}

/// Owned GPU texture + view (RGBA8, `TextureDesc.srgb` decides whether the GPU decodes sRGB on read).
/// Non-copyable, deterministic release.
struct Texture {
    package(engine) WGPUTexture     texture;
    package(engine) WGPUTextureView view;
    uint width;
    uint height;
    /// Number of mip levels (1 = no mip chain).
    uint mipLevels = 1;
    /// Storage format of `texture`.
    WGPUTextureFormat format = WGPUTextureFormat.rgba8Unorm;
    /// Normal map with X and Y only (BC5). `Material.create` sets `MaterialFlags.normalXy` for it.
    bool normalXy = false;

    @disable this(this);

    /// Upload raw RGBA8 pixel data (row-major, top-left origin, 4 bytes/pixel).
    static Texture fromPixels(ref GpuContext gpu, const(ubyte)[] rgba,
                              uint width, uint height) {
        return fromPixels(gpu, rgba, width, height, TextureDesc.init);
    }

    /// Upload RGBA8 pixels. `desc.generateMips` builds a CPU box-filtered mip
    /// chain at load time (never call this from the frame loop).
    static Texture fromPixels(ref GpuContext gpu, const(ubyte)[] rgba,
                              uint width, uint height, TextureDesc desc) {
        assert(rgba.length == cast(size_t) width * height * 4,
               "Texture.fromPixels: pixel buffer size mismatch");

        Texture t;
        t.width  = width;
        t.height = height;
        t.format = desc.format;
        t.mipLevels = desc.generateMips ? mipCount(width, height) : 1;

        t.texture = createTexture2D(gpu, t.format, width, height, 1, t.mipLevels);
        if (t.texture is null)
            fatal("Failed to create WGPU texture");

        uploadRgba8WithMips(gpu, t.texture, 0, rgba, width, height, t.mipLevels, desc);
        t.view = createView(t.texture, t.format, WGPUTextureViewDimension.dim2D, 1);
        return t;
    }

    /// Upload a complete RGBA8 mip chain (level 0 first, tightly packed).
    /// `desc.srgb` selects `rgba8UnormSrgb` (default `rgba8Unorm`).
    static Texture fromMipChain(ref GpuContext gpu, const(ubyte)[] chain, uint width, uint height, uint levels,
                                TextureDesc desc = TextureDesc.init) {
        Texture t;
        t.width = width;
        t.height = height;
        t.mipLevels = levels;
        t.format = desc.format;
        t.texture = createTexture2D(gpu, t.format, width, height, 1, levels);
        if (t.texture is null) fatal("Failed to create WGPU texture");
        size_t off = 0;
        foreach (l; 0 .. levels) {
            immutable w = mipExtent(width, l), h = mipExtent(height, l);
            immutable bytes = cast(size_t) w * h * 4;
            writeLevel(gpu, t.texture, 0, l, chain[off .. off + bytes], w, h, 4);
            off += bytes;
        }
        t.view = createView(t.texture, t.format, WGPUTextureViewDimension.dim2D, 1);
        return t;
    }

    /// Upload a KTX2 image with its own mips. Blocks go to the GPU as they are when
    /// it supports BC and the size is a multiple of 4; otherwise they are decoded
    /// to RGBA8 here (load time only). `srgb` selects the sRGB format.
    static Texture fromKtx2(ref GpuContext gpu, ref const Ktx2Image img, bool srgb, bool forceDecode = false) {
        import engine.assets.bc : BC_BLOCK_BYTES, decodeBcLevel;
        Texture t;
        if (!img.valid) return t;
        immutable bc = img.codec != TextureCodec.rgba8;
        immutable blocks = bc && !forceDecode && img.width % 4 == 0 && img.height % 4 == 0
            && gpu.hasFeature(WGPUFeatureName.textureCompressionBC);
        if (bc && !blocks && !forceDecode)
            warn("Texture: BC blocks decoded to RGBA8 (", img.width, "x", img.height, ")");
        t.width = img.width;
        t.height = img.height;
        t.mipLevels = cast(uint) img.levels.length;
        t.normalXy = blocks && img.codec == TextureCodec.bc5;
        if (!blocks) t.format = srgb && img.codec != TextureCodec.bc5 ? WGPUTextureFormat.rgba8UnormSrgb : WGPUTextureFormat.rgba8Unorm;
        else if (img.codec == TextureCodec.bc5) t.format = WGPUTextureFormat.bc5RgUnorm;
        else t.format = srgb ? WGPUTextureFormat.bc7RgbaUnormSrgb : WGPUTextureFormat.bc7RgbaUnorm;
        t.texture = createTexture2D(gpu, t.format, t.width, t.height, 1, t.mipLevels);
        if (t.texture is null) fatal("Failed to create WGPU texture");
        foreach (l; 0 .. t.mipLevels) {
            immutable w = mipExtent(t.width, l), h = mipExtent(t.height, l);
            if (blocks) {
                immutable bw = (w + 3) / 4, bh = (h + 3) / 4;
                writeBlocks(gpu, t.texture, l, img.levels[l], bw, bh, BC_BLOCK_BYTES);
            } else if (bc) {
                auto rgba = new ubyte[cast(size_t) w * h * 4];
                if (img.codec == TextureCodec.bc7) decodeBcLevel!true(img.levels[l], w, h, rgba);
                else decodeBcLevel!false(img.levels[l], w, h, rgba);
                writeLevel(gpu, t.texture, 0, l, rgba, w, h, 4);
            } else {
                writeLevel(gpu, t.texture, 0, l, img.levels[l], w, h, 4);
            }
        }
        t.view = createView(t.texture, t.format, WGPUTextureViewDimension.dim2D, 1);
        return t;
    }

    /// Load KTX2 bytes; the file says whether it is sRGB.
    static Texture fromKtx2Bytes(ref GpuContext gpu, const(ubyte)[] bytes) {
        string error;
        auto img = readKtx2(bytes, error);
        if (!img.valid) {
            err("KTX2: ", error);
            return Texture.init;
        }
        return fromKtx2(gpu, img, img.srgb);
    }

    /// GPU memory of the texture in bytes, mips included.
    size_t gpuBytes() const pure nothrow @nogc {
        import engine.assets.ktx2 : textureLevelBytes;
        immutable codec = format == WGPUTextureFormat.bc5RgUnorm ? TextureCodec.bc5
            : format == WGPUTextureFormat.bc7RgbaUnorm || format == WGPUTextureFormat.bc7RgbaUnormSrgb ? TextureCodec.bc7
            : TextureCodec.rgba8;
        size_t n = 0;
        foreach (l; 0 .. mipLevels) n += textureLevelBytes(codec, width, height, l);
        return n;
    }

    /// Single-channel 16-bit normalized texture (heightmaps, masks).
    /// Requires the 16-bit-norm device feature; returns an invalid texture
    /// (and logs) when the device cannot create it.
    static Texture fromR16(ref GpuContext gpu, const(ushort)[] texels, uint width, uint height) {
        return fromSingleChannel(gpu, WGPUTextureFormat.r16Unorm, 2,
            () @trusted { return cast(const(ubyte)[]) texels; }(), width, height);
    }

    /// Single-channel 32-bit float texture. Not filterable on stock WebGPU:
    /// sample it with a nearest sampler or `textureLoad`.
    static Texture fromR32F(ref GpuContext gpu, const(float)[] texels, uint width, uint height) {
        return fromSingleChannel(gpu, WGPUTextureFormat.r32Float, 4,
            () @trusted { return cast(const(ubyte)[]) texels; }(), width, height);
    }

    private static Texture fromSingleChannel(ref GpuContext gpu, WGPUTextureFormat fmt, uint bpp,
                                             const(ubyte)[] bytes, uint width, uint height) {
        assert(bytes.length == cast(size_t) width * height * bpp,
               "Texture: single-channel buffer size mismatch");
        Texture t;
        t.width = width;
        t.height = height;
        t.format = fmt;
        t.texture = createTexture2D(gpu, fmt, width, height, 1, 1);
        if (t.texture is null) {
            err("Texture: device cannot create single-channel format ", cast(uint) fmt);
        } else {
            writeLevel(gpu, t.texture, 0, 0, bytes, width, height, bpp);
            t.view = createView(t.texture, fmt, WGPUTextureViewDimension.dim2D, 1);
        }
        return t;
    }

    /// Procedural 2×2 checkerboard — great fallback / missing-texture marker.
    static Texture checker(ref GpuContext gpu, uint size = 64,
                           ubyte[4] a = [255,255,255,255],
                           ubyte[4] b = [40, 40, 40, 255]) {
        auto pixels = new ubyte[size * size * 4];
        immutable half = size / 2;
        foreach (y; 0 .. size) foreach (x; 0 .. size) {
            immutable cell = ((x < half) ^ (y < half));
            immutable idx = (y * size + x) * 4;
            pixels[idx .. idx + 4] = cell ? a[] : b[];
        }
        return fromPixels(gpu, pixels, size, size);
    }

    /// Flat solid-color texture (1×1, cheap).
    /// White disc with a smooth alpha falloff (alpha 1 at the center, 0 at the
    /// edge): the standard particle sprite.
    static Texture softDisc(ref GpuContext gpu, uint size = 64) @trusted {
        auto px = new ubyte[size * size * 4];
        immutable half = size * 0.5f;
        foreach (y; 0 .. size) {
            foreach (x; 0 .. size) {
                immutable dx = (x + 0.5f - half) / half;
                immutable dy = (y + 0.5f - half) / half;
                immutable d = dx * dx + dy * dy;
                float a = d >= 1.0f ? 0.0f : (1.0f - d);
                a = a * a * (3.0f - 2.0f * a); // smoothstep falloff
                immutable i = (y * size + x) * 4;
                px[i] = 255; px[i + 1] = 255; px[i + 2] = 255;
                px[i + 3] = cast(ubyte)(a * 255.0f + 0.5f);
            }
        }
        return fromPixels(gpu, px, size, size);
    }

    static Texture solid(ref GpuContext gpu, ubyte r, ubyte g, ubyte bl, ubyte a = 255) @trusted {
        ubyte[4] px = [r, g, bl, a];
        return fromPixels(gpu, px[], 1, 1);
    }

    /// Load an uncompressed 24/32-bit TGA file (bottom-left origin) from mounted pak or disk.
    static Texture fromTgaFile(ref GpuContext gpu, string path, TextureDesc desc = TextureDesc.init) {
        ubyte[] bytes;
        if (!readAssetBytes(path, bytes)) { err("Failed to read TGA file: " ~ path); return Texture.init; }
        return fromTgaBytes(gpu, bytes, desc);
    }

    /// Decode TGA bytes (type 2 RGB uncompressed, 24 or 32 bpp).
    static Texture fromTgaBytes(ref GpuContext gpu, const(ubyte)[] bytes, TextureDesc desc = TextureDesc.init) {
        if (bytes.length < 18) {
            err("TGA: truncated header");
            return Texture.init;
        }
        immutable idLen      = bytes[0];
        immutable colorMap   = bytes[1];
        immutable imageType  = bytes[2];
        immutable width      = cast(uint)(bytes[12] | (bytes[13] << 8));
        immutable height     = cast(uint)(bytes[14] | (bytes[15] << 8));
        immutable bpp        = bytes[16];
        immutable descriptor = bytes[17];

        if (colorMap != 0 || imageType != 2 || (bpp != 24 && bpp != 32)) {
            err("TGA: only uncompressed RGB(A) 24/32 bpp supported");
            return Texture.init;
        }

        immutable pxCount   = cast(size_t) width * height;
        immutable dataStart = 18 + idLen;
        immutable dataSize  = pxCount * (bpp / 8);
        if (bytes.length < dataStart + dataSize) {
            err("TGA: truncated pixel data");
            return Texture.init;
        }

        auto rgba = new ubyte[pxCount * 4];
        const(ubyte)[] src = bytes[dataStart .. dataStart + dataSize];
        immutable flipY = (descriptor & 0x20) == 0; // bottom-left origin by default

        foreach (y; 0 .. height) {
            immutable srcY = flipY ? (height - 1 - y) : y;
            foreach (x; 0 .. width) {
                immutable si = (srcY * width + x) * (bpp / 8);
                immutable di = (y    * width + x) * 4;
                // TGA stores BGR(A)
                rgba[di + 0] = src[si + 2];
                rgba[di + 1] = src[si + 1];
                rgba[di + 2] = src[si + 0];
                rgba[di + 3] = bpp == 32 ? src[si + 3] : 0xFF;
            }
        }

        return fromPixels(gpu, rgba, width, height, desc);
    }

    /// Decode PNG/JPG/BMP/QOI/GIF/WEBP/SVG/TGA image bytes into an RGBA8 buffer via SDL3_image.
    static bool decodeImageBytes(
        const(ubyte)[] bytes,
        out ubyte[] outRgba,
        out uint outWidth,
        out uint outHeight,
        const(char)* typeHint = null
    ) @trusted {
        return decodeImgBytes(bytes, outRgba, outWidth, outHeight, typeHint);
    }

    /// Create a GPU `Texture` by converting an `SDL_Surface*` to RGBA8.
    static Texture fromSurface(ref GpuContext gpu, SDL_Surface* surf) @trusted {
        ubyte[] rgba;
        uint w, h;
        if (!surfaceToRgba8(surf, rgba, w, h)) return Texture.init;
        return fromPixels(gpu, rgba, w, h);
    }

    /// Rasterize an in-memory SVG document at `(targetW, targetH)` into a GPU `Texture`.
    static Texture fromSvgBytes(ref GpuContext gpu, const(ubyte)[] svgBytes, uint targetW, uint targetH) {
        ubyte[] rgba;
        uint w, h;
        if (!decodeSvgBytesSized(svgBytes, targetW, targetH, rgba, w, h)) return Texture.init;
        return fromPixels(gpu, rgba, w, h);
    }

    /// Load an image (PNG, JPG, TGA, BMP, QOI, SVG, etc.) from in-memory file bytes into a GPU Texture.
    static Texture fromImageBytes(ref GpuContext gpu, const(ubyte)[] bytes, const(char)* typeHint = null,
                                  TextureDesc desc = TextureDesc.init) @trusted {
        if (isKtx2(bytes)) return fromKtx2Desc(gpu, bytes, desc);
        ubyte[] rgba;
        uint w, h;
        if (!decodeImageBytes(bytes, rgba, w, h, typeHint)) return Texture.init;
        return fromPixels(gpu, rgba, w, h, desc);
    }

    /// Load an image (PNG, JPG, TGA, BMP, QOI, SVG, WEBP, etc.) from disk or mounted `GEPK` pak into a GPU Texture.
    static Texture fromImageFile(ref GpuContext gpu, scope const(char)[] path,
                                 TextureDesc desc = TextureDesc.init) {
        if (desc.compressed) {
            auto t = fromSidecar(gpu, path, desc);
            if (t.valid) return move(t);
        }
        if (isKtx2Path(path)) {
            ubyte[] bytes;
            if (!readAssetBytes(path, bytes)) {
                err("Texture.fromImageFile: file not found");
                return Texture.init;
            }
            return fromKtx2Desc(gpu, bytes, desc);
        }
        if (isAssetPakMounted()) {
            ubyte[] bytes;
            if (!readAssetBytes(path, bytes)) {
                err("Texture.fromImageFile: asset not found in mounted pak");
                return Texture.init;
            }
            return fromImageBytes(gpu, bytes, null, desc);
        }
        import std.file : exists;
        if (!exists(path)) {
            err("Texture.fromImageFile: file not found");
            return Texture.init;
        }
        ubyte[] rgba;
        uint w, h;
        if (!decodeImgFile(path, rgba, w, h)) {
            err("Texture.fromImageFile: failed to decode image");
            return Texture.init;
        }
        return fromPixels(gpu, rgba, w, h, desc);
    }

    /// `<name>.ktx2` beside `path`, when it exists and is readable.
    package(engine) static Texture fromSidecar(ref GpuContext gpu, scope const(char)[] path, TextureDesc desc) {
        auto side = ktx2Sidecar(path);
        ubyte[] bytes;
        if (!assetExists(side) || !readAssetBytes(side, bytes)) return Texture.init;
        return fromKtx2Desc(gpu, bytes, desc);
    }

    /// KTX2 under the caller's `srgb` choice, as for any other image.
    private static Texture fromKtx2Desc(ref GpuContext gpu, const(ubyte)[] bytes, TextureDesc desc) {
        string error;
        auto img = readKtx2(bytes, error);
        if (!img.valid) {
            err("KTX2: ", error);
            return Texture.init;
        }
        return fromKtx2(gpu, img, desc.srgb);
    }

    /// Create an empty GPU texture usable as both a render target and a sampled UI/shader texture.
    static Texture createRenderTarget(ref GpuContext gpu, uint width, uint height,
                                      WGPUTextureFormat fmt = WGPUTextureFormat.rgba8Unorm) {
        Texture t;
        if (width > 0 && height > 0) {
            WGPUTextureDescriptor desc;
            desc.usage = WGPUTextureUsage.textureBinding
                       | WGPUTextureUsage.renderAttachment
                       | WGPUTextureUsage.copyDst
                       | WGPUTextureUsage.copySrc;
            desc.dimension = WGPUTextureDimension.dim2D;
            desc.size = WGPUExtent3D(width, height, 1);
            desc.format = fmt;
            desc.mipLevelCount = 1;
            desc.sampleCount = 1;

            auto device = gpu.getDevice();
            auto rawTex = () @trusted { return wgpuDeviceCreateTexture(device, &desc); }();
            if (rawTex is null) {
                err("Texture.createRenderTarget: failed to create texture");
            } else {
                t.width = width;
                t.height = height;
                t.format = fmt;
                t.mipLevels = 1;
                t.texture = rawTex;
                t.view = createView(rawTex, fmt, WGPUTextureViewDimension.dim2D, 1);
            }
        }
        return t;
    }

    /// Opaque UI texture handle compatible with `UiNode.textureHandle`.
    ulong uiHandle() const nothrow @nogc @trusted {
        return view is null ? 0 : cast(ulong) cast(size_t) view;
    }

    bool valid() const nothrow @nogc { return texture !is null; }

    void destroy() nothrow @nogc @trusted {
        if (view !is null)    { wgpuTextureViewRelease(view); view = null; }
        if (texture !is null) { wgpuTextureRelease(texture); texture = null; }
    }
}

/// Upload options for `Texture.fromPixels` and the image loaders.
struct TextureDesc {
    /// Build a full CPU box-filtered mip chain at load time.
    bool generateMips = false;
    /// Treat RGB as a tangent-space normal and re-normalize every mip texel.
    bool normalMap = false;
    /// RGB is sRGB-encoded color: the GPU decodes it to linear on read and mips
    /// are averaged in linear light. Alpha is always linear. Leave it off for
    /// data (normal, ORM, masks). Off by default: RGB is read as linear.
    bool srgb = false;
    /// Alpha-mask cutoff (0 = off): every mip keeps the fraction of texels above
    /// this cutoff that level 0 has, so masked foliage and fences do not thin
    /// out with distance.
    float alphaCoverage = 0;
    /// Use `<name>.ktx2` beside the image when it exists (`dawnforge-texc`). Its
    /// mips are used as they are; `srgb` still selects how colors are read.
    bool compressed = false;

    /// GPU format of the uploaded pixels.
    WGPUTextureFormat format() const pure nothrow @nogc {
        return srgb ? WGPUTextureFormat.rgba8UnormSrgb : WGPUTextureFormat.rgba8Unorm;
    }

    /// Mipmapped sRGB color texture (albedo, emissive).
    static TextureDesc mippedSrgb() pure nothrow @nogc { return TextureDesc(true, false, true); }
    /// Mipmapped color texture read as linear (albedo, ORM, emissive).
    static TextureDesc mipped() pure nothrow @nogc { return TextureDesc(true, false); }
    /// Mipmapped normal map.
    static TextureDesc mippedNormal() pure nothrow @nogc { return TextureDesc(true, true); }
}

/// Path of the compressed version of image `path`.
string ktx2Sidecar(scope const(char)[] path) pure {
    import std.path : stripExtension;
    return (path.stripExtension ~ ".ktx2").idup;
}

private bool isKtx2Path(scope const(char)[] path) pure nothrow @nogc {
    return path.length > 5 && (path[$ - 5 .. $] == ".ktx2" || path[$ - 5 .. $] == ".KTX2");
}

package(engine) WGPUTexture createTexture2D(ref GpuContext gpu, WGPUTextureFormat fmt,
                                            uint width, uint height, uint layers, uint mips) {
    WGPUTextureDescriptor desc;
    desc.usage         = WGPUTextureUsage.textureBinding | WGPUTextureUsage.copyDst;
    desc.dimension     = WGPUTextureDimension.dim2D;
    desc.size          = WGPUExtent3D(width, height, layers);
    desc.format        = fmt;
    desc.mipLevelCount = mips;
    auto device = gpu.getDevice();
    return () @trusted { return wgpuDeviceCreateTexture(device, &desc); }();
}

package(engine) WGPUTextureView createView(WGPUTexture tex, WGPUTextureFormat fmt,
                                           WGPUTextureViewDimension dim, uint layers) {
    WGPUTextureViewDescriptor vd;
    vd.format    = fmt;
    vd.dimension = dim;
    vd.baseArrayLayer = 0;
    vd.arrayLayerCount = layers;
    return () @trusted { return wgpuTextureCreateView(tex, &vd); }();
}

/// Write one mip level of one array layer.
package(engine) void writeLevel(ref GpuContext gpu, WGPUTexture tex, uint layer, uint mip,
                                scope const(ubyte)[] data, uint w, uint h, uint bytesPerPixel) {
    WGPUImageCopyTexture dst;
    dst.texture  = tex;
    dst.mipLevel = mip;
    dst.origin   = WGPUOrigin3D(0, 0, layer);
    WGPUTextureDataLayout layout;
    layout.bytesPerRow  = w * bytesPerPixel;
    layout.rowsPerImage = h;
    WGPUExtent3D extent = WGPUExtent3D(w, h, 1);
    auto queue = gpu.getQueue();
    () @trusted {
        wgpuQueueWriteTexture(queue, &dst, data.ptr, data.length, &layout, &extent);
    }();
}

/// Write one level of a block-compressed texture.
private void writeBlocks(ref GpuContext gpu, WGPUTexture tex, uint mip, scope const(ubyte)[] data,
                         uint blocksWide, uint blocksHigh, uint blockBytes) {
    WGPUImageCopyTexture dst;
    dst.texture  = tex;
    dst.mipLevel = mip;
    WGPUTextureDataLayout layout;
    layout.bytesPerRow  = blocksWide * blockBytes;
    layout.rowsPerImage = blocksHigh;
    auto extent = WGPUExtent3D(blocksWide * 4, blocksHigh * 4, 1);
    auto queue = gpu.getQueue();
    () @trusted {
        wgpuQueueWriteTexture(queue, &dst, data.ptr, data.length, &layout, &extent);
    }();
}

/// Build RGBA8 mip levels `1 .. levels` (level 0 excluded) on the CPU.
/// Safe to call from worker threads.
package(engine) ubyte[] buildMipTailRgba8(scope const(ubyte)[] rgba, uint width, uint height,
                                          uint levels, TextureDesc desc) {
    if (levels <= 1) return null;
    auto tail = new ubyte[mipTailBytesRgba8(width, height, levels)];
    generateMipChainRgba8(rgba, width, height, tail, levels, desc.normalMap, desc.srgb);
    if (desc.alphaCoverage > 0)
        preserveAlphaCoverage(tail, width, height, levels, desc.alphaCoverage,
                              alphaCoverageOf(rgba, width, height, desc.alphaCoverage));
    return tail;
}

/// Upload level 0 plus a pre-built mip tail into `layer`.
package(engine) void uploadRgba8Tail(ref GpuContext gpu, WGPUTexture tex, uint layer,
                                     scope const(ubyte)[] rgba, scope const(ubyte)[] tail,
                                     uint width, uint height, uint levels) {
    writeLevel(gpu, tex, layer, 0, rgba, width, height, 4);
    if (levels <= 1) return;
    size_t off = 0;
    foreach (l; 1 .. levels) {
        immutable lw = mipExtent(width, l), lh = mipExtent(height, l);
        immutable bytes = cast(size_t) lw * lh * 4;
        writeLevel(gpu, tex, layer, l, tail[off .. off + bytes], lw, lh, 4);
        off += bytes;
    }
}

/// Upload level 0 plus a CPU-generated mip tail into `layer`.
private void uploadRgba8WithMips(ref GpuContext gpu, WGPUTexture tex, uint layer,
                                 const(ubyte)[] rgba, uint width, uint height,
                                 uint levels, TextureDesc desc) {
    auto tail = buildMipTailRgba8(rgba, width, height, levels, desc);
    uploadRgba8Tail(gpu, tex, layer, rgba, tail, width, height, levels);
}

/**
 * Owned RGBA8 `texture_2d_array` (terrain splat layers, decal atlases).
 * Every layer shares one size and mip count. Bind `view` as `texture_2d_array<f32>`.
 */
struct TextureArray {
    package(engine) WGPUTexture     texture;
    package(engine) WGPUTextureView view;
    uint width;
    uint height;
    uint layers;
    uint mipLevels = 1;
    /// Storage format of `texture`.
    WGPUTextureFormat format = WGPUTextureFormat.rgba8Unorm;

    @disable this(this);

    /// One RGBA8 buffer (`width*height*4` bytes) per layer. Load time only.
    static TextureArray fromLayers(ref GpuContext gpu, scope const(ubyte)[][] layersRgba,
                                   uint width, uint height, TextureDesc desc = TextureDesc.init) {
        TextureArray a;
        if (layersRgba.length == 0) {
            err("TextureArray.fromLayers: no layers");
            return a;
        }
        a.width = width;
        a.height = height;
        a.layers = cast(uint) layersRgba.length;
        a.mipLevels = desc.generateMips ? mipCount(width, height) : 1;
        a.format = desc.format;
        a.texture = createTexture2D(gpu, a.format, width, height, a.layers, a.mipLevels);
        if (a.texture is null) {
            err("TextureArray: failed to create texture");
            return a;
        }
        foreach (i, layer; layersRgba)
            assert(layer.length == cast(size_t) width * height * 4,
                   "TextureArray.fromLayers: layer size mismatch");
        version (WebAssembly) {
            foreach (i, layer; layersRgba)
                uploadRgba8WithMips(gpu, a.texture, cast(uint) i, layer, width, height, a.mipLevels, desc);
        } else {
            if (layersRgba.length > 1 && desc.generateMips && cast(size_t) width * height >= 16_384) {
                auto tails = new ubyte[][layersRgba.length];
                () @trusted {
                    import std.parallelism : parallel;
                    import std.range : iota;
                    foreach (i; parallel(iota(layersRgba.length), 1))
                        tails[i] = buildMipTailRgba8(layersRgba[i], width, height, a.mipLevels, desc);
                }();
                foreach (i, layer; layersRgba)
                    uploadRgba8Tail(gpu, a.texture, cast(uint) i, layer, tails[i], width, height, a.mipLevels);
            } else {
                foreach (i, layer; layersRgba)
                    uploadRgba8WithMips(gpu, a.texture, cast(uint) i, layer, width, height, a.mipLevels, desc);
            }
        }
        a.view = createView(a.texture, a.format, WGPUTextureViewDimension.dim2DArray, a.layers);
        return a;
    }

    /// Upload pre-built full RGBA8 mip chains (level 0 first, tightly packed) per layer.
    /// `desc.srgb` selects `rgba8UnormSrgb` (default `rgba8Unorm`).
    static TextureArray fromMipChains(ref GpuContext gpu, scope const(ubyte)[][] chains,
                                      uint width, uint height, uint levels,
                                      TextureDesc desc = TextureDesc.init) {
        TextureArray a;
        if (chains.length == 0) {
            err("TextureArray.fromMipChains: no layers");
            return a;
        }
        a.width = width;
        a.height = height;
        a.layers = cast(uint) chains.length;
        a.mipLevels = levels;
        a.format = desc.format;
        a.texture = createTexture2D(gpu, a.format, width, height, a.layers, levels);
        if (a.texture is null) {
            err("TextureArray: failed to create texture");
            return a;
        }
        foreach (i, chain; chains) {
            size_t off = 0;
            foreach (l; 0 .. levels) {
                immutable lw = mipExtent(width, l), lh = mipExtent(height, l);
                immutable bytes = cast(size_t) lw * lh * 4;
                writeLevel(gpu, a.texture, cast(uint) i, l, chain[off .. off + bytes], lw, lh, 4);
                off += bytes;
            }
        }
        a.view = createView(a.texture, a.format, WGPUTextureViewDimension.dim2DArray, a.layers);
        return a;
    }

    bool valid() const nothrow @nogc { return texture !is null; }

    void destroy() nothrow @nogc @trusted {
        if (view !is null)    { wgpuTextureViewRelease(view); view = null; }
        if (texture !is null) { wgpuTextureRelease(texture); texture = null; }
    }
}

/// Sampler options. `maxAnisotropy` is clamped to 1..16; WebGPU only allows
/// anisotropy with linear min/mag/mip filtering, so `nearest` forces 1.
struct SamplerDesc {
    TextureFilter filter = TextureFilter.linear;
    TextureWrap wrap = TextureWrap.repeat;
    ushort maxAnisotropy = 1;
}

/// Pure translation of `SamplerDesc` into the WGPU descriptor.
WGPUSamplerDescriptor samplerDescriptorFor(SamplerDesc d) pure nothrow @nogc {
    WGPUFilterMode fm = d.filter == TextureFilter.linear
        ? WGPUFilterMode.linear : WGPUFilterMode.nearest;
    WGPUMipmapFilterMode mip = d.filter == TextureFilter.linear
        ? WGPUMipmapFilterMode.linear : WGPUMipmapFilterMode.nearest;
    WGPUAddressMode am;
    final switch (d.wrap) {
        case TextureWrap.clamp:  am = WGPUAddressMode.clampToEdge;  break;
        case TextureWrap.repeat: am = WGPUAddressMode.repeat;       break;
        case TextureWrap.mirror: am = WGPUAddressMode.mirrorRepeat; break;
    }
    WGPUSamplerDescriptor desc;
    desc.addressModeU = am;
    desc.addressModeV = am;
    desc.addressModeW = am;
    desc.magFilter    = fm;
    desc.minFilter    = fm;
    desc.mipmapFilter = mip;
    desc.lodMinClamp  = 0.0f;
    desc.lodMaxClamp  = 32.0f;
    ushort aniso = d.maxAnisotropy < 1 ? 1 : (d.maxAnisotropy > 16 ? 16 : d.maxAnisotropy);
    if (d.filter != TextureFilter.linear) aniso = 1;
    desc.maxAnisotropy = aniso;
    return desc;
}

/// Owned GPU sampler. Reusable across textures / materials.
struct Sampler {
    package(engine) WGPUSampler sampler;

    @disable this(this);

    static Sampler create(ref GpuContext gpu,
                          TextureFilter filter = TextureFilter.linear,
                          TextureWrap wrap = TextureWrap.repeat) {
        return create(gpu, SamplerDesc(filter, wrap, 1));
    }

    /// Sampler with explicit anisotropy (4×/8× recommended for ground and roads).
    static Sampler create(ref GpuContext gpu, SamplerDesc d) {
        auto desc = samplerDescriptorFor(d);
        auto device = gpu.getDevice();
        Sampler s;
        s.sampler = () @trusted { return wgpuDeviceCreateSampler(device, &desc); }();
        if (s.sampler is null) fatal("Failed to create sampler");
        return s;
    }

    void destroy() nothrow @nogc @trusted {
        if (sampler !is null) { wgpuSamplerRelease(sampler); sampler = null; }
    }
}

unittest {
    // Valid 1x1 red RGBA PNG (70 bytes)
    static immutable ubyte[70] red1x1Png = [
        0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A,
        0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52,
        0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
        0x08, 0x06, 0x00, 0x00, 0x00, 0x1F, 0x15, 0xC4,
        0x89, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x44, 0x41,
        0x54, 0x78, 0x9C, 0x63, 0xF8, 0xCF, 0xC0, 0xF0,
        0x1F, 0x00, 0x05, 0x00, 0x01, 0xFF, 0x89, 0x99,
        0x3D, 0x1D, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45,
        0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
    ];
    ubyte[] rgba;
    uint w, h;
    assert(Texture.decodeImageBytes(red1x1Png, rgba, w, h));
    assert(w == 1 && h == 1);
    assert(rgba == [255, 0, 0, 255]);
}

@("texture.descFormat") pure nothrow @nogc unittest {
    assert(TextureDesc.init.format == WGPUTextureFormat.rgba8Unorm);
    assert(TextureDesc.mipped().format == WGPUTextureFormat.rgba8Unorm);
    assert(TextureDesc.mippedNormal().format == WGPUTextureFormat.rgba8Unorm);
    assert(TextureDesc.mippedSrgb().format == WGPUTextureFormat.rgba8UnormSrgb);
}

@("texture.samplerDesc") pure nothrow @nogc unittest {
    auto d = samplerDescriptorFor(SamplerDesc(TextureFilter.linear, TextureWrap.repeat, 8));
    assert(d.maxAnisotropy == 8 && d.mipmapFilter == WGPUMipmapFilterMode.linear);
    assert(samplerDescriptorFor(SamplerDesc(TextureFilter.linear, TextureWrap.clamp, 64)).maxAnisotropy == 16);
    assert(samplerDescriptorFor(SamplerDesc(TextureFilter.linear, TextureWrap.clamp, 0)).maxAnisotropy == 1);
    // Anisotropy requires linear filtering: nearest forces 1.
    assert(samplerDescriptorFor(SamplerDesc(TextureFilter.nearest, TextureWrap.repeat, 8)).maxAnisotropy == 1);
    assert(d.lodMaxClamp == 32.0f);
}
