/// Frame capture & readback helper for `Renderer`, including offscreen capture fallback
/// when the swapchain surface does not support `WGPUTextureUsage.copySrc` (e.g. OpenGL).
module engine.gpu.renderer_capture;

import bindings.wgpu;
import engine.core.log;
import engine.gpu.post_util : swizzleCaptureRows;

@safe:

package(engine.gpu) struct RendererCapture {
    bool surfaceCopySrc = true;
    WGPUTexture captureTarget;
    WGPUTextureView captureTargetView;
    uint captureTargetW, captureTargetH;
    WGPUBuffer captureBuf;
    uint captureStride, captureW, captureH;
    bool captureFilled;

    void request(WGPUDevice device, uint outW, uint outH) nothrow @nogc @trusted {
        if (captureBuf !is null || outW == 0 || outH == 0) return;
        captureFilled = false;
        captureW = outW;
        captureH = outH;
        captureStride = (captureW * 4 + 255) & ~255u;
        WGPUBufferDescriptor bd;
        bd.usage = WGPUBufferUsage.copyDst | WGPUBufferUsage.mapRead;
        bd.size = cast(ulong) captureStride * captureH;
        captureBuf = wgpuDeviceCreateBuffer(device, &bd);
    }

    bool ready() const nothrow @nogc { return captureBuf !is null && captureFilled; }

    bool needsOffscreenTarget() const nothrow @nogc {
        return captureBuf !is null && !captureFilled && !surfaceCopySrc;
    }

    bool ensureTarget(WGPUDevice device, uint outW, uint outH, WGPUTextureFormat surfaceFormat) nothrow @nogc @trusted {
        if (captureTarget !is null && captureTargetW == outW && captureTargetH == outH)
            return captureTargetView !is null;
        releaseTarget();
        if (device is null || outW == 0 || outH == 0) return false;
        WGPUTextureDescriptor td;
        td.usage = WGPUTextureUsage.renderAttachment | WGPUTextureUsage.textureBinding | WGPUTextureUsage.copySrc;
        td.dimension = WGPUTextureDimension.dim2D;
        td.size = WGPUExtent3D(outW, outH, 1);
        td.format = surfaceFormat;
        td.mipLevelCount = 1;
        td.sampleCount = 1;
        captureTarget = wgpuDeviceCreateTexture(device, &td);
        if (captureTarget is null) return false;
        WGPUTextureViewDescriptor vd;
        vd.format = surfaceFormat;
        vd.dimension = WGPUTextureViewDimension.dim2D;
        captureTargetView = wgpuTextureCreateView(captureTarget, &vd);
        if (captureTargetView is null) {
            wgpuTextureRelease(captureTarget);
            captureTarget = null;
            return false;
        }
        captureTargetW = outW;
        captureTargetH = outH;
        return true;
    }

    void releaseTarget() nothrow @nogc @trusted {
        if (captureTargetView !is null) { wgpuTextureViewRelease(captureTargetView); captureTargetView = null; }
        if (captureTarget !is null) { wgpuTextureRelease(captureTarget); captureTarget = null; }
        captureTargetW = 0;
        captureTargetH = 0;
    }

    void dropPendingBuffer() nothrow @nogc @trusted {
        if (captureBuf !is null) { wgpuBufferRelease(captureBuf); captureBuf = null; }
        captureFilled = false;
    }

    void encode(WGPUDevice device, WGPUCommandEncoder encoder, WGPUSurface surface,
                WGPUTexture swapTex, bool targetActive, uint outW, uint outH) nothrow @nogc @trusted {
        if (captureBuf is null || captureFilled) return;
        if (!targetActive && surface !is null && !surfaceCopySrc) {
            dropPendingBuffer();
            return;
        }
        if (captureW != outW || captureH != outH) {
            wgpuBufferRelease(captureBuf);
            captureBuf = null;
            request(device, outW, outH);
            if (captureBuf is null) return;
        }
        auto srcTex = targetActive ? captureTarget : swapTex;
        if (srcTex is null) return;
        captureFilled = true;
        WGPUImageCopyTexture src;
        src.texture = srcTex;
        WGPUImageCopyBuffer dst;
        dst.buffer = captureBuf;
        dst.layout.bytesPerRow = captureStride;
        dst.layout.rowsPerImage = captureH;
        immutable size = WGPUExtent3D(captureW, captureH, 1);
        wgpuCommandEncoderCopyTextureToBuffer(encoder, &src, &dst, &size);
    }

    private bool mapBuffer(
        WGPUDevice device, WGPUTextureFormat surfaceFormat,
        out const(ubyte)* mappedPtr, out bool isBgra,
        out uint w, out uint h, out uint stride,
    ) nothrow @nogc @trusted {
        if (captureBuf is null) return false;
        static struct Wait { bool done; bool ok; }
        Wait waitState;
        static extern(C) void onMapped(WGPUMapAsyncStatus status, WGPUStringView, void* u1, void*) nothrow @nogc {
            auto p = cast(Wait*) u1;
            p.ok = status == WGPUMapAsyncStatus.success;
            p.done = true;
        }
        WGPUBufferMapCallbackInfo cb;
        cb.mode = WGPUCallbackMode.allowProcessEvents;
        cb.callback = &onMapped;
        cb.userdata1 = &waitState;
        wgpuBufferMapAsync(captureBuf, WGPUMapMode.read, 0, cast(size_t) captureStride * captureH, cb);
        foreach (_; 0 .. 1000) {
            wgpuDevicePoll(device, WGPU_TRUE, null);
            if (waitState.done) break;
        }
        if (!waitState.ok) return false;

        immutable bool bgra = surfaceFormat == WGPUTextureFormat.bgra8Unorm
                           || surfaceFormat == WGPUTextureFormat.bgra8UnormSrgb;
        immutable bool rgba = surfaceFormat == WGPUTextureFormat.rgba8Unorm
                           || surfaceFormat == WGPUTextureFormat.rgba8UnormSrgb;
        if (!bgra && !rgba) {
            wgpuBufferUnmap(captureBuf);
            return false;
        }
        mappedPtr = cast(const(ubyte)*) wgpuBufferGetConstMappedRange(
            captureBuf, 0, cast(size_t) captureStride * captureH
        );
        if (mappedPtr is null) {
            wgpuBufferUnmap(captureBuf);
            return false;
        }
        isBgra = bgra;
        w = captureW;
        h = captureH;
        stride = captureStride;
        return true;
    }

    ubyte[] read(WGPUDevice device, WGPUTextureFormat surfaceFormat, out uint width, out uint height) @trusted {
        if (!ready()) return null;
        scope(exit) { dropPendingBuffer(); releaseTarget(); }
        const(ubyte)* src = null;
        bool bgra = false;
        uint cw = 0, ch = 0, stride = 0;
        if (!mapBuffer(device, surfaceFormat, src, bgra, cw, ch, stride)) {
            warn("frame capture: map or format check failed");
            return null;
        }
        scope(exit) wgpuBufferUnmap(captureBuf);
        auto outPx = new ubyte[cw * ch * 4];
        swizzleCaptureRows(src, outPx.ptr, cw, ch, stride, bgra);
        width = cw;
        height = ch;
        return outPx;
    }

    bool consumeWith(
        WGPUDevice device, WGPUTextureFormat surfaceFormat,
        scope void function(const(ubyte)* rgba, uint w, uint h, void* user) nothrow @nogc sink,
        void* user,
    ) nothrow @nogc @trusted {
        import core.stdc.stdlib : malloc, free;
        if (!ready() || sink is null) return false;
        scope(exit) { dropPendingBuffer(); releaseTarget(); }
        const(ubyte)* src = null;
        bool bgra = false;
        uint cw = 0, ch = 0, stride = 0;
        if (!mapBuffer(device, surfaceFormat, src, bgra, cw, ch, stride)) return false;
        scope(exit) wgpuBufferUnmap(captureBuf);

        immutable size_t total = cast(size_t) cw * ch * 4;
        auto rgbaBuf = cast(ubyte*) malloc(total);
        if (rgbaBuf is null) return false;
        scope(exit) free(rgbaBuf);

        swizzleCaptureRows(src, rgbaBuf, cw, ch, stride, bgra);
        sink(rgbaBuf, cw, ch, user);
        return true;
    }

    void destroy() nothrow @nogc @trusted {
        dropPendingBuffer();
        releaseTarget();
    }
}
