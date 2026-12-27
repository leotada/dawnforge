/// Platform-decoupled GPU backend fallback policy, surface capability negotiation,
/// render-profile limit checks, and initialization heartbeat.
module engine.gpu.context_policy;

import bindings.wgpu;
import core.time : MonoTime;
import engine.core.log;
import engine.core.pod : isPod;

@safe:

/// POD snapshot of the active GPU adapter (zero GC, fixed buffers).
struct AdapterInfo {
    char[128] deviceName = 0;
    ubyte deviceLen = 0;
    char[64] vendorName = 0;
    ubyte vendorLen = 0;
    WGPUBackendType backend = WGPUBackendType.undefined;
    WGPUAdapterType adapterType = WGPUAdapterType.unknown;
    uint vendorId = 0;
    uint deviceId = 0;

    const(char)[] device() const return pure nothrow @nogc { return deviceName[0 .. deviceLen]; }
    const(char)[] vendor() const return pure nothrow @nogc { return vendorName[0 .. vendorLen]; }

    const(char)[] backendName() const pure nothrow @nogc {
        final switch (backend) {
            case WGPUBackendType.d3d12:     return "DirectX 12";
            case WGPUBackendType.d3d11:     return "DirectX 11";
            case WGPUBackendType.vulkan:    return "Vulkan";
            case WGPUBackendType.openGL:    return "OpenGL";
            case WGPUBackendType.openGLES:  return "OpenGL ES";
            case WGPUBackendType.metal:     return "Metal";
            case WGPUBackendType.webGPU:    return "WebGPU";
            case WGPUBackendType.null_:     return "Null";
            case WGPUBackendType.undefined: return "Unknown";
        }
    }

    bool isIntegrated() const pure nothrow @nogc {
        return adapterType == WGPUAdapterType.integratedGPU;
    }

    bool isSoftware() const pure nothrow @nogc {
        return adapterType == WGPUAdapterType.cpu;
    }

    package void setDevice(scope const(char)[] s) pure nothrow @nogc {
        immutable n = s.length < deviceName.length ? s.length : deviceName.length;
        deviceName[] = 0;
        deviceName[0 .. n] = s[0 .. n];
        deviceLen = cast(ubyte) n;
    }

    package void setVendor(scope const(char)[] s) pure nothrow @nogc {
        immutable n = s.length < vendorName.length ? s.length : vendorName.length;
        vendorName[] = 0;
        vendorName[0 .. n] = s[0 .. n];
        vendorLen = cast(ubyte) n;
    }
}
static assert(isPod!AdapterInfo);

/// Target platform for GPU backend policy selection.
enum GpuPlatform : ubyte {
    linux_,
    windowsNative,
    windowsWine,
    apple,
    android,
    web,
    other,
}

/// Minimum rendering capability profile requested when opening a `GpuContext`.
enum RenderProfile : ubyte {
    /// Full 3D PBR + clustered lighting + compute culling (`Scene3DTextured`).
    render3D,
    /// 2D / UI / post-processing only (no compute or high fragment binding counts required).
    render2D,
}

enum size_t MAX_BACKEND_CANDIDATES = 5;

/// Detect the active runtime platform (kept separate from the pure fallback policy).
GpuPlatform detectGpuPlatform() nothrow @nogc @trusted {
    version (WebAssembly) {
        return GpuPlatform.web;
    } else version (Windows) {
        import core.sys.windows.winbase : GetModuleHandleA, GetProcAddress;
        auto nt = GetModuleHandleA("ntdll.dll");
        immutable isWine = nt !is null && GetProcAddress(nt, "wine_get_version") !is null;
        return isWine ? GpuPlatform.windowsWine : GpuPlatform.windowsNative;
    } else version (Android) {
        return GpuPlatform.android;
    } else version (OSX) {
        return GpuPlatform.apple;
    } else version (iOS) {
        return GpuPlatform.apple;
    } else version (linux) {
        return GpuPlatform.linux_;
    } else {
        return GpuPlatform.other;
    }
}

package(engine.gpu) const(char)[] backendLabel(WGPUBackendType b) pure nothrow @nogc {
    final switch (b) {
        case WGPUBackendType.d3d12:     return "DirectX 12";
        case WGPUBackendType.d3d11:     return "DirectX 11";
        case WGPUBackendType.vulkan:    return "Vulkan";
        case WGPUBackendType.openGL:    return "OpenGL";
        case WGPUBackendType.openGLES:  return "OpenGL ES";
        case WGPUBackendType.metal:     return "Metal";
        case WGPUBackendType.webGPU:    return "WebGPU";
        case WGPUBackendType.null_:     return "Null";
        case WGPUBackendType.undefined: return "Default";
    }
}

/// Build the ordered list of WGPU backends to try when requesting an adapter.
/// Platform-decoupled: `preferred` (e.g. from `DAWNFORGE_WGPU_BACKEND`) is tried
/// first, followed by the platform's best-to-fallback chain and `undefined` (default).
size_t backendFallbackOrder(scope const(WGPUBackendType)[] preferred, GpuPlatform platform,
                            ref WGPUBackendType[MAX_BACKEND_CANDIDATES] outOrder) pure nothrow @nogc {
    size_t n = 0;
    void push(WGPUBackendType b) {
        foreach (i; 0 .. n)
            if (outOrder[i] == b) return;
        if (n < outOrder.length)
            outOrder[n++] = b;
    }
    foreach (b; preferred) {
        if (b != WGPUBackendType.undefined)
            push(b);
    }
    final switch (platform) {
        case GpuPlatform.linux_:
            push(WGPUBackendType.vulkan);
            push(WGPUBackendType.openGL);
            push(WGPUBackendType.undefined);
            break;
        case GpuPlatform.windowsNative:
            push(WGPUBackendType.vulkan);
            push(WGPUBackendType.d3d12);
            push(WGPUBackendType.openGL);
            push(WGPUBackendType.undefined);
            break;
        case GpuPlatform.windowsWine:
            push(WGPUBackendType.vulkan);
            push(WGPUBackendType.d3d12);
            push(WGPUBackendType.openGL);
            push(WGPUBackendType.undefined);
            break;
        case GpuPlatform.android:
            push(WGPUBackendType.vulkan);
            push(WGPUBackendType.openGLES);
            push(WGPUBackendType.undefined);
            break;
        case GpuPlatform.apple:
            push(WGPUBackendType.metal);
            push(WGPUBackendType.undefined);
            break;
        case GpuPlatform.web:
        case GpuPlatform.other:
            push(WGPUBackendType.undefined);
            break;
    }
    return n;
}

/// Convenience overload for a single preferred backend.
size_t backendFallbackOrder(WGPUBackendType requested, GpuPlatform platform,
                            ref WGPUBackendType[MAX_BACKEND_CANDIDATES] outOrder) pure nothrow @nogc {
    if (requested == WGPUBackendType.undefined) {
        WGPUBackendType[0] empty;
        return backendFallbackOrder(empty[], platform, outOrder);
    }
    WGPUBackendType[1] one = [requested];
    return backendFallbackOrder(one[], platform, outOrder);
}

private bool eqAsciiIgnoreCase(scope const(char)[] a, scope const(char)[] b) pure nothrow @nogc {
    if (a.length != b.length) return false;
    foreach (i; 0 .. a.length) {
        char ca = a[i];
        char cb = b[i];
        if (ca >= 'A' && ca <= 'Z') ca = cast(char)(ca + ('a' - 'A'));
        if (cb >= 'A' && cb <= 'Z') cb = cast(char)(cb + ('a' - 'A'));
        if (ca != cb) return false;
    }
    return true;
}

/// Parse a single backend token (`vulkan`, `dx12`, `d3d11`, `gl`, `gles`, `metal`).
WGPUBackendType parseBackendToken(scope const(char)[] token) pure nothrow @nogc {
    size_t s = 0, e = token.length;
    while (s < e && (token[s] == ' ' || token[s] == '\t')) s++;
    while (e > s && (token[e - 1] == ' ' || token[e - 1] == '\t')) e--;
    auto t = token[s .. e];
    if (t.length == 0) return WGPUBackendType.undefined;
    if (eqAsciiIgnoreCase(t, "vulkan") || eqAsciiIgnoreCase(t, "vk"))
        return WGPUBackendType.vulkan;
    if (eqAsciiIgnoreCase(t, "dx12") || eqAsciiIgnoreCase(t, "d3d12"))
        return WGPUBackendType.d3d12;
    if (eqAsciiIgnoreCase(t, "d3d11") || eqAsciiIgnoreCase(t, "dx11"))
        return WGPUBackendType.d3d11;
    if (eqAsciiIgnoreCase(t, "gl") || eqAsciiIgnoreCase(t, "opengl"))
        return WGPUBackendType.openGL;
    if (eqAsciiIgnoreCase(t, "gles") || eqAsciiIgnoreCase(t, "opengles"))
        return WGPUBackendType.openGLES;
    if (eqAsciiIgnoreCase(t, "metal"))
        return WGPUBackendType.metal;
    return WGPUBackendType.undefined;
}

/// Parse a comma-separated backend priority list (e.g. `"vulkan,gl"`).
size_t parseBackendList(scope const(char)[] raw, ref WGPUBackendType[MAX_BACKEND_CANDIDATES] outList) pure nothrow @nogc {
    size_t n = 0;
    size_t start = 0;
    foreach (i; 0 .. raw.length + 1) {
        if (i == raw.length || raw[i] == ',') {
            immutable tok = parseBackendToken(raw[start .. i]);
            if (tok != WGPUBackendType.undefined) {
                bool dup = false;
                foreach (k; 0 .. n)
                    if (outList[k] == tok) { dup = true; break; }
                if (!dup && n < outList.length)
                    outList[n++] = tok;
            }
            start = i + 1;
        }
    }
    return n;
}

package(engine.gpu) size_t parseBackendEnvList(ref WGPUBackendType[MAX_BACKEND_CANDIDATES] outList) nothrow @nogc @trusted {
    import core.stdc.stdlib : getenv;
    import core.stdc.string : strlen;
    const(char)* be = getenv("DAWNFORGE_WGPU_BACKEND");
    if (be is null || be[0] == '\0')
        be = getenv("WGPU_BACKEND");
    if (be is null || be[0] == '\0')
        return 0;
    return parseBackendList(be[0 .. strlen(be)], outList);
}

/// Negotiated swapchain surface configuration derived from `WGPUSurfaceCapabilities`.
struct SurfaceConfigSelection {
    WGPUTextureFormat format = WGPUTextureFormat.bgra8Unorm;
    WGPUPresentMode presentMode = WGPUPresentMode.fifo;
    WGPUCompositeAlphaMode alphaMode = WGPUCompositeAlphaMode.opaque;
    WGPUTextureUsage usage = WGPUTextureUsage.renderAttachment;
}
static assert(isPod!SurfaceConfigSelection);

/// Negotiate surface format, present mode, alpha mode, and usage flags from adapter surface capabilities.
/// Returns `false` when the surface cannot be rendered to (no formats, no present modes, or no `renderAttachment`).
bool negotiateSurfaceConfig(
    scope const(WGPUTextureFormat)[] formats,
    scope const(WGPUPresentMode)[] presentModes,
    scope const(WGPUCompositeAlphaMode)[] alphaModes,
    WGPUTextureUsage supportedUsages,
    WGPUPresentMode requestedPresent,
    bool isWeb,
    out SurfaceConfigSelection sel,
) pure nothrow @nogc {
    if (formats.length == 0 || presentModes.length == 0)
        return false;
    if ((supportedUsages & WGPUTextureUsage.renderAttachment) == 0)
        return false;

    bool hasBgra = false;
    bool hasRgba = false;
    foreach (f; formats) {
        if (f == WGPUTextureFormat.bgra8Unorm) hasBgra = true;
        if (f == WGPUTextureFormat.rgba8Unorm) hasRgba = true;
    }
    if (hasBgra)
        sel.format = WGPUTextureFormat.bgra8Unorm;
    else if (hasRgba)
        sel.format = WGPUTextureFormat.rgba8Unorm;
    else
        sel.format = formats[0];

    if (isWeb) {
        // The browser lists its preferred canvas format first; others cost a copy per frame.
        sel.format = formats[0];
        sel.presentMode = WGPUPresentMode.fifo;
    } else {
        bool hasRequested = false;
        bool hasFifo = false;
        foreach (pm; presentModes) {
            if (pm == requestedPresent) hasRequested = true;
            if (pm == WGPUPresentMode.fifo) hasFifo = true;
        }
        if (hasRequested)
            sel.presentMode = requestedPresent;
        else if (hasFifo)
            sel.presentMode = WGPUPresentMode.fifo;
        else
            sel.presentMode = presentModes[0];
    }

    if (alphaModes.length == 0) {
        sel.alphaMode = WGPUCompositeAlphaMode.auto_;
    } else {
        bool hasOpaque = false;
        foreach (am; alphaModes) {
            if (am == WGPUCompositeAlphaMode.opaque) {
                hasOpaque = true;
                break;
            }
        }
        sel.alphaMode = hasOpaque ? WGPUCompositeAlphaMode.opaque : alphaModes[0];
    }

    sel.usage = WGPUTextureUsage.renderAttachment;
    if ((supportedUsages & WGPUTextureUsage.copySrc) != 0)
        sel.usage = cast(WGPUTextureUsage)(sel.usage | WGPUTextureUsage.copySrc);

    return true;
}

/// Check whether `limits` satisfies the minimum requirements of `profile`.
bool meetsRenderProfileLimits(ref const WGPULimits limits, RenderProfile profile) pure nothrow @nogc {
    static bool limitAtLeast(uint actual, uint minReq) pure nothrow @nogc {
        return actual != WGPU_LIMIT_U32_UNDEFINED && actual >= minReq;
    }
    final switch (profile) {
        case RenderProfile.render3D:
            return limitAtLeast(limits.maxSampledTexturesPerShaderStage, 25)
                && limitAtLeast(limits.maxStorageBuffersPerShaderStage, 7)
                && limitAtLeast(limits.maxComputeInvocationsPerWorkgroup, 64)
                && limitAtLeast(limits.maxBindGroups, 4)
                && limitAtLeast(limits.maxVertexBuffers, 3);
        case RenderProfile.render2D:
            return limitAtLeast(limits.maxSampledTexturesPerShaderStage, 4)
                && limitAtLeast(limits.maxBindGroups, 2);
    }
}

/// Callback invoked periodically during long synchronous GPU initialization or warmup steps
/// so the OS window event queue stays responsive on slow CPUs/APUs.
alias GpuHeartbeatHook = void function() nothrow @nogc @safe;

private GpuHeartbeatHook g_heartbeatHook = null;
private long g_heartbeatIntervalUs = 50_000;
private MonoTime g_lastHeartbeat;
private bool g_hasLastHeartbeat = false;

/// Install (or clear with `null`) the thread-local GPU initialization heartbeat hook.
void setGpuHeartbeat(GpuHeartbeatHook hook, uint minIntervalMs = 50) nothrow @nogc {
    g_heartbeatHook = hook;
    g_heartbeatIntervalUs = cast(long) minIntervalMs * 1000L;
    g_hasLastHeartbeat = false;
    if (hook is null) {
        wgpuCreateRenderPipelineHook = null;
        wgpuCreateComputePipelineHook = null;
    }
}

/// True when a thread-local GPU initialization heartbeat hook is currently registered.
bool hasGpuHeartbeat() nothrow @nogc {
    return g_heartbeatHook !is null;
}

/// True when `backend` allows blocking pipeline creation on a worker thread while the
/// main thread pumps OS window events (OpenGL/OpenGL ES/WebGPU remain main-thread only).
bool supportsOffloadedPipelineCreation(WGPUBackendType backend) pure nothrow @nogc {
    return backend == WGPUBackendType.vulkan
        || backend == WGPUBackendType.d3d12
        || backend == WGPUBackendType.metal;
}

/// Pump the registered heartbeat hook if at least `minIntervalMs` has elapsed (or `force` is true).
void pumpGpuHeartbeat(bool force = false) nothrow @nogc @trusted {
    if (g_heartbeatHook is null) return;
    immutable now = MonoTime.currTime;
    if (!force && g_hasLastHeartbeat) {
        if ((now - g_lastHeartbeat).total!"usecs" < g_heartbeatIntervalUs)
            return;
    }
    g_lastHeartbeat = now;
    g_hasLastHeartbeat = true;
    g_heartbeatHook();
}

unittest {
    WGPUBackendType[MAX_BACKEND_CANDIDATES] ord;
    assert(backendFallbackOrder(WGPUBackendType.undefined, GpuPlatform.linux_, ord) == 3);
    assert(ord[0] == WGPUBackendType.vulkan && ord[1] == WGPUBackendType.openGL && ord[2] == WGPUBackendType.undefined);

    assert(backendFallbackOrder(WGPUBackendType.undefined, GpuPlatform.windowsNative, ord) == 4);
    assert(ord[0] == WGPUBackendType.vulkan && ord[1] == WGPUBackendType.d3d12
        && ord[2] == WGPUBackendType.openGL && ord[3] == WGPUBackendType.undefined);

    assert(backendFallbackOrder(WGPUBackendType.undefined, GpuPlatform.windowsWine, ord) == 4);
    assert(ord[0] == WGPUBackendType.vulkan && ord[1] == WGPUBackendType.d3d12);

    assert(backendFallbackOrder(WGPUBackendType.undefined, GpuPlatform.android, ord) == 3);
    assert(ord[0] == WGPUBackendType.vulkan && ord[1] == WGPUBackendType.openGLES);

    assert(backendFallbackOrder(WGPUBackendType.undefined, GpuPlatform.apple, ord) == 2);
    assert(ord[0] == WGPUBackendType.metal && ord[1] == WGPUBackendType.undefined);

    assert(backendFallbackOrder(WGPUBackendType.undefined, GpuPlatform.web, ord) == 1);
    assert(ord[0] == WGPUBackendType.undefined);

    assert(backendFallbackOrder(WGPUBackendType.openGL, GpuPlatform.windowsNative, ord) == 4);
    assert(ord[0] == WGPUBackendType.openGL && ord[1] == WGPUBackendType.vulkan);

    assert(supportsOffloadedPipelineCreation(WGPUBackendType.vulkan));
    assert(supportsOffloadedPipelineCreation(WGPUBackendType.d3d12));
    assert(supportsOffloadedPipelineCreation(WGPUBackendType.metal));
    assert(!supportsOffloadedPipelineCreation(WGPUBackendType.openGL));
    assert(!supportsOffloadedPipelineCreation(WGPUBackendType.openGLES));
    assert(!supportsOffloadedPipelineCreation(WGPUBackendType.undefined));

    WGPUBackendType[MAX_BACKEND_CANDIDATES] parsed;
    assert(parseBackendList("dx12, gl, vulkan, gl", parsed) == 3);
    assert(parsed[0] == WGPUBackendType.d3d12 && parsed[1] == WGPUBackendType.openGL && parsed[2] == WGPUBackendType.vulkan);
    assert(backendFallbackOrder(parsed[0 .. 3], GpuPlatform.linux_, ord) == 4);
    assert(ord[0] == WGPUBackendType.d3d12 && ord[1] == WGPUBackendType.openGL
        && ord[2] == WGPUBackendType.vulkan && ord[3] == WGPUBackendType.undefined);
}

@("gpu.negotiateSurfaceConfig") unittest {
    SurfaceConfigSelection sel;
    static immutable WGPUTextureFormat[2] fmts = [WGPUTextureFormat.rgba8Unorm, WGPUTextureFormat.bgra8Unorm];
    static immutable WGPUPresentMode[2] pms = [WGPUPresentMode.fifo, WGPUPresentMode.immediate];
    static immutable WGPUCompositeAlphaMode[2] ams = [WGPUCompositeAlphaMode.premultiplied, WGPUCompositeAlphaMode.opaque];

    assert(negotiateSurfaceConfig(fmts[], pms[], ams[], WGPUTextureUsage.renderAttachment, WGPUPresentMode.mailbox, false, sel));
    assert(sel.format == WGPUTextureFormat.bgra8Unorm);
    assert(sel.presentMode == WGPUPresentMode.fifo);
    assert(sel.alphaMode == WGPUCompositeAlphaMode.opaque);
    assert(sel.usage == WGPUTextureUsage.renderAttachment);

    assert(negotiateSurfaceConfig(fmts[], pms[], ams[],
        cast(WGPUTextureUsage)(WGPUTextureUsage.renderAttachment | WGPUTextureUsage.copySrc),
        WGPUPresentMode.immediate, false, sel));
    assert(sel.presentMode == WGPUPresentMode.immediate);
    assert((sel.usage & WGPUTextureUsage.copySrc) != 0);

    assert(!negotiateSurfaceConfig(null, pms[], ams[], WGPUTextureUsage.renderAttachment, WGPUPresentMode.fifo, false, sel));
    assert(!negotiateSurfaceConfig(fmts[], null, ams[], WGPUTextureUsage.renderAttachment, WGPUPresentMode.fifo, false, sel));
    assert(!negotiateSurfaceConfig(fmts[], pms[], ams[], WGPUTextureUsage.copySrc, WGPUPresentMode.fifo, false, sel));
}

@("gpu.renderProfileLimits") unittest {
    WGPULimits full3d;
    full3d.maxSampledTexturesPerShaderStage = 32;
    full3d.maxStorageBuffersPerShaderStage = 8;
    full3d.maxComputeInvocationsPerWorkgroup = 256;
    full3d.maxComputeWorkgroupStorageSize = 16384;
    full3d.maxBindGroups = 4;
    full3d.maxVertexBuffers = 8;
    assert(meetsRenderProfileLimits(full3d, RenderProfile.render3D));
    assert(meetsRenderProfileLimits(full3d, RenderProfile.render2D));

    WGPULimits constrained = full3d;
    constrained.maxStorageBuffersPerShaderStage = 4;
    assert(!meetsRenderProfileLimits(constrained, RenderProfile.render3D));
    assert(meetsRenderProfileLimits(constrained, RenderProfile.render2D));
}

@("gpu.heartbeat") unittest {
    static uint hits = 0;
    static void bump() nothrow @nogc @safe { hits++; }
    hits = 0;
    setGpuHeartbeat(&bump, 5000);
    scope (exit) setGpuHeartbeat(null);
    pumpGpuHeartbeat();
    pumpGpuHeartbeat();
    assert(hits == 1);
    pumpGpuHeartbeat(true);
    assert(hits == 2);
}

// ---------------------------------------------------------------------------
// Callbacks (extern(C) for WGPU)
// ---------------------------------------------------------------------------
version (WebAssembly) {
    package(engine.gpu) struct AsyncRequest(H) {
        H handle;
        bool done;
    }

    package(engine.gpu) extern (C) void onWebRequest(Status, H)(
        Status status, H handle, WGPUStringView message, void* userdata1, void* userdata2,
    ) nothrow @nogc @trusted {
        auto req = cast(AsyncRequest!H*) userdata1;
        if (status == Status.success) req.handle = handle;
        req.done = true;
    }
}

package(engine.gpu) extern(C) void onAdapterReady(
    WGPURequestAdapterStatus status,
    WGPUAdapter adapter,
    WGPUStringView message,
    void* userdata1,
    void* userdata2,
) nothrow @nogc @trusted {
    if (status == WGPURequestAdapterStatus.success) {
        *cast(WGPUAdapter*) userdata1 = adapter;
    }
}

package(engine.gpu) extern(C) void onDeviceReady(
    WGPURequestDeviceStatus status,
    WGPUDevice device,
    WGPUStringView message,
    void* userdata1,
    void* userdata2,
) nothrow @nogc @trusted {
    if (status == WGPURequestDeviceStatus.success) {
        *cast(WGPUDevice*) userdata1 = device;
    }
}

package(engine.gpu) struct SurfaceErrorCapture {
    bool done = false;
    WGPUPopErrorScopeStatus status = WGPUPopErrorScopeStatus.success;
    WGPUErrorType errorType = WGPUErrorType.noError;
}

package(engine.gpu) extern(C) void onSurfacePopErrorScope(
    WGPUPopErrorScopeStatus status,
    WGPUErrorType type,
    WGPUStringView message,
    void* userdata1,
    void* userdata2,
) nothrow @nogc @trusted {
    auto cap = cast(SurfaceErrorCapture*) userdata1;
    if (cap is null) return;
    cap.done = true;
    cap.status = status;
    cap.errorType = type;
}

private const(char)[] stringViewSlice(WGPUStringView sv) nothrow @nogc @trusted {
    import core.stdc.string : strlen;
    if (sv.data is null) return null;
    immutable len = sv.length == WGPU_STRLEN ? strlen(sv.data) : sv.length;
    return len > 0 ? sv.data[0 .. len] : null;
}

package(engine.gpu) extern(C) void onUncapturedError(
    const(WGPUDevice)* device,
    WGPUErrorType type,
    WGPUStringView message,
    void* userdata1,
    void* userdata2,
) nothrow @nogc @trusted {
    auto msg = stringViewSlice(message);
    err("WGPU uncaptured error (type=", cast(uint) type, "): ", msg.length ? msg : "(no message)");
}

package(engine.gpu) extern(C) void onDeviceLost(
    const(WGPUDevice)* device,
    WGPUDeviceLostReason reason,
    WGPUStringView message,
    void* userdata1,
    void* userdata2,
) nothrow @nogc @trusted {
    if (reason == WGPUDeviceLostReason.destroyed) return;
    auto msg = stringViewSlice(message);
    warn("WGPU device lost (reason=", cast(uint) reason, "): ", msg.length ? msg : "(no message)");
}
