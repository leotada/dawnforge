/// GPU context — manages the WGPU instance→adapter→device→surface lifecycle.
/// Wayland-native surface creation for Linux.
module engine.gpu.context;

import bindings.wgpu;
public import engine.gpu.context_policy;
import engine.gpu.pipeline_offload : setGpuPipelineOffload;
import engine.core.pod : isPod;
import engine.platform.window : NativeSurfaceInfo, NativeSurfaceBackend;
import engine.core.log;

version (Windows) {
    private extern (C) void wgpuLogToStderr(uint level, WGPUStringView msg, void*) nothrow @nogc {
        import core.stdc.stdio : fprintf, stderr;
        fprintf(stderr, "[wgpu:%u] %.*s\n", level, cast(int) msg.length, msg.data);
    }

    private void enableWgpuLogFromEnv() nothrow @nogc @trusted {
        import core.stdc.stdlib : atoi, getenv;
        if (const(char)* lv = getenv("WGPU_LOG")) {
            wgpuSetLogCallback(&wgpuLogToStderr, null);
            wgpuSetLogLevel(cast(uint) atoi(lv));
        }
    }
}

@safe:

struct GpuContext {
    private WGPUInstance  instance;
    private WGPUAdapter   adapter;
    private WGPUDevice    device;
    private WGPUQueue     queue;
    private WGPUSurface   surface;
    private WGPUTextureFormat surfaceFormat;
    private WGPUPresentMode presentModeVal;
    private WGPUCompositeAlphaMode alphaModeVal = WGPUCompositeAlphaMode.opaque;
    private WGPUTextureUsage surfaceUsages_ = WGPUTextureUsage.renderAttachment;
    private uint maxTextureDimension2D_ = 0;
    private uint surfW, surfH;
    private RenderProfile profile_ = RenderProfile.render3D;
    private bool supports3D_ = false;
    private bool timestamps; /// device created with timestamp-query features (GPU profiler)
    private AdapterInfo info_;

    @disable this(this);

    private static WGPUSurface createNativeSurface(WGPUInstance instance, NativeSurfaceInfo surfInfo) @trusted {
        WGPUSurfaceSourceWaylandSurface waylandSource;
        WGPUSurfaceSourceXlibWindow x11Source;
        WGPUSurfaceSourceWindowsHWND win32Source;
        WGPUSurfaceSourceAndroidNativeWindow androidSource;
        WGPUSurfaceSourceMetalLayer metalSource;
        WGPUSurfaceSourceCanvasHTMLSelector webCanvasSource;
        WGPUChainedStruct* chainPtr = null;

        final switch (surfInfo.backend) {
            case NativeSurfaceBackend.wayland:
                waylandSource.chain.sType = WGPUSType.surfaceSourceWaylandSurface;
                waylandSource.chain.next  = null;
                waylandSource.display     = surfInfo.displayOrInstance;
                waylandSource.surface     = surfInfo.windowOrSurface;
                chainPtr = cast(WGPUChainedStruct*) &waylandSource;
                break;
            case NativeSurfaceBackend.x11:
                x11Source.chain.sType = WGPUSType.surfaceSourceXlibWindow;
                x11Source.chain.next  = null;
                x11Source.display     = surfInfo.displayOrInstance;
                x11Source.window      = surfInfo.x11Window;
                chainPtr = cast(WGPUChainedStruct*) &x11Source;
                break;
            case NativeSurfaceBackend.win32:
                win32Source.chain.sType = WGPUSType.surfaceSourceWindowsHWND;
                win32Source.chain.next  = null;
                win32Source.hinstance   = surfInfo.displayOrInstance;
                win32Source.hwnd        = surfInfo.windowOrSurface;
                chainPtr = cast(WGPUChainedStruct*) &win32Source;
                break;
            case NativeSurfaceBackend.android:
                androidSource.chain.sType = WGPUSType.surfaceSourceAndroidNativeWindow;
                androidSource.chain.next  = null;
                androidSource.window      = surfInfo.windowOrSurface;
                chainPtr = cast(WGPUChainedStruct*) &androidSource;
                break;
            case NativeSurfaceBackend.metal:
                metalSource.chain.sType = WGPUSType.surfaceSourceMetalLayer;
                metalSource.chain.next  = null;
                metalSource.layer       = surfInfo.windowOrSurface;
                chainPtr = cast(WGPUChainedStruct*) &metalSource;
                break;
            case NativeSurfaceBackend.webCanvas:
                webCanvasSource.chain.sType = WGPUSType.surfaceSourceCanvasHTMLSelector;
                webCanvasSource.chain.next  = null;
                webCanvasSource.selector    = wgpuStringView(
                    surfInfo.canvasSelector !is null ? surfInfo.canvasSelector : "#canvas"
                );
                chainPtr = cast(WGPUChainedStruct*) &webCanvasSource;
                break;
            case NativeSurfaceBackend.none:
                fatal("Cannot create WGPU surface: no native surface provided");
                break;
        }

        WGPUSurfaceDescriptor surfDesc;
        surfDesc.nextInChain = chainPtr;
        auto surf = wgpuInstanceCreateSurface(instance, &surfDesc);
        if (surf is null) {
            fatal("wgpuInstanceCreateSurface failed");
        }
        return surf;
    }

    /// Initialize the full WGPU stack with a multiplatform native surface.
    static void create(ref GpuContext ctx, NativeSurfaceInfo surfInfo,
                       uint width, uint height,
                       WGPUPresentMode presentMode = WGPUPresentMode.fifo,
                       RenderProfile profile = RenderProfile.render3D) @trusted {
        version (Windows) enableWgpuLogFromEnv();
        WGPUInstanceDescriptor instDesc;
        ctx.instance = wgpuCreateInstance(&instDesc);
        if (ctx.instance is null) {
            fatal("wgpuCreateInstance failed");
        }
        version (WebAssembly) wgpuWebInstance = ctx.instance;
        info("WGPU instance created");

        ctx.surface = createNativeSurface(ctx.instance, surfInfo);
        info("WGPU surface created (backend=", cast(int) surfInfo.backend, ")");

        initWithFallback(ctx, false, surfInfo, width, height, presentMode, profile);
        info("GPU context fully initialized (format=", cast(uint) ctx.surfaceFormat,
             ", copySrc=", ctx.surfaceSupportsCopySrc(), ")");
    }

    /// Legacy overload for Wayland display + surface pointers.
    static void create(ref GpuContext ctx, void* wlDisplay, void* wlSurface,
                       uint width, uint height,
                       WGPUPresentMode presentMode = WGPUPresentMode.fifo,
                       RenderProfile profile = RenderProfile.render3D) @trusted {
        import engine.platform.window : NativeSurfaceInfo, NativeSurfaceBackend;
        NativeSurfaceInfo info;
        info.backend = NativeSurfaceBackend.wayland;
        info.displayOrInstance = wlDisplay;
        info.windowOrSurface   = wlSurface;
        create(ctx, info, width, height, presentMode, profile);
    }

    /// Initialize a headless WGPU stack without an OS surface or window.
    static void createHeadless(ref GpuContext ctx, uint width, uint height,
                               WGPUTextureFormat format = WGPUTextureFormat.rgba8Unorm,
                               RenderProfile profile = RenderProfile.render3D) @trusted {
        version (Windows) enableWgpuLogFromEnv();
        WGPUInstanceDescriptor instDesc;
        ctx.instance = wgpuCreateInstance(&instDesc);
        if (ctx.instance is null) {
            fatal("wgpuCreateInstance failed");
        }
        version (WebAssembly) wgpuWebInstance = ctx.instance;
        info("WGPU instance created (headless)");

        ctx.surface = null;
        ctx.surfaceFormat = format;
        ctx.presentModeVal = WGPUPresentMode.fifo;
        ctx.alphaModeVal = WGPUCompositeAlphaMode.opaque;
        ctx.surfaceUsages_ = cast(WGPUTextureUsage)(WGPUTextureUsage.renderAttachment | WGPUTextureUsage.copySrc);
        ctx.surfW = width;
        ctx.surfH = height;

        NativeSurfaceInfo noSurf;
        initWithFallback(ctx, true, noSurf, width, height, WGPUPresentMode.fifo, profile);
        info("Headless GPU context initialized (", width, "x", height, ", format=", cast(uint) format, ")");
    }

    private static WGPUAdapter tryRequestAdapter(WGPUInstance inst, WGPUSurface compatibleSurface,
                                                 WGPUBackendType backendType) @trusted {
        WGPURequestAdapterOptions adapterOpts;
        adapterOpts.compatibleSurface  = compatibleSurface;
        adapterOpts.powerPreference    = WGPUPowerPreference.highPerformance;
        adapterOpts.backendType        = backendType;

        WGPUAdapter result = null;
        WGPURequestAdapterCallbackInfo adapterCb;
        adapterCb.mode      = WGPUCallbackMode.allowProcessEvents;
        adapterCb.callback  = &onAdapterReady;
        adapterCb.userdata1 = cast(void*) &result;

        version (WebAssembly) {
            AsyncRequest!WGPUAdapter adapterReq;
            adapterCb.callback  = &onWebRequest!(WGPURequestAdapterStatus, WGPUAdapter);
            adapterCb.userdata1 = cast(void*) &adapterReq;
            wgpuInstanceRequestAdapter(inst, &adapterOpts, adapterCb);
            while (!adapterReq.done) {
                emscripten_sleep(1);
                wgpuInstanceProcessEvents(inst);
            }
            result = adapterReq.handle;
        } else {
            wgpuInstanceRequestAdapter(inst, &adapterOpts, adapterCb);
            wgpuInstanceProcessEvents(inst);
        }
        return result;
    }

    private static AdapterInfo queryAdapterInfo(WGPUAdapter adapter) @trusted {
        AdapterInfo res;
        WGPUAdapterInfo raw;
        if (wgpuAdapterGetInfo(adapter, &raw) != WGPUStatus.success)
            return res;
        scope (exit) wgpuAdapterInfoFreeMembers(raw);
        static const(char)[] viewSlice(WGPUStringView sv) nothrow @nogc {
            import core.stdc.string : strlen;
            if (sv.data is null) return null;
            immutable len = sv.length == WGPU_STRLEN ? strlen(sv.data) : sv.length;
            return sv.data[0 .. len];
        }
        auto dev = viewSlice(raw.device);
        if (dev.length == 0)
            dev = viewSlice(raw.description);
        res.setDevice(dev);
        res.setVendor(viewSlice(raw.vendor));
        res.backend = raw.backendType;
        res.adapterType = raw.adapterType;
        res.vendorId = raw.vendorID;
        res.deviceId = raw.deviceID;
        return res;
    }

    private static bool probeSurfaceCaps(
        WGPUSurface surface, WGPUAdapter adapter, WGPUPresentMode requestedPresent,
        out SurfaceConfigSelection sel,
    ) @trusted {
        WGPUSurfaceCapabilities caps;
        if (wgpuSurfaceGetCapabilities(surface, adapter, &caps) != WGPUStatus.success)
            return false;
        scope (exit) wgpuSurfaceCapabilitiesFreeMembers(caps);

        bool isWeb = false;
        version (WebAssembly) isWeb = true;

        const formats = caps.formats !is null ? caps.formats[0 .. caps.formatCount] : null;
        const presentModes = caps.presentModes !is null ? caps.presentModes[0 .. caps.presentModeCount] : null;
        const alphaModes = caps.alphaModes !is null ? caps.alphaModes[0 .. caps.alphaModeCount] : null;
        return negotiateSurfaceConfig(formats, presentModes, alphaModes, caps.usages, requestedPresent, isWeb, sel);
    }

    private static WGPUDevice tryRequestDevice(
        WGPUInstance inst, WGPUAdapter adapter, ref const WGPULimits adapterLimits,
        bool hasLimits, RenderProfile profile, out bool outTimestamps,
    ) @trusted {
        outTimestamps = false;
        WGPULimits reqLimits;
        reqLimits.nextInChain = null;
        WGPUDeviceDescriptor devDesc;
        if (hasLimits && profile == RenderProfile.render3D) {
            static uint clampLimit(uint adapterVal, uint desired) pure nothrow @nogc {
                if (adapterVal == 0 || adapterVal == WGPU_LIMIT_U32_UNDEFINED) return desired;
                return adapterVal >= desired ? desired : adapterVal;
            }
            reqLimits.maxSampledTexturesPerShaderStage = clampLimit(adapterLimits.maxSampledTexturesPerShaderStage, 32);
            reqLimits.maxStorageBuffersPerShaderStage  = clampLimit(adapterLimits.maxStorageBuffersPerShaderStage, 8);
            reqLimits.maxComputeWorkgroupStorageSize   = clampLimit(adapterLimits.maxComputeWorkgroupStorageSize, 16384);
            reqLimits.maxComputeInvocationsPerWorkgroup = clampLimit(adapterLimits.maxComputeInvocationsPerWorkgroup, 64);
            reqLimits.maxComputeWorkgroupsPerDimension = clampLimit(adapterLimits.maxComputeWorkgroupsPerDimension, 65_535);
            devDesc.requiredLimits = &reqLimits;
        }

        // Optional features: requested only when the adapter has them, so the device never fails to
        // open because of one. Query them with `hasFeature`.
        WGPUFeatureName[6] features;
        size_t featureCount = 0;
        foreach (f; [WGPUFeatureName.textureCompressionBC, WGPUFeatureName.indirectFirstInstance,
                   WGPUFeatureName.multiDrawIndirectCount])
            if (wgpuAdapterHasFeature(adapter, f) != 0) features[featureCount++] = f;

        // GPU timestamps for the profiler (engine.gpu.gpu_profiler): only when the adapter has
        // all three features; `ENGINE_NO_GPU_TIMESTAMPS=1` opts out (fallback testing).
        WGPUFeatureName[3] tsFeatures = [WGPUFeatureName.timestampQuery,
            WGPUFeatureName.timestampQueryInsideEncoders, WGPUFeatureName.timestampQueryInsidePasses];
        version (WebAssembly) {} else {
            import core.stdc.stdlib : getenv;
            const optOut = getenv("ENGINE_NO_GPU_TIMESTAMPS");
            bool all = optOut is null || optOut[0] == '0';
            foreach (f; tsFeatures)
                all = all && wgpuAdapterHasFeature(adapter, f) != 0;
            if (all)
                foreach (f; tsFeatures) features[featureCount++] = f;
        }
        if (featureCount > 0) {
            devDesc.requiredFeatureCount = featureCount;
            devDesc.requiredFeatures = cast(void*) features.ptr;
        }

        devDesc.uncapturedErrorCallbackInfo.callback = &onUncapturedError;
        devDesc.deviceLostCallbackInfo.mode = WGPUCallbackMode.allowProcessEvents;
        devDesc.deviceLostCallbackInfo.callback = &onDeviceLost;

        WGPUDevice dev = null;
        WGPURequestDeviceCallbackInfo devCb;
        devCb.mode      = WGPUCallbackMode.allowProcessEvents;
        devCb.callback  = &onDeviceReady;
        devCb.userdata1 = cast(void*) &dev;

        version (WebAssembly) {
            AsyncRequest!WGPUDevice deviceReq;
            devCb.callback  = &onWebRequest!(WGPURequestDeviceStatus, WGPUDevice);
            devCb.userdata1 = cast(void*) &deviceReq;
            wgpuAdapterRequestDevice(adapter, &devDesc, devCb);
            while (!deviceReq.done) {
                emscripten_sleep(1);
                wgpuInstanceProcessEvents(inst);
            }
            dev = deviceReq.handle;
        } else {
            wgpuAdapterRequestDevice(adapter, &devDesc, devCb);
            wgpuInstanceProcessEvents(inst);
        }

        if (dev !is null) {
            version (WebAssembly) {} else {
                outTimestamps = wgpuDeviceHasFeature(dev, WGPUFeatureName.timestampQuery) != 0
                    && wgpuDeviceHasFeature(dev, WGPUFeatureName.timestampQueryInsidePasses) != 0;
            }
        }
        return dev;
    }

    private static bool configureSurfaceChecked(
        WGPUInstance inst, WGPUDevice device, WGPUSurface surface,
        WGPUTextureFormat fmt, WGPUTextureUsage usage, uint width, uint height,
        WGPUPresentMode presentMode, WGPUCompositeAlphaMode alphaMode, uint maxTexDim2D,
    ) @trusted {
        if (surface is null || device is null || width == 0 || height == 0)
            return true;

        uint cw = width;
        uint ch = height;
        if (maxTexDim2D > 0) {
            if (cw > maxTexDim2D) cw = maxTexDim2D;
            if (ch > maxTexDim2D) ch = maxTexDim2D;
        }

        wgpuDevicePushErrorScope(device, WGPUErrorFilter.validation);

        WGPUSurfaceConfiguration config;
        config.device      = device;
        config.format      = fmt;
        config.usage       = usage;
        config.width       = cw;
        config.height      = ch;
        config.presentMode = presentMode;
        config.alphaMode   = alphaMode;
        wgpuSurfaceConfigure(surface, &config);

        SurfaceErrorCapture cap;
        WGPUPopErrorScopeCallbackInfo cbInfo;
        cbInfo.mode      = WGPUCallbackMode.allowProcessEvents;
        cbInfo.callback  = &onSurfacePopErrorScope;
        cbInfo.userdata1 = cast(void*) &cap;
        wgpuDevicePopErrorScope(device, cbInfo);
        if (inst !is null)
            wgpuInstanceProcessEvents(inst);
        if (!cap.done)
            wgpuDevicePoll(device, WGPU_TRUE, null);

        return cap.done && cap.status == WGPUPopErrorScopeStatus.success && cap.errorType == WGPUErrorType.noError;
    }

    private static void initWithFallback(
        ref GpuContext ctx, bool headless, NativeSurfaceInfo surfInfo,
        uint width, uint height, WGPUPresentMode presentMode, RenderProfile profile,
    ) @trusted {
        immutable platform = detectGpuPlatform();
        WGPUBackendType[MAX_BACKEND_CANDIDATES] envPreferred;
        immutable envCount = parseBackendEnvList(envPreferred);

        WGPUBackendType[MAX_BACKEND_CANDIDATES] order;
        immutable orderCount = backendFallbackOrder(envPreferred[0 .. envCount], platform, order);

        foreach (i; 0 .. orderCount) {
            pumpGpuHeartbeat();
            immutable cand = order[i];
            immutable candName = backendLabel(cand);

            if (!headless && ctx.surface is null) {
                ctx.surface = createNativeSurface(ctx.instance, surfInfo);
            }

            WGPUAdapter adapter = tryRequestAdapter(ctx.instance, ctx.surface, cand);
            if (adapter is null) {
                if (i + 1 < orderCount)
                    warn("WGPU backend ", candName, " unavailable (adapter null), trying fallback");
                continue;
            }

            auto candInfo = queryAdapterInfo(adapter);

            SurfaceConfigSelection sel;
            if (ctx.surface !is null) {
                if (!probeSurfaceCaps(ctx.surface, adapter, presentMode, sel)) {
                    warn("WGPU backend ", candName, " (", candInfo.device(),
                         ") rejected: surface capabilities invalid or missing renderAttachment");
                    wgpuAdapterRelease(adapter);
                    continue;
                }
            }

            WGPULimits adapterLimits;
            adapterLimits.nextInChain = null;
            immutable bool hasLimits = wgpuAdapterGetLimits(adapter, &adapterLimits) == WGPUStatus.success;
            if (hasLimits && !meetsRenderProfileLimits(adapterLimits, profile)) {
                warn("WGPU backend ", candName, " (", candInfo.device(), ") rejected for ",
                     profile == RenderProfile.render3D ? "render3D" : "render2D",
                     " (sampledTex=", adapterLimits.maxSampledTexturesPerShaderStage,
                     ", storageBuf=", adapterLimits.maxStorageBuffersPerShaderStage,
                     ", computeInv=", adapterLimits.maxComputeInvocationsPerWorkgroup,
                     ", computeMem=", adapterLimits.maxComputeWorkgroupStorageSize, ")");
                wgpuAdapterRelease(adapter);
                continue;
            }

            bool tsSupported = false;
            WGPUDevice device = tryRequestDevice(ctx.instance, adapter, adapterLimits, hasLimits, profile, tsSupported);
            if (device is null) {
                warn("WGPU backend ", candName, " (", candInfo.device(), ") device creation failed, trying fallback");
                wgpuAdapterRelease(adapter);
                continue;
            }

            WGPUQueue queue = wgpuDeviceGetQueue(device);
            if (queue is null) {
                warn("WGPU backend ", candName, " (", candInfo.device(), ") queue creation failed, trying fallback");
                wgpuDeviceDestroy(device);
                wgpuDeviceRelease(device);
                wgpuAdapterRelease(adapter);
                continue;
            }

            immutable uint maxDim2D = hasLimits ? adapterLimits.maxTextureDimension2D : 0;
            if (ctx.surface !is null) {
                if (!configureSurfaceChecked(ctx.instance, device, ctx.surface,
                        sel.format, sel.usage, width, height, sel.presentMode, sel.alphaMode, maxDim2D)) {
                    warn("WGPU backend ", candName, " (", candInfo.device(),
                         ") surface configuration failed, trying fallback");
                    wgpuSurfaceUnconfigure(ctx.surface);
                    wgpuSurfaceRelease(ctx.surface);
                    ctx.surface = null;
                    wgpuQueueRelease(queue);
                    wgpuDeviceDestroy(device);
                    wgpuDeviceRelease(device);
                    wgpuAdapterRelease(adapter);
                    continue;
                }
                ctx.surfaceFormat = sel.format;
                ctx.presentModeVal = sel.presentMode;
                ctx.alphaModeVal = sel.alphaMode;
                ctx.surfaceUsages_ = sel.usage;
                ctx.surfW = width;
                ctx.surfH = height;
            }

            ctx.adapter = adapter;
            ctx.device = device;
            ctx.queue = queue;
            ctx.info_ = candInfo;
            ctx.maxTextureDimension2D_ = maxDim2D;
            ctx.profile_ = profile;
            ctx.supports3D_ = hasLimits && meetsRenderProfileLimits(adapterLimits, RenderProfile.render3D);
            ctx.timestamps = tsSupported;
            setGpuPipelineOffload(!headless && hasGpuHeartbeat() && supportsOffloadedPipelineCreation(ctx.info_.backend));

            if (i > 0)
                warn("WGPU fallback succeeded with ", candInfo.backendName(), " (", candInfo.device(), ")");
            info("WGPU adapter: ", ctx.info_.device(), " (", ctx.info_.backendName(),
                 ", type=", cast(uint) ctx.info_.adapterType,
                 ", profile=", profile == RenderProfile.render3D ? "3D" : "2D", ")");
            info("GPU timestamps: ", ctx.timestamps ? "available" : "unavailable");
            return;
        }

        fatal("Failed to initialize WGPU graphics context for profile ",
              profile == RenderProfile.render3D ? "render3D" : "render2D",
              " after trying all ", orderCount, " backend candidate(s)");
    }

    private void configureSurface() @trusted {
        if (surface is null || device is null || surfW == 0 || surfH == 0)
            return;
        uint cw = surfW;
        uint ch = surfH;
        if (maxTextureDimension2D_ > 0) {
            if (cw > maxTextureDimension2D_) cw = maxTextureDimension2D_;
            if (ch > maxTextureDimension2D_) ch = maxTextureDimension2D_;
        }
        WGPUSurfaceConfiguration config;
        config.device      = device;
        config.format      = surfaceFormat;
        config.usage       = surfaceUsages_;
        config.width       = cw;
        config.height      = ch;
        config.presentMode = presentModeVal;
        config.alphaMode   = alphaModeVal;
        wgpuSurfaceConfigure(surface, &config);
    }

    void resize(uint w, uint h) @trusted {
        surfW = w;
        surfH = h;
        if (surface !is null && surfW > 0 && surfH > 0)
            configureSurface();
    }

    /// Reconfigure swapchain present mode at runtime (`fifo` = vsync, `immediate`/`mailbox` = uncapped).
    /// Returns false if the adapter surface does not support the requested mode.
    bool setPresentMode(WGPUPresentMode mode) @trusted {
        if (surface is null || adapter is null || device is null) return false;
        WGPUSurfaceCapabilities caps;
        if (wgpuSurfaceGetCapabilities(surface, adapter, &caps) != WGPUStatus.success) {
            return false;
        }
        scope(exit) wgpuSurfaceCapabilitiesFreeMembers(caps);

        bool supported = false;
        if (caps.presentModes !is null) {
            foreach (i; 0 .. caps.presentModeCount) {
                if (caps.presentModes[i] == mode) {
                    supported = true;
                    break;
                }
            }
        }
        if (!supported) {
            return false;
        }
        if (presentModeVal != mode) {
            presentModeVal = mode;
            configureSurface();
        }
        return true;
    }

    WGPUPresentMode presentMode() const nothrow @nogc { return presentModeVal; }

    WGPUInstance getInstance() nothrow @nogc { return instance; }
    WGPUDevice   getDevice()  nothrow @nogc { return device; }
    WGPUQueue    getQueue()   nothrow @nogc { return queue; }
    ref const(AdapterInfo) adapterInfo() const return nothrow @nogc { return info_; }
    bool         isHeadless() const nothrow @nogc { return surface is null; }
    /// True when the active surface (or headless context) supports `copySrc` readback.
    bool         surfaceSupportsCopySrc() const nothrow @nogc {
        return surface is null || (surfaceUsages_ & WGPUTextureUsage.copySrc) != 0;
    }
    WGPUTextureUsage surfaceUsages() const nothrow @nogc { return surfaceUsages_; }
    RenderProfile renderProfile() const nothrow @nogc { return profile_; }
    bool         supports3D() const nothrow @nogc { return supports3D_; }
    /// True when GPU timestamp queries (between and inside passes) are enabled on the device.
    bool timestampsSupported() const nothrow @nogc { return timestamps; }
    /// True when the device was opened with the optional feature `f`.
    bool hasFeature(WGPUFeatureName f) nothrow @nogc @trusted {
        return device !is null && wgpuDeviceHasFeature(device, f) != 0;
    }
    WGPUSurface  getSurface() nothrow @nogc { return surface; }
    WGPUTextureFormat getFormat() const nothrow @nogc { return surfaceFormat; }
    uint width()  const nothrow @nogc { return surfW; }
    uint height() const nothrow @nogc { return surfH; }

    void destroy() @trusted {
        if (instance is null && device is null) return;
        if (surface !is null) setGpuPipelineOffload(false);
        if (surface !is null)  { wgpuSurfaceUnconfigure(surface); wgpuSurfaceRelease(surface); surface = null; }
        if (queue !is null)    { wgpuQueueRelease(queue); queue = null; }
        if (device !is null)   { wgpuDeviceDestroy(device); wgpuDeviceRelease(device); device = null; }
        if (adapter !is null)  { wgpuAdapterRelease(adapter); adapter = null; }
        if (instance !is null) { wgpuInstanceRelease(instance); instance = null; }
        info("GPU context destroyed");
    }

    ~this() @trusted { destroy(); }
}

unittest {
    AdapterInfo ai;
    ai.setDevice("Intel(R) HD Graphics 4400");
    ai.setVendor("Intel");
    ai.backend = WGPUBackendType.d3d12;
    ai.adapterType = WGPUAdapterType.integratedGPU;
    assert(ai.device() == "Intel(R) HD Graphics 4400");
    assert(ai.vendor() == "Intel");
    assert(ai.backendName() == "DirectX 12");
    assert(ai.isIntegrated() && !ai.isSoftware());
}

@("gpu.adapterInfoHeadless") unittest {
    GpuContext ctx;
    GpuContext.createHeadless(ctx, 64, 64);
    scope (exit) ctx.destroy();
    immutable info = ctx.adapterInfo();
    assert(info.backend != WGPUBackendType.undefined);
    assert(info.device().length > 0);
    assert(ctx.surfaceSupportsCopySrc());
    assert(ctx.renderProfile() == RenderProfile.render3D);
    assert(ctx.supports3D());
}
