/// Shader module creation — wraps WGSL source into WGPUShaderModule with layout validation.
module engine.gpu.shader;

import bindings.wgpu;
import engine.core.log;
import engine.core.pod : isPod;

@safe:

/// Compile-time verification that uniform buffers conform to WGSL 16-byte alignment and POD restrictions.
enum bool isValidUniformStruct(T) = isPod!T && (T.sizeof % 16 == 0);

mixin template ValidateUniformLayout(T) {
    static assert(isPod!T, "Uniform struct '" ~ T.stringof ~ "' must be a plain POD struct (no GC references)");
    static assert(T.sizeof % 16 == 0, "Uniform struct '" ~ T.stringof ~ "' size must be a multiple of 16 bytes for WebGPU alignment (got " ~ T.sizeof.stringof ~ " bytes)");
}

/// Browsers reject implicit-derivative sampling under non-uniform control flow, which
/// wgpu-native accepts. Turn the check off so both behave alike.
private enum string WEB_WGSL_PREFIX = "diagnostic(off, derivative_uniformity);\n";

/// Create a shader module from a null-terminated C string.
WGPUShaderModule createShaderModule(WGPUDevice device, const(char)* wgslCode) nothrow @nogc @trusted {
    import core.stdc.string : strlen;

    if (wgslCode is null) return null;
    return createShaderModule(device, wgslCode[0 .. strlen(wgslCode)]);
}

/// Create a shader module from a slice of characters without requiring extra null termination.
WGPUShaderModule createShaderModule(WGPUDevice device, scope const(char)[] wgslSlice, const(char)* label = null) nothrow @nogc @trusted {
    if (wgslSlice.length == 0) return null;
    version (WebAssembly) {
        import core.stdc.stdlib : free, malloc;

        // Module creation copies the source, so the buffer only has to live for this call.
        immutable total = WEB_WGSL_PREFIX.length + wgslSlice.length;
        auto buf = cast(char*) malloc(total);
        if (buf is null) {
            err("Failed to allocate shader source");
            return null;
        }
        scope (exit) free(buf);
        buf[0 .. WEB_WGSL_PREFIX.length] = WEB_WGSL_PREFIX[];
        buf[WEB_WGSL_PREFIX.length .. total] = wgslSlice[];
        wgslSlice = buf[0 .. total];
    }
    WGPUShaderSourceWGSL wgslSource;
    wgslSource.chain.sType = WGPUSType.shaderSourceWGSL;
    wgslSource.chain.next  = null;
    wgslSource.code        = WGPUStringView(wgslSlice.ptr, wgslSlice.length);

    WGPUShaderModuleDescriptor desc;
    desc.nextInChain = cast(WGPUChainedStruct*) &wgslSource;
    if (label !is null) {
        desc.label = wgpuStringView(label);
    }

    auto mod = wgpuDeviceCreateShaderModule(device, &desc);
    if (mod is null) {
        err("Failed to create shader module");
    }
    return mod;
}
