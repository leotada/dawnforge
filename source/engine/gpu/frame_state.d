/// Per-render-pass state cache for `FrameContext` to skip redundant WGPU
/// pipeline, bind-group, vertex-buffer, and index-buffer calls inside a pass.
module engine.gpu.frame_state;

import bindings.wgpu;

@safe:

enum size_t MAX_CACHED_BIND_GROUPS = 4;
enum size_t MAX_CACHED_VERTEX_SLOTS = 4;

/// Tracks the currently bound state of an active `WGPURenderPassEncoder`.
struct RenderPassState {
    private WGPURenderPipeline pipeline;
    private WGPUBindGroup[MAX_CACHED_BIND_GROUPS] bindGroups;
    private WGPUBuffer[MAX_CACHED_VERTEX_SLOTS] vb;
    private ulong[MAX_CACHED_VERTEX_SLOTS] vbOffset;
    private ulong[MAX_CACHED_VERTEX_SLOTS] vbSize;
    private WGPUBuffer ib;
    private WGPUIndexFormat ibFormat;
    private ulong ibOffset;
    private ulong ibSize;

    /// Clear all cached bindings (call on pass begin, end, or after raw `frame.pass` writes).
    void reset() nothrow @nogc {
        this = RenderPassState.init;
    }

    /// Returns true when `p` differs from the cached pipeline and updates the cache.
    bool shouldSetPipeline(WGPURenderPipeline p) nothrow @nogc {
        if (p !is null && pipeline is p) return false;
        pipeline = p;
        return true;
    }

    /// Returns true when `bg` differs from the cached bind group at `group` and updates the cache.
    bool shouldSetBindGroup(uint group, WGPUBindGroup bg) nothrow @nogc {
        if (group >= MAX_CACHED_BIND_GROUPS) return true;
        if (bg !is null && bindGroups[group] is bg) return false;
        bindGroups[group] = bg;
        return true;
    }

    /// Returns true when the vertex buffer binding at `slot` changed and updates the cache.
    bool shouldSetVertexBuffer(uint slot, WGPUBuffer buf, ulong size, ulong offset) nothrow @nogc {
        if (slot >= MAX_CACHED_VERTEX_SLOTS) return true;
        if (buf !is null && vb[slot] is buf && vbSize[slot] == size && vbOffset[slot] == offset)
            return false;
        vb[slot] = buf;
        vbSize[slot] = size;
        vbOffset[slot] = offset;
        return true;
    }

    /// Returns true when the index buffer binding changed and updates the cache.
    bool shouldSetIndexBuffer(WGPUBuffer buf, WGPUIndexFormat fmt, ulong size, ulong offset) nothrow @nogc {
        if (buf !is null && ib is buf && ibFormat == fmt && ibSize == size && ibOffset == offset)
            return false;
        ib = buf;
        ibFormat = fmt;
        ibSize = size;
        ibOffset = offset;
        return true;
    }
}

@("frame_state.dedup and reset") nothrow @nogc @trusted unittest {
    RenderPassState st;
    auto p1 = cast(WGPURenderPipeline) cast(size_t) 0x101;
    auto p2 = cast(WGPURenderPipeline) cast(size_t) 0x102;
    auto g1 = cast(WGPUBindGroup) cast(size_t) 0x201;
    auto g2 = cast(WGPUBindGroup) cast(size_t) 0x202;
    auto b1 = cast(WGPUBuffer) cast(size_t) 0x301;
    auto b2 = cast(WGPUBuffer) cast(size_t) 0x302;

    assert(st.shouldSetPipeline(p1));
    assert(!st.shouldSetPipeline(p1));
    assert(st.shouldSetPipeline(p2));
    assert(!st.shouldSetPipeline(p2));

    assert(st.shouldSetBindGroup(0, g1));
    assert(!st.shouldSetBindGroup(0, g1));
    assert(st.shouldSetBindGroup(1, g1));
    assert(st.shouldSetBindGroup(0, g2));
    assert(st.shouldSetBindGroup(4, g1)); // past cache width: always forward

    assert(st.shouldSetVertexBuffer(0, b1, 128, 0));
    assert(!st.shouldSetVertexBuffer(0, b1, 128, 0));
    assert(st.shouldSetVertexBuffer(0, b1, 128, 16));
    assert(st.shouldSetVertexBuffer(0, b2, 128, 16));

    assert(st.shouldSetIndexBuffer(b1, WGPUIndexFormat.uint16, 64, 0));
    assert(!st.shouldSetIndexBuffer(b1, WGPUIndexFormat.uint16, 64, 0));
    assert(st.shouldSetIndexBuffer(b1, WGPUIndexFormat.uint32, 64, 0));

    st.reset();
    assert(st.shouldSetPipeline(p2));
    assert(st.shouldSetBindGroup(0, g2));
    assert(st.shouldSetVertexBuffer(0, b2, 128, 16));
    assert(st.shouldSetIndexBuffer(b1, WGPUIndexFormat.uint32, 64, 0));
}
