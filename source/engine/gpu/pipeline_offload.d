/// Worker-thread offload for synchronous WGPU pipeline creation so the OS window
/// event queue stays responsive (via `pumpGpuHeartbeat`) during slow driver or
/// FXC shader compilation on slow CPUs/APUs.
module engine.gpu.pipeline_offload;

import bindings.wgpu : wgpuCreateComputePipelineHook, wgpuCreateRenderPipelineHook,
    wgpuDeviceCreateComputePipeline_, wgpuDeviceCreateRenderPipeline_,
    WGPUComputePipeline, WGPUComputePipelineDescriptor, WGPUDevice,
    WGPURenderPipeline, WGPURenderPipelineDescriptor;
import engine.gpu.context_policy : hasGpuHeartbeat, pumpGpuHeartbeat, setGpuHeartbeat;

@safe:

/// Interval between `pumpGpuHeartbeat(true)` calls while a worker thread compiles a pipeline.
enum uint PIPELINE_OFFLOAD_HEARTBEAT_MS = 25;

/// Install or clear the thread-local pipeline-creation offload hooks.
/// When enabled and a heartbeat hook is registered, `wgpuDeviceCreateRenderPipeline`
/// and `wgpuDeviceCreateComputePipeline` execute on a worker thread while the
/// calling thread pumps OS events every `PIPELINE_OFFLOAD_HEARTBEAT_MS`.
void setGpuPipelineOffload(bool enabled) nothrow @nogc @trusted {
    if (enabled) {
        wgpuCreateRenderPipelineHook = &offloadedCreateRenderPipeline;
        wgpuCreateComputePipelineHook = &offloadedCreateComputePipeline;
    } else {
        wgpuCreateRenderPipelineHook = null;
        wgpuCreateComputePipelineHook = null;
    }
}

/// True when both pipeline-creation offload hooks are currently installed.
bool gpuPipelineOffloadEnabled() nothrow @nogc @trusted {
    return wgpuCreateRenderPipelineHook !is null && wgpuCreateComputePipelineHook !is null;
}

private WGPURenderPipeline offloadedCreateRenderPipeline(
    WGPUDevice device, const(WGPURenderPipelineDescriptor)* descriptor,
) nothrow @nogc @trusted {
    if (!hasGpuHeartbeat())
        return wgpuDeviceCreateRenderPipeline_(device, descriptor);
    return runWithHeartbeat!wgpuDeviceCreateRenderPipeline_(device, descriptor);
}

private WGPUComputePipeline offloadedCreateComputePipeline(
    WGPUDevice device, const(WGPUComputePipelineDescriptor)* descriptor,
) nothrow @nogc @trusted {
    if (!hasGpuHeartbeat())
        return wgpuDeviceCreateComputePipeline_(device, descriptor);
    return runWithHeartbeat!wgpuDeviceCreateComputePipeline_(device, descriptor);
}

/// Execute `fn(args)` on an OS worker thread while pumping `pumpGpuHeartbeat(true)` every
/// `PIPELINE_OFFLOAD_HEARTBEAT_MS`. Falls back to calling `fn(args)` inline if thread
/// creation fails or on platforms without OS threads (e.g. WebAssembly).
package(engine.gpu) auto runWithHeartbeat(alias fn, Args...)(Args args) nothrow @nogc @trusted {
    alias R = typeof(fn(args));

    version (Windows) {
        import core.sys.windows.winbase : CloseHandle, CreateThread, WaitForSingleObject;
        import core.sys.windows.windef : DWORD, HANDLE;

        enum uint WIN_STACK_SIZE_RESERVE = 0x0001_0000u;
        enum DWORD WIN_WAIT_TIMEOUT = 258u;
        enum DWORD WIN_WAIT_INFINITE = 0xFFFF_FFFFu;
        enum uint WIN_WORKER_STACK_BYTES = 8 * 1024 * 1024;

        static struct Job {
            Args args;
            R result;
        }

        extern (Windows) static DWORD workerEntry(void* raw) nothrow @nogc @trusted {
            auto j = cast(Job*) raw;
            j.result = fn(j.args);
            return 0;
        }

        Job job;
        job.args = args;
        HANDLE thread = CreateThread(
            null,
            WIN_WORKER_STACK_BYTES,
            &workerEntry,
            &job,
            WIN_STACK_SIZE_RESERVE,
            null,
        );
        if (thread is null)
            return fn(args);

        DWORD waitRes = WaitForSingleObject(thread, PIPELINE_OFFLOAD_HEARTBEAT_MS);
        while (waitRes == WIN_WAIT_TIMEOUT) {
            pumpGpuHeartbeat(true);
            waitRes = WaitForSingleObject(thread, PIPELINE_OFFLOAD_HEARTBEAT_MS);
        }
        if (waitRes != 0)
            WaitForSingleObject(thread, WIN_WAIT_INFINITE);
        CloseHandle(thread);
        return job.result;
    } else version (Posix) {
        import core.sys.posix.pthread : pthread_cond_destroy, pthread_cond_init, pthread_cond_signal,
            pthread_cond_t, pthread_cond_timedwait, pthread_cond_wait, pthread_create, pthread_join,
            pthread_mutex_destroy, pthread_mutex_init, pthread_mutex_lock, pthread_mutex_t,
            pthread_mutex_unlock, pthread_t;
        import core.sys.posix.time : clock_gettime, CLOCK_REALTIME, timespec;

        static struct Job {
            Args args;
            R result;
            pthread_mutex_t mutex;
            pthread_cond_t cond;
            bool done;
        }

        extern (C) static void* workerEntry(void* raw) nothrow @nogc @trusted {
            auto j = cast(Job*) raw;
            auto res = fn(j.args);
            pthread_mutex_lock(&j.mutex);
            j.result = res;
            j.done = true;
            pthread_cond_signal(&j.cond);
            pthread_mutex_unlock(&j.mutex);
            return null;
        }

        Job job;
        job.args = args;
        if (pthread_mutex_init(&job.mutex, null) != 0)
            return fn(args);
        if (pthread_cond_init(&job.cond, null) != 0) {
            pthread_mutex_destroy(&job.mutex);
            return fn(args);
        }

        pthread_t tid;
        if (pthread_create(&tid, null, &workerEntry, &job) != 0) {
            pthread_cond_destroy(&job.cond);
            pthread_mutex_destroy(&job.mutex);
            return fn(args);
        }

        pthread_mutex_lock(&job.mutex);
        while (!job.done) {
            timespec ts = void;
            if (clock_gettime(CLOCK_REALTIME, &ts) == 0) {
                immutable long ns = cast(long) ts.tv_nsec
                    + cast(long) PIPELINE_OFFLOAD_HEARTBEAT_MS * 1_000_000L;
                ts.tv_sec += ns / 1_000_000_000L;
                ts.tv_nsec = cast(typeof(ts.tv_nsec)) (ns % 1_000_000_000L);
                pthread_cond_timedwait(&job.cond, &job.mutex, &ts);
            } else {
                pthread_cond_wait(&job.cond, &job.mutex);
            }
            if (!job.done) {
                pthread_mutex_unlock(&job.mutex);
                pumpGpuHeartbeat(true);
                pthread_mutex_lock(&job.mutex);
            }
        }
        pthread_mutex_unlock(&job.mutex);

        pthread_join(tid, null);
        pthread_cond_destroy(&job.cond);
        pthread_mutex_destroy(&job.mutex);
        return job.result;
    } else {
        return fn(args);
    }
}

@("gpu.pipelineOffload") unittest {
    static uint hits = 0;
    static void bump() nothrow @nogc @safe { hits++; }
    static int slowWork(uint sleepMs, int value) nothrow @nogc @trusted {
        version (Windows) {
            import core.sys.windows.winbase : Sleep;
            Sleep(sleepMs);
        } else version (Posix) {
            import core.sys.posix.time : nanosleep, timespec;
            timespec req;
            req.tv_sec = sleepMs / 1000;
            req.tv_nsec = (sleepMs % 1000) * 1_000_000L;
            nanosleep(&req, null);
        }
        return value * 2;
    }

    assert(!gpuPipelineOffloadEnabled());
    setGpuPipelineOffload(true);
    assert(gpuPipelineOffloadEnabled());
    setGpuPipelineOffload(false);
    assert(!gpuPipelineOffloadEnabled());

    hits = 0;
    setGpuHeartbeat(&bump, 50);
    scope (exit) setGpuHeartbeat(null);

    immutable int res = runWithHeartbeat!slowWork(90u, 21);
    assert(res == 42);
    version (WebAssembly) {} else {
        assert(hits >= 2);
    }

    // Clearing the heartbeat also clears any installed offload hooks.
    setGpuPipelineOffload(true);
    assert(gpuPipelineOffloadEnabled());
    setGpuHeartbeat(null);
    assert(!gpuPipelineOffloadEnabled());
}
