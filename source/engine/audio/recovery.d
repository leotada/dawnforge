/// Automatic recovery for SDL3 default playback streams.
///
/// Tracks playback-only `SDL_EVENT_AUDIO_DEVICE_*` events (zero-GC, thread-safe)
/// and runs a pure state machine that debounces device/profile transitions
/// (such as Bluetooth A2DP <-> HFP/HSP switches on PipeWire/PulseAudio) and
/// watches the audio callback heartbeat to resume or reopen the default device.
module engine.audio.recovery;

import std.string : fromStringz;

import bindings.sdl3;
import core.atomic : atomicLoad, atomicOp, MemoryOrder;
import engine.core.log;

@safe:

private shared uint g_audioPlaybackEventSeq = 0;

/// Notify the audio subsystem of an SDL audio device event (zero-GC, thread-safe).
/// Recording-only events are ignored so microphone activation does not trigger unnecessary reopens.
void notifyAudioDeviceEvent(uint eventType, SDL_AudioDeviceID devId, bool recording) nothrow @nogc {
    if (recording) return;
    if (eventType == SDL_EVENT_AUDIO_DEVICE_ADDED
        || eventType == SDL_EVENT_AUDIO_DEVICE_REMOVED
        || eventType == SDL_EVENT_AUDIO_DEVICE_FORMAT_CHANGED) {
        () @trusted { atomicOp!"+="(g_audioPlaybackEventSeq, 1u); }();
    }
}

/// Monotonic sequence counter bumped on playback `SDL_EVENT_AUDIO_DEVICE_*` events.
uint audioPlaybackEventSeq() nothrow @nogc {
    return () @trusted { return atomicLoad!(MemoryOrder.acq)(g_audioPlaybackEventSeq); }();
}

/// Return the name of the active SDL3 audio backend driver, or `"unknown"`.
const(char)[] currentAudioDriverName() nothrow @nogc @trusted {
    const(char)* drv = SDL_GetCurrentAudioDriver();
    return drv !is null ? fromStringz(drv) : "unknown";
}

/// Open and resume an SDL3 stream on `SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK`.
/// Applies `gain` when `applyGain` is true. Returns `null` on failure.
SDL_AudioStream* openDefaultAudioStream(
    int sampleRate,
    int channels,
    SDL_AudioStreamCallback callback,
    void* userdata,
    bool applyGain = false,
    float gain = 1.0f
) nothrow @nogc @trusted {
    SDL_AudioSpec spec;
    spec.format = SDL_AudioFormat.SDL_AUDIO_F32LE;
    spec.channels = channels;
    spec.freq = sampleRate;

    SDL_AudioStream* stream = SDL_OpenAudioDeviceStream(
        SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK,
        &spec,
        callback,
        userdata
    );
    if (stream is null) {
        err("Audio: SDL_OpenAudioDeviceStream failed: ", fromStringz(SDL_GetError()));
        return null;
    }
    if (applyGain)
        SDL_SetAudioStreamGain(stream, gain);
    SDL_ResumeAudioStreamDevice(stream);
    return stream;
}

/// Replace an existing stream with a new default playback stream, updating recovery state and logging.
SDL_AudioStream* reopenDefaultAudioStream(
    SDL_AudioStream* oldStream,
    ref AudioRecoveryState recovery,
    int sampleRate,
    int channels,
    SDL_AudioStreamCallback callback,
    void* userdata,
    float gain = 1.0f
) nothrow @nogc @trusted {
    if (oldStream !is null)
        SDL_DestroyAudioStream(oldStream);
    recovery.lastEventSeq = audioPlaybackEventSeq();
    SDL_AudioStream* stream = openDefaultAudioStream(sampleRate, channels, callback, userdata, true, gain);
    recovery.recordReopenResult(stream !is null);
    if (stream !is null)
        info("AudioMixer: reopened default playback device (driver=",
             currentAudioDriverName(), ", count=", recovery.reopenCount, ")");
    return stream;
}

/// Recovery action computed by `AudioRecoveryState.step`.
enum AudioRecoveryAction : ubyte {
    none = 0,
    resume = 1,
    reopen = 2,
}

/// Pure, allocation-free state machine that debounces SDL playback device events
/// and watches the audio callback heartbeat to recover from Bluetooth profile switches
/// (A2DP <-> HFP/HSP) and hotplug stalls without losing mixer state.
struct AudioRecoveryState {
    enum double BOOT_GRACE_SEC     = 1.0;
    enum double EVENT_DEBOUNCE_SEC = 0.30;
    enum double STALL_TIMEOUT_SEC  = 1.50;
    enum double BASE_COOLDOWN_SEC  = 2.0;
    enum double MAX_COOLDOWN_SEC   = 8.0;
    enum double MAX_STEP_DT_SEC    = 0.25;

    uint lastEventSeq = 0;
    double uptime = 0.0;
    bool eventPending = false;
    double eventDebounce = 0.0;
    ulong lastCallbackTicks = 0;
    double stallElapsed = 0.0;
    double cooldown = 0.0;
    uint consecutiveFailures = 0;
    uint reopenCount = 0;

    /// Advance recovery timers and decide whether the stream should be resumed or reopened.
    AudioRecoveryAction step(
        double dt,
        bool streamReady,
        bool streamUnbound,
        bool streamPaused,
        ulong callbackTicks,
        uint eventSeq
    ) pure nothrow @nogc {
        if (!(dt >= 0.0)) return AudioRecoveryAction.none;
        immutable double stepDt = dt > MAX_STEP_DT_SEC ? MAX_STEP_DT_SEC : dt;
        uptime += stepDt;
        if (cooldown > 0.0) {
            cooldown -= stepDt;
            if (cooldown < 0.0) cooldown = 0.0;
        }

        if (eventSeq != lastEventSeq) {
            lastEventSeq = eventSeq;
            if (uptime >= BOOT_GRACE_SEC) {
                eventPending = true;
                eventDebounce = EVENT_DEBOUNCE_SEC;
            }
        }

        if (!streamReady || streamUnbound) {
            return cooldown <= 0.0 ? AudioRecoveryAction.reopen : AudioRecoveryAction.none;
        }

        if (callbackTicks != lastCallbackTicks) {
            lastCallbackTicks = callbackTicks;
            stallElapsed = 0.0;
        } else {
            stallElapsed += stepDt;
        }

        if (eventPending) {
            eventDebounce -= stepDt;
            if (eventDebounce <= 0.0 && cooldown <= 0.0) {
                eventPending = false;
                eventDebounce = 0.0;
                return AudioRecoveryAction.reopen;
            }
        }

        if (stallElapsed >= STALL_TIMEOUT_SEC && cooldown <= 0.0) {
            return AudioRecoveryAction.reopen;
        }

        if (streamPaused) {
            return AudioRecoveryAction.resume;
        }

        return AudioRecoveryAction.none;
    }

    /// Record the outcome of a reopen attempt, resetting timers and applying backoff on failure.
    void recordReopenResult(bool ok) pure nothrow @nogc {
        eventPending = false;
        eventDebounce = 0.0;
        stallElapsed = 0.0;
        lastCallbackTicks = 0;
        if (ok) {
            reopenCount++;
            consecutiveFailures = 0;
            cooldown = BASE_COOLDOWN_SEC;
        } else {
            consecutiveFailures++;
            immutable uint shift = consecutiveFailures > 2 ? 2u : consecutiveFailures;
            immutable double backoff = BASE_COOLDOWN_SEC * cast(double)(1u << shift);
            cooldown = backoff > MAX_COOLDOWN_SEC ? MAX_COOLDOWN_SEC : backoff;
        }
    }
}

/// Evaluate recovery for an active SDL3 stream and return the action to take.
AudioRecoveryAction pollAudioRecovery(
    ref AudioRecoveryState recovery,
    SDL_AudioStream* stream,
    bool streamReady,
    ulong callbackTicks,
    double dt
) nothrow @nogc @trusted {
    immutable bool unbound = streamReady && (stream is null || SDL_GetAudioStreamDevice(stream) == 0);
    immutable bool paused = streamReady && !unbound && SDL_AudioStreamDevicePaused(stream);
    immutable uint seq = audioPlaybackEventSeq();
    return recovery.step(dt, streamReady, unbound, paused, callbackTicks, seq);
}

@("audio recovery: debounce, boot grace, stall watchdog, pause resume, and backoff")
unittest {
    AudioRecoveryState r;
    // Ignore boot-time ADDED burst during grace period.
    assert(r.step(0.1, true, false, false, 1, 1) == AudioRecoveryAction.none);
    assert(r.step(0.1, true, false, false, 2, 2) == AudioRecoveryAction.none);
    foreach (_; 0 .. 10)
        assert(r.step(0.1, true, false, false, 3, 2) == AudioRecoveryAction.none);

    // Recording-only events do not bump playback sequence.
    immutable uint seqBefore = audioPlaybackEventSeq();
    notifyAudioDeviceEvent(SDL_EVENT_AUDIO_DEVICE_ADDED, 42, true);
    assert(audioPlaybackEventSeq() == seqBefore);
    notifyAudioDeviceEvent(SDL_EVENT_AUDIO_DEVICE_FORMAT_CHANGED, 42, false);
    assert(audioPlaybackEventSeq() == seqBefore + 1);

    // Back-to-back playback events coalesce into a single reopen after debounce.
    assert(r.step(0.1, true, false, false, 4, 3) == AudioRecoveryAction.none);
    assert(r.step(0.15, true, false, false, 5, 4) == AudioRecoveryAction.none);
    assert(r.step(0.15, true, false, false, 6, 4) == AudioRecoveryAction.none);
    assert(r.step(0.20, true, false, false, 7, 4) == AudioRecoveryAction.reopen);
    r.recordReopenResult(true);
    assert(r.reopenCount == 1);

    // Cooldown prevents flapping immediately after reopen.
    assert(r.step(0.2, true, true, false, 0, 4) == AudioRecoveryAction.none);
    foreach (_; 0 .. 10)
        r.step(0.2, true, false, false, 1, 4);
    assert(r.step(0.1, true, true, false, 1, 4) == AudioRecoveryAction.reopen);

    // Exponential backoff on repeated failures.
    r.recordReopenResult(false);
    assert(r.cooldown == 4.0);
    r.recordReopenResult(false);
    assert(r.cooldown == 8.0);
    r.recordReopenResult(false);
    assert(r.cooldown == 8.0);
    r.recordReopenResult(true);
    assert(r.consecutiveFailures == 0 && r.cooldown == 2.0 && r.reopenCount == 2);

    // Unexpected pause requests resume while healthy.
    AudioRecoveryState rp;
    rp.uptime = 2.0;
    assert(rp.step(0.016, true, false, true, 1, 0) == AudioRecoveryAction.resume);

    // Callback stall triggers reopen after STALL_TIMEOUT_SEC (clamped against large single-frame hitches).
    AudioRecoveryState rs;
    rs.uptime = 2.0;
    assert(rs.step(5.0, true, false, false, 10, 0) == AudioRecoveryAction.none); // clamped to 0.25s; primes lastCallbackTicks
    foreach (_; 0 .. 5)
        assert(rs.step(0.25, true, false, false, 10, 0) == AudioRecoveryAction.none);
    assert(rs.step(0.25, true, false, false, 10, 0) == AudioRecoveryAction.reopen);
}
