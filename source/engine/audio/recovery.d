/// Automatic recovery for SDL3 default playback streams.
///
/// Tracks playback-only `SDL_EVENT_AUDIO_DEVICE_*` events (zero-GC, thread-safe)
/// and runs a pure state machine that debounces device/profile transitions
/// (such as Bluetooth A2DP <-> HFP/HSP switches on PipeWire/PulseAudio) and
/// watches the audio callback heartbeat to resume, reopen, or reset `SDL_INIT_AUDIO`.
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

/// Reason recorded for the most recent recovery trigger.
enum AudioRecoveryReason : ubyte {
    none = 0,
    unbound = 1,
    event = 2,
    stall = 3,
}

private string reasonName(AudioRecoveryReason r) pure nothrow @nogc {
    final switch (r) {
        case AudioRecoveryReason.none:    return "manual";
        case AudioRecoveryReason.unbound: return "unbound";
        case AudioRecoveryReason.event:   return "event";
        case AudioRecoveryReason.stall:   return "stall";
    }
}

/// Recovery action computed by `AudioRecoveryState.step`.
enum AudioRecoveryAction : ubyte {
    none = 0,
    resume = 1,
    reopen = 2,
    reopenReset = 3,
}

/// Replace an existing stream with a new default playback stream, optionally resetting
/// `SDL_INIT_AUDIO` to clear stale PipeWire/PulseAudio hotplug caches (e.g. Bluetooth
/// A2DP <-> HFP profile switches that reuse the same PipeWire `node.name`).
SDL_AudioStream* reopenDefaultAudioStream(
    SDL_AudioStream* oldStream,
    ref AudioRecoveryState recovery,
    int sampleRate,
    int channels,
    SDL_AudioStreamCallback callback,
    void* userdata,
    float gain = 1.0f,
    bool resetSubsystem = false
) nothrow @nogc @trusted {
    if (oldStream !is null)
        SDL_DestroyAudioStream(oldStream);
    if (resetSubsystem) {
        SDL_QuitSubSystem(SDL_INIT_AUDIO);
        if (!SDL_InitSubSystem(SDL_INIT_AUDIO)) {
            err("AudioMixer: SDL_InitSubSystem(SDL_INIT_AUDIO) failed: ", fromStringz(SDL_GetError()));
            recovery.recordReopenResult(false, true);
            return null;
        }
    }
    recovery.lastEventSeq = audioPlaybackEventSeq();
    SDL_AudioStream* stream = openDefaultAudioStream(sampleRate, channels, callback, userdata, true, gain);
    immutable reason = recovery.lastReason;
    recovery.recordReopenResult(stream !is null, resetSubsystem);
    if (stream !is null)
        info("AudioMixer: reopened default playback device (driver=",
             currentAudioDriverName(), ", reason=", reasonName(reason),
             ", reset=", resetSubsystem ? 1 : 0, ", count=", recovery.reopenCount, ")");
    return stream;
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
    double graceRemaining = BOOT_GRACE_SEC;
    bool eventPending = false;
    double eventDebounce = 0.0;
    ulong lastCallbackTicks = 0;
    double stallElapsed = 0.0;
    double cooldown = 0.0;
    bool awaitingFirstTick = false;
    uint consecutiveFailures = 0;
    uint consecutiveStallReopens = 0;
    uint reopenCount = 0;
    AudioRecoveryReason lastReason = AudioRecoveryReason.none;

    /// Advance recovery timers and decide whether the stream should be resumed, reopened, or reset.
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
        if (graceRemaining > 0.0) {
            graceRemaining -= stepDt;
            if (graceRemaining < 0.0) graceRemaining = 0.0;
        }
        if (cooldown > 0.0) {
            cooldown -= stepDt;
            if (cooldown < 0.0) cooldown = 0.0;
        }

        if (eventSeq != lastEventSeq) {
            lastEventSeq = eventSeq;
            if (graceRemaining <= 0.0) {
                eventPending = true;
                eventDebounce = EVENT_DEBOUNCE_SEC;
            }
        }

        if (!streamReady || streamUnbound) {
            if (cooldown <= 0.0) {
                lastReason = AudioRecoveryReason.unbound;
                return (awaitingFirstTick || consecutiveFailures > 0)
                    ? AudioRecoveryAction.reopenReset : AudioRecoveryAction.reopen;
            }
            return AudioRecoveryAction.none;
        }

        if (callbackTicks != lastCallbackTicks) {
            lastCallbackTicks = callbackTicks;
            stallElapsed = 0.0;
            if (callbackTicks > 0) {
                awaitingFirstTick = false;
                consecutiveStallReopens = 0;
            }
        } else {
            stallElapsed += stepDt;
        }

        if (eventPending) {
            eventDebounce -= stepDt;
            if (eventDebounce <= 0.0 && cooldown <= 0.0) {
                eventPending = false;
                eventDebounce = 0.0;
                lastReason = AudioRecoveryReason.event;
                return awaitingFirstTick ? AudioRecoveryAction.reopenReset : AudioRecoveryAction.reopen;
            }
        }

        if (stallElapsed >= STALL_TIMEOUT_SEC && cooldown <= 0.0) {
            lastReason = AudioRecoveryReason.stall;
            return awaitingFirstTick ? AudioRecoveryAction.reopenReset : AudioRecoveryAction.reopen;
        }

        if (streamPaused) {
            return AudioRecoveryAction.resume;
        }

        return AudioRecoveryAction.none;
    }

    /// Record the outcome of a reopen attempt, resetting timers and applying backoff on failure
    /// or repeated stalls (when a reopened stream never produces a callback tick).
    void recordReopenResult(bool ok, bool resetSubsystem = false) pure nothrow @nogc {
        immutable bool wasStillStalled = awaitingFirstTick;
        eventPending = false;
        eventDebounce = 0.0;
        stallElapsed = 0.0;
        lastCallbackTicks = 0;
        lastReason = AudioRecoveryReason.none;
        if (resetSubsystem)
            graceRemaining = BOOT_GRACE_SEC;

        if (ok) {
            reopenCount++;
            consecutiveFailures = 0;
            awaitingFirstTick = true;
            if (wasStillStalled) {
                consecutiveStallReopens++;
                immutable uint shift = consecutiveStallReopens > 2 ? 2u : consecutiveStallReopens;
                immutable double backoff = BASE_COOLDOWN_SEC * cast(double)(1u << shift);
                cooldown = backoff > MAX_COOLDOWN_SEC ? MAX_COOLDOWN_SEC : backoff;
            } else {
                cooldown = BASE_COOLDOWN_SEC;
            }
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

@("audio recovery: debounce, boot grace, stall escalation to subsystem reset, and backoff")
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

    // Back-to-back playback events coalesce into a single stream reopen after debounce.
    assert(r.step(0.1, true, false, false, 4, 3) == AudioRecoveryAction.none);
    assert(r.step(0.15, true, false, false, 5, 4) == AudioRecoveryAction.none);
    assert(r.step(0.15, true, false, false, 6, 4) == AudioRecoveryAction.none);
    assert(r.step(0.20, true, false, false, 7, 4) == AudioRecoveryAction.reopen);
    assert(r.lastReason == AudioRecoveryReason.event);
    r.recordReopenResult(true, false);
    assert(r.reopenCount == 1 && r.awaitingFirstTick && r.cooldown == 2.0);

    // If callbacks NEVER start after stream-only reopen, escalate to full subsystem reset + backoff.
    foreach (_; 0 .. 7)
        assert(r.step(0.25, true, false, false, 0, 4) == AudioRecoveryAction.none);
    assert(r.step(0.25, true, false, false, 0, 4) == AudioRecoveryAction.reopenReset);
    assert(r.lastReason == AudioRecoveryReason.stall);
    r.recordReopenResult(true, true);
    assert(r.reopenCount == 2 && r.cooldown == 4.0 && r.graceRemaining == AudioRecoveryState.BOOT_GRACE_SEC);

    // Post-reset ADDED burst is absorbed during graceRemaining; once ticks resume, backoff resets.
    assert(r.step(0.2, true, false, false, 1, 5) == AudioRecoveryAction.none);
    assert(!r.awaitingFirstTick && r.consecutiveStallReopens == 0);

    // Exponential backoff on repeated open failures, and failed open escalates to subsystem reset.
    r.awaitingFirstTick = false;
    r.recordReopenResult(false, false);
    assert(r.cooldown == 4.0);
    foreach (_; 0 .. 16)
        assert(r.step(0.25, false, true, false, 0, 5) == AudioRecoveryAction.none);
    assert(r.step(0.25, false, true, false, 0, 5) == AudioRecoveryAction.reopenReset);
    assert(r.lastReason == AudioRecoveryReason.unbound);
    r.recordReopenResult(false, false);
    assert(r.cooldown == 8.0);
    r.recordReopenResult(false, false);
    assert(r.cooldown == 8.0);
    r.recordReopenResult(true, false);
    assert(r.consecutiveFailures == 0 && r.cooldown == 2.0 && r.reopenCount == 3);

    // Unexpected pause requests resume while healthy.
    AudioRecoveryState rp;
    rp.graceRemaining = 0.0;
    assert(rp.step(0.016, true, false, true, 1, 0) == AudioRecoveryAction.resume);

    // Callback stall triggers reopen after STALL_TIMEOUT_SEC (clamped against large single-frame hitches).
    AudioRecoveryState rs;
    rs.graceRemaining = 0.0;
    assert(rs.step(5.0, true, false, false, 10, 0) == AudioRecoveryAction.none); // clamped to 0.25s; primes lastCallbackTicks
    foreach (_; 0 .. 5)
        assert(rs.step(0.25, true, false, false, 10, 0) == AudioRecoveryAction.none);
    assert(rs.step(0.25, true, false, false, 10, 0) == AudioRecoveryAction.reopen);
}
