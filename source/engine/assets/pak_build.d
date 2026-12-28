/// Parallel `GEPK` v2 archive builder with largest-first scheduling, per-worker Zstd
/// compressor reuse, and optional content-addressed pre-encryption caching.
module engine.assets.pak_build;

import core.atomic : atomicOp;
import core.thread : Thread;
import std.algorithm : min, sort;
import std.exception : enforce;
import std.parallelism : totalCPUs;

import engine.assets.pak :
    DEFAULT_PAK_COMPRESSION_LEVEL,
    ENTRY_SIZE,
    GEPK_MAGIC,
    GEPK_VERSION,
    HEADER_SIZE,
    pakCrypt,
    PakCompression,
    PakInput,
    pakPathHash,
    readU32LE,
    TOC_SALT_ID,
    TOC_TAG_SIZE,
    TOC_TAG_VALUE,
    writeU32LE,
    writeU64LE;
import engine.assets.pak_cache : pakCacheContentHash, PakCacheHit, pakCacheLookup, pakCacheStore;
import engine.assets.zstd : ZstdCompressor, zstdCompressBound, zstdCompressWithContext;

@safe:

private enum size_t MIN_COMPRESS_INPUT_BYTES = 64;

/// Fast-path check for payloads that are already entropy-coded (PNG, JPG, OGG, WebP, Zstd, Gzip, Zip,
/// and KTX2 with non-zero supercompressionScheme). Uncompressed KTX2 (`scheme == 0`) still compresses.
private bool isPrecompressedMagic(scope const(ubyte)[] data) pure nothrow @nogc {
    if (data.length >= 8 && data[0 .. 8] == cast(const(ubyte)[]) "\x89PNG\r\n\x1a\n")
        return true;
    if (data.length >= 3 && data[0] == 0xFF && data[1] == 0xD8 && data[2] == 0xFF)
        return true;
    if (data.length >= 4 && data[0 .. 4] == cast(const(ubyte)[]) "OggS")
        return true;
    if (data.length >= 12
        && data[0 .. 4] == cast(const(ubyte)[]) "RIFF"
        && data[8 .. 12] == cast(const(ubyte)[]) "WEBP")
        return true;
    if (data.length >= 4 && data[0] == 0x28 && data[1] == 0xB5 && data[2] == 0x2F && data[3] == 0xFD)
        return true;
    if (data.length >= 2 && data[0] == 0x1F && data[1] == 0x8B)
        return true;
    if (data.length >= 4 && data[0] == 'P' && data[1] == 'K' && data[2] == 0x03 && data[3] == 0x04)
        return true;
    if (data.length >= 48
        && data[0 .. 12] == cast(const(ubyte)[]) "\xABKTX 20\xBB\r\n\x1A\n"
        && readU32LE(data[44 .. 48]) != 0)
        return true;
    return false;
}

private void compressPakEntry(
    const(ubyte)[] raw,
    int compressionLevel,
    string cacheDir,
    ref ZstdCompressor comp,
    ref ubyte[] scratch,
    out const(ubyte)[] chosen,
    out PakCompression method
) @trusted {
    chosen = raw;
    method = PakCompression.stored;
    if (compressionLevel <= 0 || raw.length < MIN_COMPRESS_INPUT_BYTES || isPrecompressedMagic(raw))
        return;

    ulong contentHash = 0;
    if (cacheDir.length > 0) {
        contentHash = pakCacheContentHash(raw);
        ubyte[] cached;
        immutable hit = pakCacheLookup(cacheDir, contentHash, raw.length, compressionLevel, cached);
        if (hit == PakCacheHit.zstd) {
            chosen = cached;
            method = PakCompression.zstd;
            return;
        }
        if (hit == PakCacheHit.stored) return;
    }

    immutable size_t bound = zstdCompressBound(raw.length);
    if (scratch.length < bound) scratch = new ubyte[bound];
    size_t written = 0;
    if (zstdCompressWithContext(comp, raw, scratch, compressionLevel, written) && written > 0 && written < raw.length) {
        auto duped = scratch[0 .. written].dup;
        chosen = duped;
        method = PakCompression.zstd;
        if (cacheDir.length > 0) pakCacheStore(cacheDir, contentHash, raw.length, compressionLevel, true, duped);
    } else if (cacheDir.length > 0) {
        pakCacheStore(cacheDir, contentHash, raw.length, compressionLevel, false, null);
    }
}

/// Build an encrypted `GEPK` v2 container from in-memory inputs, compressing each entry in parallel
/// (largest-first scheduling, per-worker `ZstdCompressor` reuse) and optionally caching compressed
/// payloads before encryption in `cacheDir`. Output bytes are deterministic for identical inputs.
ubyte[] buildAssetPakCached(
    scope const(PakInput)[] inputs,
    ulong key,
    string cacheDir = "",
    uint tocSeed = 0x4745_504BU,
    int compressionLevel = DEFAULT_PAK_COMPRESSION_LEVEL
) @safe {
    immutable size_t count = inputs.length;
    immutable size_t tocBytesLen = count * ENTRY_SIZE + TOC_TAG_SIZE;
    immutable size_t dataStart = HEADER_SIZE + tocBytesLen;

    ulong[] hashes = new ulong[count];
    bool[ulong] seenHashes;
    size_t totalRaw = 0;
    foreach (idx, ref inp; inputs) {
        immutable ulong h = pakPathHash(inp.path);
        enforce((h in seenHashes) is null, "buildAssetPak: duplicate or colliding normalized path hash for " ~ inp.path);
        seenHashes[h] = true;
        hashes[idx] = h;
        totalRaw += inp.data.length;
    }

    const(ubyte)[][] payloads = new const(ubyte)[][count];
    PakCompression[] methods = new PakCompression[count];

    immutable size_t cpus = totalCPUs > 0 ? cast(size_t) totalCPUs : 1;
    immutable bool useParallelCompress = compressionLevel > 0 && count >= 2 && totalRaw >= 256 * 1024 && cpus > 1;
    if (!useParallelCompress) {
        ZstdCompressor comp;
        ubyte[] scratch;
        foreach (idx, ref inp; inputs) {
            compressPakEntry(inp.data, compressionLevel, cacheDir, comp, scratch, payloads[idx], methods[idx]);
        }
    } else {
        auto order = new size_t[count];
        foreach (i; 0 .. count) order[i] = i;
        order.sort!((a, b) => inputs[a].data.length > inputs[b].data.length);

        immutable size_t numWorkers = min(cpus, count);
        shared size_t nextJob = 0;
        void workerFn() @trusted {
            ZstdCompressor comp;
            ubyte[] scratch;
            for (;;) {
                immutable size_t job = atomicOp!"+="(nextJob, size_t(1)) - 1;
                if (job >= count) break;
                immutable size_t idx = order[job];
                compressPakEntry(inputs[idx].data, compressionLevel, cacheDir, comp, scratch, payloads[idx], methods[idx]);
            }
        }
        () @trusted {
            auto threads = new Thread[numWorkers - 1];
            foreach (ref t; threads) {
                t = new Thread(&workerFn);
                t.start();
            }
            workerFn();
            foreach (t; threads) t.join();
        }();
    }

    size_t[] offsets = new size_t[count];
    size_t totalPayload = 0;
    foreach (idx; 0 .. count) {
        offsets[idx] = dataStart + totalPayload;
        totalPayload += payloads[idx].length;
    }

    ubyte[] pak = new ubyte[dataStart + totalPayload];
    pak[0 .. 4] = GEPK_MAGIC[];
    writeU32LE(pak[4 .. 8], GEPK_VERSION);
    writeU32LE(pak[8 .. 12], cast(uint) count);
    writeU32LE(pak[12 .. 16], tocSeed);

    foreach (idx, ref inp; inputs) {
        immutable size_t tocOff = HEADER_SIZE + idx * ENTRY_SIZE;
        writeU64LE(pak[tocOff .. tocOff + 8], hashes[idx]);
        writeU64LE(pak[tocOff + 8 .. tocOff + 16], cast(ulong) offsets[idx]);
        writeU64LE(pak[tocOff + 16 .. tocOff + 24], cast(ulong) payloads[idx].length);
        writeU64LE(pak[tocOff + 24 .. tocOff + 32], cast(ulong) inp.data.length);
        pak[tocOff + 32] = cast(ubyte) methods[idx];
        pak[tocOff + 33 .. tocOff + 40] = 0;
    }

    void encryptRange(size_t idx) @trusted {
        immutable size_t packedSz = payloads[idx].length;
        if (packedSz == 0) return;
        immutable size_t cursor = offsets[idx];
        pak[cursor .. cursor + packedSz] = payloads[idx][];
        pakCrypt(pak[cursor .. cursor + packedSz], key, hashes[idx], cast(ulong) cursor * 0x9E37_79B9_7F4A_7C15UL);
    }

    if (count >= 2 && totalPayload >= 1024 * 1024 && cpus > 1) {
        shared size_t nextEnc = 0;
        immutable size_t numWorkers = min(cpus, count);
        void encWorker() @trusted {
            for (;;) {
                immutable size_t idx = atomicOp!"+="(nextEnc, size_t(1)) - 1;
                if (idx >= count) break;
                encryptRange(idx);
            }
        }
        () @trusted {
            auto threads = new Thread[numWorkers - 1];
            foreach (ref t; threads) {
                t = new Thread(&encWorker);
                t.start();
            }
            encWorker();
            foreach (t; threads) t.join();
        }();
    } else {
        foreach (idx; 0 .. count) encryptRange(idx);
    }

    immutable size_t tagOff = HEADER_SIZE + count * ENTRY_SIZE;
    writeU64LE(pak[tagOff .. tagOff + TOC_TAG_SIZE], TOC_TAG_VALUE);
    pakCrypt(pak[HEADER_SIZE .. HEADER_SIZE + tocBytesLen], key, TOC_SALT_ID, cast(ulong) tocSeed);
    return pak;
}

/// Build an encrypted `GEPK` v2 container from in-memory inputs, compressing each
/// entry with zstd before encryption when smaller (`compressionLevel == 0` disables compression).
ubyte[] buildAssetPak(
    scope const(PakInput)[] inputs,
    ulong key,
    uint tocSeed = 0x4745_504BU,
    int compressionLevel = DEFAULT_PAK_COMPRESSION_LEVEL
) @safe {
    return buildAssetPakCached(inputs, key, "", tocSeed, compressionLevel);
}
