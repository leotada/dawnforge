/// Content-addressed disk cache for pre-encryption Zstd payloads used by `GEPK` v2 packing.
/// Cached entries are keyed by raw content XXH64, byte length, and compression level — independent
/// of the build's encryption key, so Linux/Windows/repeated exports share compressed assets.
module engine.assets.pak_cache;

import core.atomic : atomicOp;
import std.file : exists, mkdirRecurse, read, remove, rename, write;
import std.format : format;
import std.path : buildPath, dirName;
import std.process : thisProcessID;

import zipd.compressor.xxhash : xxh64;

@safe:

enum PakCacheHit : ubyte {
    miss = 0,
    zstd = 1,
    stored = 2,
}

private enum string CACHE_SUBDIR = "pak-zstd";
private shared ulong g_tmpSeq = 0;

/// Compute the content hash for a raw asset payload.
ulong pakCacheContentHash(scope const(ubyte)[] rawData) pure nothrow @nogc {
    return xxh64(rawData, 0);
}

private string entryBasePath(string cacheDir, ulong contentHash, size_t rawLen, int level) pure {
    immutable shard = format("%02x", cast(uint)((contentHash >> 56) & 0xFF));
    immutable stem = format("%016x_%u_L%d", contentHash, rawLen, level);
    return buildPath(cacheDir, CACHE_SUBDIR, shard, stem);
}

/// Look up a cached pre-encryption payload for `(contentHash, rawLen, level)`.
/// Returns `miss` if absent or if reading fails.
PakCacheHit pakCacheLookup(
    string cacheDir,
    ulong contentHash,
    size_t rawLen,
    int level,
    out ubyte[] outCompressed
) @trusted {
    outCompressed = null;
    if (cacheDir.length == 0) return PakCacheHit.miss;

    try {
        immutable base = entryBasePath(cacheDir, contentHash, rawLen, level);
        immutable zstPath = base ~ ".zst";
        if (exists(zstPath)) {
            auto bytes = cast(ubyte[]) read(zstPath);
            if (bytes.length > 0 && bytes.length < rawLen) {
                outCompressed = bytes;
                return PakCacheHit.zstd;
            }
        }
        immutable rawPath = base ~ ".raw";
        if (exists(rawPath)) {
            return PakCacheHit.stored;
        }
    } catch (Exception) {
        outCompressed = null;
        return PakCacheHit.miss;
    }
    return PakCacheHit.miss;
}

/// Store a compression outcome atomically in `cacheDir`. Failures are silently ignored
/// so read-only or restricted environments never abort an export.
void pakCacheStore(
    string cacheDir,
    ulong contentHash,
    size_t rawLen,
    int level,
    bool wasCompressed,
    scope const(ubyte)[] compressed
) @trusted {
    if (cacheDir.length == 0) return;

    try {
        immutable base = entryBasePath(cacheDir, contentHash, rawLen, level);
        immutable target = base ~ (wasCompressed ? ".zst" : ".raw");
        if (exists(target)) return;

        immutable parent = dirName(target);
        mkdirRecurse(parent);

        immutable seq = atomicOp!"+="(g_tmpSeq, 1UL);
        immutable tmpPath = format("%s.%u.%u.tmp", target, cast(uint) thisProcessID(), seq);
        scope (failure) {
            try { if (exists(tmpPath)) remove(tmpPath); } catch (Exception) {}
        }

        if (wasCompressed) {
            write(tmpPath, compressed);
        } else {
            write(tmpPath, cast(const(ubyte)[]) []);
        }
        rename(tmpPath, target);
    } catch (Exception) {
        // Best-effort cache write
    }
}

@("pak_cache: miss, zstd hit, stored marker, level mismatch, and graceful invalid path")
unittest {
    import std.file : rmdirRecurse;

    immutable dir = "build/test_pak_cache";
    if (exists(dir)) rmdirRecurse(dir);
    scope (exit) { if (exists(dir)) rmdirRecurse(dir); }

    const ubyte[] raw = cast(const(ubyte)[]) "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";
    const ubyte[] zst = [0x28, 0xB5, 0x2F, 0xFD, 1, 2, 3, 4];
    immutable h = pakCacheContentHash(raw);

    ubyte[] outBuf;
    assert(pakCacheLookup(dir, h, raw.length, 3, outBuf) == PakCacheHit.miss);

    pakCacheStore(dir, h, raw.length, 3, true, zst);
    assert(pakCacheLookup(dir, h, raw.length, 3, outBuf) == PakCacheHit.zstd);
    assert(outBuf == zst);

    // Different compression level is a miss
    assert(pakCacheLookup(dir, h, raw.length, 6, outBuf) == PakCacheHit.miss);

    // Incompressible marker
    immutable h2 = pakCacheContentHash(cast(const(ubyte)[]) "incompressible");
    pakCacheStore(dir, h2, 14, 3, false, null);
    assert(pakCacheLookup(dir, h2, 14, 3, outBuf) == PakCacheHit.stored);

    // Empty cacheDir disables cache cleanly
    assert(pakCacheLookup("", h, raw.length, 3, outBuf) == PakCacheHit.miss);
    pakCacheStore("", h, raw.length, 3, true, zst);
}
