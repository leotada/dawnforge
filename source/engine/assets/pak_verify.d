/// Single-pass (and parallel) multi-pattern obfuscation scanner for `GEPK` v2 asset packs.
/// Uses the exact Wu-Manber algorithm (2-byte block shift table + CSR bigram buckets) so
/// checking thousands of asset filenames plus GLB/PNG headers scans the pak buffer once
/// instead of `O(N * M)` times.
module engine.assets.pak_verify;

import core.atomic : atomicLoad, atomicStore, MemoryOrder;
import core.thread : Thread;
import std.algorithm : canFind, min;
import std.format : format;
import std.parallelism : totalCPUs;
import std.path : baseName;

@safe:

private enum immutable(ubyte)[] GLB_MAGIC = cast(immutable(ubyte)[]) "glTF\x02\x00\x00\x00";
private enum immutable(ubyte)[] PNG_MAGIC = cast(immutable(ubyte)[]) "\x89PNG\r\n\x1a\n";
private enum size_t MIN_LEAF_LEN = 5;
private enum size_t PARALLEL_MIN_BYTES = 4 * 1024 * 1024;
private enum size_t SHIFT_TABLE_SIZE = 65536;

private enum NeedleKind : ubyte {
    glbMagic = 0,
    pngMagic = 1,
    filename = 2,
}

private struct Needle {
    const(ubyte)[] bytes;
    string label;
    NeedleKind kind;
    size_t origIndex;
}

private struct MatchHit {
    bool found = false;
    NeedleKind kind = NeedleKind.filename;
    size_t origIndex = size_t.max;
    size_t pos = size_t.max;
    string label;
}

private struct WuManberIndex {
    Needle[] needles;
    ubyte[] shift; // length 65536
    uint[] bucketStart; // length 65537
    uint[] bucketItems;
    size_t minLen;
    size_t maxLen;
}

private bool isBetterHit(const ref MatchHit a, const ref MatchHit b) pure nothrow @nogc {
    if (!a.found) return false;
    if (!b.found) return true;
    // Match legacy verification priority: GLB magic, PNG magic, then filename order.
    if (a.kind != b.kind) return a.kind < b.kind;
    if (a.origIndex != b.origIndex) return a.origIndex < b.origIndex;
    return a.pos < b.pos;
}

private string formatHitReport(const ref MatchHit hit) pure {
    final switch (hit.kind) {
        case NeedleKind.glbMagic:
            return "Asset pak contains unencrypted GLB header";
        case NeedleKind.pngMagic:
            return "Asset pak contains unencrypted PNG header";
        case NeedleKind.filename:
            return "Asset pak contains plaintext filename: " ~ hit.label;
    }
}

private WuManberIndex buildIndex(scope const(string)[] sampleFilenames) pure {
    WuManberIndex idx;
    idx.needles ~= Needle(GLB_MAGIC, "", NeedleKind.glbMagic, 0);
    idx.needles ~= Needle(PNG_MAGIC, "", NeedleKind.pngMagic, 0);

    bool[string] seen;
    foreach (origIdx, name; sampleFilenames) {
        auto leaf = baseName(name);
        if (leaf.length < MIN_LEAF_LEN) continue;
        if (leaf in seen) continue;
        seen[leaf] = true;
        idx.needles ~= Needle(cast(const(ubyte)[]) leaf, leaf, NeedleKind.filename, origIdx);
    }

    size_t minL = idx.needles[0].bytes.length;
    size_t maxL = minL;
    foreach (ref nd; idx.needles[1 .. $]) {
        if (nd.bytes.length < minL) minL = nd.bytes.length;
        if (nd.bytes.length > maxL) maxL = nd.bytes.length;
    }
    idx.minLen = minL;
    idx.maxLen = maxL;

    idx.shift = new ubyte[SHIFT_TABLE_SIZE];
    immutable ubyte maxShift = cast(ubyte) min(minL - 1, size_t(ubyte.max));
    idx.shift[] = maxShift;

    auto counts = new uint[SHIFT_TABLE_SIZE];
    foreach (ref nd; idx.needles) {
        const p = nd.bytes[0 .. minL];
        foreach (j; 0 .. minL - 1) {
            immutable uint bg = cast(uint) p[j] | (cast(uint) p[j + 1] << 8);
            immutable size_t rawShift = (minL - 2) - j;
            immutable ubyte s = cast(ubyte) min(rawShift, size_t(ubyte.max));
            if (s < idx.shift[bg]) idx.shift[bg] = s;
        }
        immutable uint tailBg = cast(uint) p[minL - 2] | (cast(uint) p[minL - 1] << 8);
        counts[tailBg]++;
    }

    idx.bucketStart = new uint[SHIFT_TABLE_SIZE + 1];
    uint total = 0;
    foreach (b; 0 .. SHIFT_TABLE_SIZE) {
        idx.bucketStart[b] = total;
        total += counts[b];
    }
    idx.bucketStart[SHIFT_TABLE_SIZE] = total;

    idx.bucketItems = new uint[total];
    auto cursor = idx.bucketStart[0 .. SHIFT_TABLE_SIZE].dup;
    foreach (ni, ref nd; idx.needles) {
        const p = nd.bytes[0 .. minL];
        immutable uint tailBg = cast(uint) p[minL - 2] | (cast(uint) p[minL - 1] << 8);
        idx.bucketItems[cursor[tailBg]++] = cast(uint) ni;
    }

    return idx;
}

/// Scan `pakBytes` for candidate start positions in `[startPos, endPosExclusive)`.
/// Only matches whose starting index lies in `[startPos, endPosExclusive)` are reported,
/// checking full needle bytes up to `pakBytes.length`.
private MatchHit scanSlice(
    scope const(WuManberIndex) idx,
    scope const(ubyte)[] pakBytes,
    size_t startPos,
    size_t endPosExclusive,
    shared(bool)* stopFlag = null
) pure nothrow @nogc {
    MatchHit best;
    immutable size_t m = idx.minLen;
    if (pakBytes.length < m || startPos >= endPosExclusive) return best;

    immutable size_t maxValidStart = pakBytes.length - m + 1;
    immutable size_t limitStart = min(endPosExclusive, maxValidStart);
    if (startPos >= limitStart) return best;

    immutable size_t endI = limitStart + (m - 1);
    size_t i = startPos + (m - 1);
    size_t iter = 0;

    while (i < endI) {
        if (stopFlag !is null && (++iter & 0xFFFF) == 0) {
            if (() @trusted { return atomicLoad!(MemoryOrder.raw)(*stopFlag); }()) {
                break;
            }
        }
        immutable uint bg = cast(uint) pakBytes[i - 1] | (cast(uint) pakBytes[i] << 8);
        immutable ubyte s = idx.shift[bg];
        if (s > 0) {
            i += s;
            continue;
        }
        immutable size_t pos = i - (m - 1);
        immutable uint bStart = idx.bucketStart[bg];
        immutable uint bEnd = idx.bucketStart[bg + 1];
        foreach (bi; bStart .. bEnd) {
            const nd = idx.needles[idx.bucketItems[bi]];
            if (pos + nd.bytes.length <= pakBytes.length
                && pakBytes[pos .. pos + nd.bytes.length] == nd.bytes)
            {
                MatchHit cand;
                cand.found = true;
                cand.kind = nd.kind;
                cand.origIndex = nd.origIndex;
                cand.pos = pos;
                cand.label = nd.label;
                if (isBetterHit(cand, best)) {
                    best = cand;
                    if (best.kind == NeedleKind.glbMagic) {
                        if (stopFlag !is null) {
                            () @trusted { atomicStore!(MemoryOrder.raw)(*stopFlag, true); }();
                        }
                        return best;
                    }
                }
            }
        }
        i += 1;
    }

    return best;
}

/// Pure single-threaded single-pass Wu-Manber check matching legacy `verifyPakObfuscation`.
bool scanPakObfuscation(
    scope const(ubyte)[] pakBytes,
    scope const(string)[] sampleFilenames,
    out string outReport
) pure {
    immutable idx = buildIndex(sampleFilenames);
    immutable hit = scanSlice(idx, pakBytes, 0, pakBytes.length, null);
    if (hit.found) {
        outReport = formatHitReport(hit);
        return false;
    }
    outReport = format("Verified GEPK obfuscation across %d asset entries (%d bytes)",
        cast(int) sampleFilenames.length, cast(int) pakBytes.length);
    return true;
}

/// Parallel single-pass Wu-Manber check across disjoint start-position ranges.
/// Falls back to `scanPakObfuscation` for buffers smaller than `PARALLEL_MIN_BYTES`.
bool scanPakObfuscationParallel(
    scope const(ubyte)[] pakBytes,
    scope const(string)[] sampleFilenames,
    out string outReport
) @trusted {
    if (pakBytes.length < PARALLEL_MIN_BYTES) {
        return scanPakObfuscation(pakBytes, sampleFilenames, outReport);
    }

    const size_t cpus = totalCPUs > 0 ? cast(size_t) totalCPUs : 1;
    size_t workers = min(cpus, size_t(16));
    immutable size_t minChunk = 1024 * 1024;
    if (pakBytes.length / minChunk < workers) {
        workers = pakBytes.length / minChunk;
    }
    if (workers <= 1) {
        return scanPakObfuscation(pakBytes, sampleFilenames, outReport);
    }

    immutable idx = buildIndex(sampleFilenames);
    auto hits = new MatchHit[workers];
    immutable size_t chunkSize = (pakBytes.length + workers - 1) / workers;
    shared bool stopFlag = false;

    Thread makeWorker(size_t w, size_t s, size_t e) {
        return new Thread({
            if (s < e) {
                hits[w] = scanSlice(idx, pakBytes, s, e, &stopFlag);
            }
        });
    }

    auto threads = new Thread[workers - 1];
    foreach (ti; 0 .. workers - 1) {
        immutable size_t w = ti + 1;
        immutable size_t s = w * chunkSize;
        immutable size_t e = min(s + chunkSize, pakBytes.length);
        threads[ti] = makeWorker(w, s, e);
        threads[ti].start();
    }

    hits[0] = scanSlice(idx, pakBytes, 0, min(chunkSize, pakBytes.length), &stopFlag);
    foreach (t; threads) t.join();

    MatchHit best;
    foreach (ref h; hits) {
        if (isBetterHit(h, best)) best = h;
    }
    if (best.found) {
        outReport = formatHitReport(best);
        return false;
    }
    outReport = format("Verified GEPK obfuscation across %d asset entries (%d bytes)",
        cast(int) sampleFilenames.length, cast(int) pakBytes.length);
    return true;
}

@("pak_verify: Wu-Manber matches naive canFind across boundaries, magics, and parallel slices")
unittest {
    static bool naiveCheck(scope const(ubyte)[] pakBytes, scope const(string)[] names, out string rep) {
        if (pakBytes.canFind(GLB_MAGIC)) {
            rep = "Asset pak contains unencrypted GLB header";
            return false;
        }
        if (pakBytes.canFind(PNG_MAGIC)) {
            rep = "Asset pak contains unencrypted PNG header";
            return false;
        }
        foreach (n; names) {
            auto leaf = baseName(n);
            if (leaf.length >= MIN_LEAF_LEN && pakBytes.canFind(cast(const(ubyte)[]) leaf)) {
                rep = "Asset pak contains plaintext filename: " ~ leaf;
                return false;
            }
        }
        rep = "ok";
        return true;
    }

    // Build deterministic pseudo-random buffer
    auto buf = new ubyte[4096];
    ulong rng = 0xDEAD_BEEF_CAFE_BABEUL;
    foreach (ref b; buf) {
        rng = rng * 6364136223846793005UL + 1442695040888963407UL;
        b = cast(ubyte)(rng >> 56);
    }

    string[] names = [
        "a/b/short.glb",
        "a/b/abcd", // len 4 -> ignored
        "x/y/player_ship.glb",
        "dup/player_ship.glb", // duplicate leaf
        "audio/siren_loop_01.ogg",
        "data/mission_rules.kdl",
    ];

    string r1, r2;
    assert(scanPakObfuscation(buf, names, r1));
    assert(naiveCheck(buf, names, r2));

    // Inject needle at start, middle, and exact end
    foreach (pos; [size_t(0), size_t(1337), buf.length - "player_ship.glb".length]) {
        auto copyBuf = buf.dup;
        copyBuf[pos .. pos + "player_ship.glb".length] = cast(const(ubyte)[]) "player_ship.glb";
        assert(!scanPakObfuscation(copyBuf, names, r1));
        assert(!naiveCheck(copyBuf, names, r2));
        assert(r1 == r2, r1 ~ " vs " ~ r2);
    }

    // Priority check: GLB magic wins over filename even if filename appears earlier
    {
        auto copyBuf = buf.dup;
        copyBuf[10 .. 10 + "mission_rules.kdl".length] = cast(const(ubyte)[]) "mission_rules.kdl";
        copyBuf[3000 .. 3000 + GLB_MAGIC.length] = GLB_MAGIC[];
        assert(!scanPakObfuscation(copyBuf, names, r1));
        assert(!naiveCheck(copyBuf, names, r2));
        assert(r1 == r2, r1 ~ " vs " ~ r2);
    }

    // Short (<5 byte) leaf must be ignored
    {
        auto copyBuf = buf.dup;
        copyBuf[200 .. 204] = cast(const(ubyte)[]) "abcd";
        assert(scanPakObfuscation(copyBuf, ["dir/abcd"], r1));
    }

    // Exact match on small buffer and empty sample list
    assert(scanPakObfuscation(cast(const(ubyte)[]) "tiny", [], r1));
    assert(!scanPakObfuscation(PNG_MAGIC, [], r1) && r1.canFind("PNG"));

    // Parallel slice boundary test (>= 4 MiB)
    auto big = new ubyte[PARALLEL_MIN_BYTES + 1024];
    foreach (i, ref b; big) {
        rng = rng * 6364136223846793005UL + 1442695040888963407UL;
        b = cast(ubyte)((rng >> 56) | 0x80); // high bit set so ASCII needles never appear by accident
    }
    assert(scanPakObfuscationParallel(big, names, r1));

    // Place a needle right across the approximate midpoint boundary between workers
    immutable size_t mid = big.length / 2 - 4;
    immutable string needle = "siren_loop_01.ogg";
    big[mid .. mid + needle.length] = cast(const(ubyte)[]) needle;
    assert(!scanPakObfuscationParallel(big, names, r1));
    assert(r1 == "Asset pak contains plaintext filename: " ~ needle, r1);
}
