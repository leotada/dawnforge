/// Cached static engine archive builder for external-project exports.
/// Computes a deterministic fingerprint over target, compiler version, build flags,
/// engine/bindings/zipd sources, and embedded shaders. On cache miss with LDC,
/// compiles engine modules in parallel batches and packs them with `llvm-ar` / `ar`.
module editor.export_cache;

import std.algorithm : canFind, min, sort;
import std.array : join, replace;
import std.file : dirEntries, exists, getSize, isDir, isFile, mkdirRecurse, read, rename, rmdirRecurse, SpanMode, timeLastModified, write;
import std.format : format;
import std.parallelism : parallel, totalCPUs;
import std.path : baseName, buildPath, dirName, extension, relativePath;
import std.process : environment, execute;
import std.range : iota;
import std.string : split, strip;

import editor.build_export : ExportTarget, exportTargetId, exportTargetTriple;
import engine.core.log : info, warn;

@safe:

struct EngineArchiveRequest {
    ExportTarget target;
    string compilerBin;
    string engineRoot;
    string cacheDir;
    bool release = false;
    bool symGc = false;
    const(string)[] extraVersions;
    const(string)[] engineFiles;
}

struct EngineArchiveResult {
    bool ok = false;
    bool cacheHit = false;
    string archivePath;
}

private enum ulong FNV_OFFSET = 0xcbf29ce484222325UL;
private enum ulong FNV_PRIME = 0x100000001b3UL;

private void fnvMixBytes(ref ulong h, scope const(void)[] raw) pure nothrow @nogc @trusted {
    auto bytes = cast(const(ubyte)[]) raw;
    foreach (b; bytes) {
        h ^= cast(ulong) b;
        h *= FNV_PRIME;
    }
}

private void fnvMixStr(ref ulong h, scope const(char)[] s) pure nothrow @nogc {
    fnvMixBytes(h, s);
    h ^= 0;
    h *= FNV_PRIME;
}

private void fnvMixU64(ref ulong h, ulong v) pure nothrow @nogc {
    foreach (i; 0 .. 8) {
        h ^= (v >> (i * 8)) & 0xFF;
        h *= FNV_PRIME;
    }
}

private bool isScriptWrapper(string path) @trusted {
    try {
        if (!exists(path) || !isFile(path)) return false;
        import std.stdio : File;
        auto f = File(path, "rb");
        ubyte[2] magic;
        auto got = f.rawRead(magic[]);
        return got.length == 2 && got[0] == '#' && got[1] == '!';
    } catch (Exception) {
        return false;
    }
}

private string findNonWrapperOnPath(scope const(char)[] tool) @trusted {
    string pathEnv;
    try {
        pathEnv = environment.get("PATH", "");
    } catch (Exception) {
        return null;
    }
    version (Windows) {
        enum sep = ';';
    } else {
        enum sep = ':';
    }
    foreach (dir; pathEnv.split(sep)) {
        if (dir.length == 0) continue;
        string cand = buildPath(dir, tool);
        try {
            if (exists(cand) && isFile(cand) && !isScriptWrapper(cand)) {
                return cand;
            }
        } catch (Exception) {}
    }
    return null;
}

private string firstVersionLine(string bin) @trusted {
    try {
        auto r = execute([bin, "--version"]);
        if (r.status != 0) return "";
        foreach (line; r.output.split('\n')) {
            auto t = line.strip();
            if (t.length > 0) return t;
        }
    } catch (Exception) {}
    return "";
}

private string resolveArchiver(ExportTarget target) @trusted {
    string[] candidates = target == ExportTarget.windowsX86_64
        ? ["llvm-ar", "ar"]
        : ["llvm-ar", "ar"];
    foreach (cand; candidates) {
        auto found = findNonWrapperOnPath(cand);
        if (found.length > 0) return found;
    }
    return null;
}

private bool resolveRawCompiler(
    ExportTarget target,
    string compilerBin,
    out string rawCompiler,
    out bool isLdc,
    out string[] extraTargetFlags,
    out string versionLine
) @trusted {
    rawCompiler = compilerBin;
    extraTargetFlags = null;
    versionLine = firstVersionLine(compilerBin);
    immutable string bname = baseName(compilerBin);
    isLdc = (bname == "ldc2" || bname == "ldc");

    if (!isScriptWrapper(compilerBin)) {
        return versionLine.length > 0;
    }

    // Support cross-compiler wrappers (e.g. Windows ldc2-wrapper.sh) by locating the real LDC binary.
    if (isLdc && target == ExportTarget.windowsX86_64) {
        auto realLdc = findNonWrapperOnPath("ldc2");
        if (realLdc.length > 0) {
            immutable realVer = firstVersionLine(realLdc);
            if (realVer.length > 0 && (versionLine.length == 0 || realVer == versionLine)) {
                rawCompiler = realLdc;
                versionLine = realVer;
                extraTargetFlags = ["-mtriple=" ~ exportTargetTriple(target), "-mscrtlib=libcmt"];
                return true;
            }
        }
    }
    return false;
}

private ulong computeFingerprint(const ref EngineArchiveRequest req, string versionLine) @trusted {
    ulong h = FNV_OFFSET;
    fnvMixStr(h, "dawnforge-engine-lib-v1");
    fnvMixStr(h, exportTargetId(req.target));
    fnvMixStr(h, versionLine);
    fnvMixU64(h, req.release ? 1 : 0);
    fnvMixU64(h, req.symGc ? 1 : 0);
    foreach (v; req.extraVersions) {
        if (v.length > 0) fnvMixStr(h, v);
    }

    string[] files = req.engineFiles.dup;
    files.sort();
    foreach (f; files) {
        auto rel = relativePath(f, req.engineRoot).replace("\\", "/");
        fnvMixStr(h, rel);
        fnvMixU64(h, getSize(f));
        fnvMixU64(h, cast(ulong) timeLastModified(f).stdTime);
    }

    // Shaders are embedded via `-J assets/shaders` during engine compilation.
    immutable shadersDir = buildPath(req.engineRoot, "assets/shaders");
    if (exists(shadersDir) && isDir(shadersDir)) {
        string[] shaderFiles;
        foreach (entry; dirEntries(shadersDir, SpanMode.depth)) {
            if (entry.isFile) shaderFiles ~= entry.name;
        }
        shaderFiles.sort();
        foreach (sf; shaderFiles) {
            auto rel = relativePath(sf, req.engineRoot).replace("\\", "/");
            fnvMixStr(h, rel);
            fnvMixU64(h, getSize(sf));
            fnvMixU64(h, cast(ulong) timeLastModified(sf).stdTime);
        }
    }

    return h;
}

private string[] commonEngineFlags(
    const ref EngineArchiveRequest req,
    bool isLdc,
    const(string)[] extraTargetFlags
) pure {
    string[] args;
    args ~= "-preview=dip1000";
    args ~= extraTargetFlags;
    if (isLdc) {
        if (req.release) args ~= ["-O3", "-release"];
    } else {
        args ~= "-defaultlib=libphobos2.a";
    }
    args ~= [
        "-P-std=c17",
        "-P-I" ~ buildPath(req.engineRoot, "vendor/box3d/include"),
        "-I" ~ buildPath(req.engineRoot, "source"),
        "-I" ~ buildPath(req.engineRoot, "vendor/zipd"),
        "-I" ~ buildPath(req.engineRoot, "source/bindings/box3d"),
        "-I" ~ buildPath(req.engineRoot, "source/bindings/recast"),
        "-J" ~ buildPath(req.engineRoot, "assets/shaders"),
    ];

    void addVer(string v) {
        args ~= (isLdc ? "-d-version=" : "-version=") ~ v;
    }

    addVer("StaticSDLDeps");
    if (req.symGc) {
        addVer("Symgc_cards");
        addVer("Symgc_druntime_hooks");
        args ~= isLdc ? "-gc-card-marking" : "-preview=gcbarrier";
    }
    foreach (v; req.extraVersions) {
        if (v.length > 0) addVer(v);
    }
    return args;
}

/// Build or reuse a cached static archive containing all engine, binding, zipd, and ImportC objects.
/// Falls back cleanly (`ok = false`) if a custom wrapper or archiver is unavailable so the caller
/// can transparently perform a single-step full compile.
EngineArchiveResult buildOrReuseEngineArchive(const ref EngineArchiveRequest req) @trusted {
    EngineArchiveResult res;
    if (req.cacheDir.length == 0 || req.engineFiles.length == 0) return res;

    string rawCompiler;
    bool isLdc = false;
    string[] extraTargetFlags;
    string versionLine;
    if (!resolveRawCompiler(req.target, req.compilerBin, rawCompiler, isLdc, extraTargetFlags, versionLine)) {
        return res;
    }

    immutable ulong fp = computeFingerprint(req, versionLine);
    immutable string compilerTag = isLdc ? "ldc" : "dmd";
    immutable string ext = req.target == ExportTarget.windowsX86_64 ? ".lib" : ".a";
    immutable string libDir = buildPath(req.cacheDir, "engine-lib");
    immutable string archiveName = format("%s-%s-%s-%016x%s",
        exportTargetId(req.target), compilerTag, req.release ? "rel" : "dbg", fp, ext);
    immutable string archivePath = buildPath(libDir, archiveName);

    try {
        if (exists(archivePath) && isFile(archivePath) && getSize(archivePath) > 0) {
            res.ok = true;
            res.cacheHit = true;
            res.archivePath = archivePath;
            return res;
        }
        mkdirRecurse(libDir);
    } catch (Exception e) {
        warn("Export cache: cannot prepare %s: %s", libDir, e.msg);
        return res;
    }

    immutable string tmpDir = buildPath(libDir, format(".tmp-%016x", fp));
    void cleanupTmp() @trusted {
        try { if (exists(tmpDir)) rmdirRecurse(tmpDir); } catch (Exception) {}
    }
    scope (exit) cleanupTmp();

    try {
        if (exists(tmpDir)) rmdirRecurse(tmpDir);
        mkdirRecurse(tmpDir);
    } catch (Exception e) {
        warn("Export cache: cannot create temp dir %s: %s", tmpDir, e.msg);
        return res;
    }

    immutable string tmpArchive = buildPath(tmpDir, "engine_tmp" ~ ext);
    auto baseFlags = commonEngineFlags(req, isLdc, extraTargetFlags);

    if (!isLdc) {
        string[] args = baseFlags.dup;
        args ~= "-lib";
        args ~= "-od=" ~ tmpDir;
        args ~= "-of=" ~ tmpArchive;
        args ~= req.engineFiles;
        immutable rsp = buildPath(tmpDir, "engine_lib.rsp");
        write(rsp, args.join("\n") ~ "\n");

        info("Export cache: building engine archive with %s...", rawCompiler);
        auto r = execute([rawCompiler, "@" ~ rsp]);
        if (r.status != 0 || !exists(tmpArchive)) {
            warn("Export cache: DMD -lib failed (%d), falling back to full compile:\n%s", r.status, r.output);
            return res;
        }
    } else {
        string arBin = resolveArchiver(req.target);
        if (arBin.length == 0) {
            // Fallback to single-invocation ldc2 -lib
            string[] args = baseFlags.dup;
            args ~= "-lib";
            args ~= "-od=" ~ tmpDir;
            args ~= "-of=" ~ tmpArchive;
            args ~= req.engineFiles;
            immutable rsp = buildPath(tmpDir, "engine_lib.rsp");
            write(rsp, args.join("\n") ~ "\n");
            info("Export cache: building engine archive with %s -lib...", rawCompiler);
            auto r = execute([rawCompiler, "@" ~ rsp]);
            if (r.status != 0 || !exists(tmpArchive)) {
                warn("Export cache: LDC -lib failed (%d), falling back to full compile:\n%s", r.status, r.output);
                return res;
            }
        } else {
            // Partition D sources into parallel batches + one batch for ImportC files.
            string[] dFiles;
            string[] cFiles;
            foreach (f; req.engineFiles) {
                if (extension(f) == ".c") cFiles ~= f;
                else dFiles ~= f;
            }
            dFiles.sort();

            immutable size_t cpus = totalCPUs > 0 ? cast(size_t) totalCPUs : 1;
            immutable size_t numBatches = min(min(cpus, size_t(8)), dFiles.length > 0 ? dFiles.length : size_t(1));
            string[][] batches;
            if (dFiles.length > 0) {
                batches.length = numBatches;
                immutable size_t perBatch = (dFiles.length + numBatches - 1) / numBatches;
                foreach (bi; 0 .. numBatches) {
                    immutable size_t s = bi * perBatch;
                    if (s >= dFiles.length) break;
                    immutable size_t e = min(s + perBatch, dFiles.length);
                    batches[bi] = dFiles[s .. e];
                }
            }
            if (cFiles.length > 0) {
                batches ~= cFiles;
            }

            immutable string objExt = req.target == ExportTarget.windowsX86_64 ? ".obj" : ".o";
            auto objPaths = new string[batches.length];
            auto statuses = new int[batches.length];
            auto outputs = new string[batches.length];

            info("Export cache: compiling engine archive in %d parallel batch(es) with %s...",
                cast(int) batches.length, rawCompiler);

            foreach (bi; parallel(iota(batches.length), 1)) {
                if (batches[bi].length == 0) {
                    statuses[bi] = 0;
                    continue;
                }
                immutable string objPath = buildPath(tmpDir, format("batch_%d%s", cast(int) bi, objExt));
                objPaths[bi] = objPath;
                string[] args = baseFlags.dup;
                args ~= ["-c", "-singleobj", "-of=" ~ objPath];
                args ~= batches[bi];
                immutable string rsp = buildPath(tmpDir, format("batch_%d.rsp", cast(int) bi));
                write(rsp, args.join("\n") ~ "\n");
                auto r = execute([rawCompiler, "@" ~ rsp]);
                statuses[bi] = r.status;
                outputs[bi] = r.output;
            }

            string[] builtObjs;
            foreach (bi; 0 .. batches.length) {
                if (batches[bi].length == 0) continue;
                if (statuses[bi] != 0 || !exists(objPaths[bi])) {
                    warn("Export cache: LDC batch %d failed (%d), falling back to full compile:\n%s",
                        cast(int) bi, statuses[bi], outputs[bi]);
                    return res;
                }
                builtObjs ~= objPaths[bi];
            }

            string[] arArgs = [arBin, "rcs", tmpArchive];
            arArgs ~= builtObjs;
            auto arRes = execute(arArgs);
            if (arRes.status != 0 || !exists(tmpArchive)) {
                warn("Export cache: %s failed (%d), falling back to full compile:\n%s",
                    arBin, arRes.status, arRes.output);
                return res;
            }
        }
    }

    try {
        rename(tmpArchive, archivePath);
        res.ok = true;
        res.cacheHit = false;
        res.archivePath = archivePath;
        return res;
    } catch (Exception e) {
        // Another concurrent build may have published it first.
        if (exists(archivePath) && isFile(archivePath) && getSize(archivePath) > 0) {
            res.ok = true;
            res.cacheHit = true;
            res.archivePath = archivePath;
            return res;
        }
        warn("Export cache: failed to publish archive %s: %s", archivePath, e.msg);
        return res;
    }
}
