/// Self-embedded `GEPK` v2 asset pak support via a binary EOF trailer (`GEPKTAIL`).
/// Appending `assets.pak` directly to an executable avoids feeding hundreds of megabytes
/// through the D compiler frontend/linker as `import("assets.pak")`.
///
/// Trailer format (last 24 bytes of executable, little-endian):
///   [0 ..  8] magic  = "GEPKTAIL"
///   [8 .. 16] offset = byte offset of the GEPK header inside the binary
///   [16 .. 24] length = byte length of the GEPK container
module engine.assets.pak_self;

import std.file : exists, isFile, thisExePath;
import std.stdio : File, SEEK_END, SEEK_SET;

@safe:

enum size_t GEPK_TAIL_SIZE = 24;
private enum ubyte[8] GEPK_TAIL_MAGIC = cast(immutable(ubyte)[8]) "GEPKTAIL";

private void writeU64LE(scope ubyte[] dst, ulong v) pure nothrow @nogc {
    foreach (i; 0 .. 8) dst[i] = cast(ubyte)((v >> (i * 8)) & 0xFF);
}

private ulong readU64LE(scope const(ubyte)[] src) pure nothrow @nogc {
    ulong v = 0;
    foreach (i; 0 .. 8) v |= cast(ulong) src[i] << (i * 8);
    return v;
}

version (Posix) {
    import core.sys.posix.fcntl : open, O_RDONLY;
    import core.sys.posix.sys.mman : MAP_FAILED, MAP_PRIVATE, mmap, munmap, PROT_READ;
    import core.sys.posix.unistd : close, sysconf, _SC_PAGESIZE;

    private __gshared void* g_mmapBase = null;
    private __gshared size_t g_mmapLen = 0;
    private __gshared int g_mmapFd = -1;
} else version (Windows) {
    import core.sys.windows.windows :
        CloseHandle, CreateFileA, CreateFileMappingA, FILE_MAP_READ, FILE_SHARE_READ,
        GENERIC_READ, HANDLE, INVALID_HANDLE_VALUE, MapViewOfFile, OPEN_EXISTING,
        PAGE_READONLY, UnmapViewOfFile;

    private __gshared void* g_mapView = null;
    private __gshared HANDLE g_mapHandle = null;
    private __gshared HANDLE g_fileHandle = null;
}

/// Release any OS memory mapping owned by `mountAssetPakFromBinary` / `mountSelfAssetPak`.
package(engine.assets) void releaseSelfPakMapping() nothrow @nogc @trusted {
    version (Posix) {
        if (g_mmapBase !is null && g_mmapLen > 0) {
            munmap(g_mmapBase, g_mmapLen);
            g_mmapBase = null;
            g_mmapLen = 0;
        }
        if (g_mmapFd >= 0) {
            close(g_mmapFd);
            g_mmapFd = -1;
        }
    } else version (Windows) {
        if (g_mapView !is null) {
            UnmapViewOfFile(g_mapView);
            g_mapView = null;
        }
        if (g_mapHandle !is null) {
            CloseHandle(g_mapHandle);
            g_mapHandle = null;
        }
        if (g_fileHandle !is null) {
            CloseHandle(g_fileHandle);
            g_fileHandle = null;
        }
    }
}

/// Append a `GEPK` container and its 24-byte `GEPKTAIL` trailer to `binaryPath`.
void appendAssetPakToBinary(string binaryPath, scope const(ubyte)[] pakBytes) @trusted {
    import std.exception : enforce;

    enforce(exists(binaryPath) && isFile(binaryPath),
        "appendAssetPakToBinary: binary not found: " ~ binaryPath);
    enforce(pakBytes.length >= 16,
        "appendAssetPakToBinary: pak payload too small");

    auto f = File(binaryPath, "r+b");
    scope (exit) f.close();

    f.seek(0, SEEK_END);
    immutable ulong pakOffset = cast(ulong) f.tell();
    immutable ulong pakLength = cast(ulong) pakBytes.length;

    // Write in bounded chunks to stay friendly with buffered stdio
    enum size_t CHUNK = 4 * 1024 * 1024;
    size_t written = 0;
    while (written < pakBytes.length) {
        immutable size_t end = (written + CHUNK < pakBytes.length) ? (written + CHUNK) : pakBytes.length;
        f.rawWrite(pakBytes[written .. end]);
        written = end;
    }

    ubyte[GEPK_TAIL_SIZE] trailer;
    trailer[0 .. 8] = GEPK_TAIL_MAGIC[];
    writeU64LE(trailer[8 .. 16], pakOffset);
    writeU64LE(trailer[16 .. 24], pakLength);
    f.rawWrite(trailer[]);
    f.flush();
}

/// Inspect the EOF trailer of `binaryPath`. Returns true and fills `pakOffset`/`pakLength`
/// when a valid `GEPKTAIL` footer is present.
bool readAppendedAssetPakInfo(string binaryPath, out ulong pakOffset, out ulong pakLength) @trusted {
    pakOffset = 0;
    pakLength = 0;
    try {
        if (!exists(binaryPath) || !isFile(binaryPath)) return false;
        auto f = File(binaryPath, "rb");
        scope (exit) f.close();
        immutable ulong fileSize = cast(ulong) f.size();
        if (fileSize < GEPK_TAIL_SIZE + 16) return false;

        f.seek(cast(long)(fileSize - GEPK_TAIL_SIZE), SEEK_SET);
        ubyte[GEPK_TAIL_SIZE] trailer;
        auto got = f.rawRead(trailer[]);
        if (got.length != GEPK_TAIL_SIZE) return false;
        if (trailer[0 .. 8] != GEPK_TAIL_MAGIC[]) return false;

        immutable ulong off = readU64LE(trailer[8 .. 16]);
        immutable ulong len = readU64LE(trailer[16 .. 24]);
        if (len < 16) return false;
        if (off > fileSize - GEPK_TAIL_SIZE) return false;
        if (len != (fileSize - GEPK_TAIL_SIZE) - off) return false;

        pakOffset = off;
        pakLength = len;
        return true;
    } catch (Exception) {
        return false;
    }
}

/// Mount a `GEPK` pak appended to `binaryPath` (uses read-only mmap on POSIX/Windows,
/// falling back to `File.rawRead` on other platforms or if mapping fails).
bool mountAssetPakFromBinary(string binaryPath, ulong key, bool allowDiskFallback = false) @trusted {
    import engine.assets.pak : mountAssetPak;
    import std.string : toStringz;

    ulong pakOffset = 0;
    ulong pakLength = 0;
    if (!readAppendedAssetPakInfo(binaryPath, pakOffset, pakLength)) {
        return false;
    }
    if (pakLength > size_t.max) return false;

    version (Posix) {
        immutable long pageSzRaw = sysconf(_SC_PAGESIZE);
        if (pageSzRaw > 0) {
            immutable ulong pageSz = cast(ulong) pageSzRaw;
            immutable ulong alignedOff = pakOffset & ~(pageSz - 1);
            immutable ulong delta = pakOffset - alignedOff;
            immutable ulong mapLen64 = delta + pakLength;
            if (mapLen64 <= size_t.max) {
                int fd = open(binaryPath.toStringz, O_RDONLY);
                if (fd >= 0) {
                    void* base = mmap(null, cast(size_t) mapLen64, PROT_READ, MAP_PRIVATE, fd, cast(long) alignedOff);
                    if (base !is MAP_FAILED) {
                        auto slice = (cast(const(ubyte)*) base + cast(size_t) delta)[0 .. cast(size_t) pakLength];
                        if (mountAssetPak(slice, key, allowDiskFallback)) {
                            // Keep previous mapping cleanup separate: mountAssetPak calls unmount first only if we do.
                            // Store new mapping after successful mount.
                            g_mmapBase = base;
                            g_mmapLen = cast(size_t) mapLen64;
                            g_mmapFd = fd;
                            return true;
                        }
                        munmap(base, cast(size_t) mapLen64);
                    }
                    close(fd);
                }
            }
        }
    } else version (Windows) {
        HANDLE hFile = CreateFileA(binaryPath.toStringz, GENERIC_READ, FILE_SHARE_READ,
            null, OPEN_EXISTING, 0, null);
        if (hFile !is INVALID_HANDLE_VALUE) {
            HANDLE hMap = CreateFileMappingA(hFile, null, PAGE_READONLY, 0, 0, null);
            if (hMap !is null) {
                // MapViewOfFile requires offset aligned to 64 KiB allocation granularity.
                enum ulong GRAN = 65536;
                immutable ulong alignedOff = pakOffset & ~(GRAN - 1);
                immutable ulong delta = pakOffset - alignedOff;
                immutable ulong mapLen64 = delta + pakLength;
                if (mapLen64 <= size_t.max) {
                    void* view = MapViewOfFile(hMap, FILE_MAP_READ,
                        cast(uint)(alignedOff >> 32), cast(uint)(alignedOff & 0xFFFF_FFFFu),
                        cast(size_t) mapLen64);
                    if (view !is null) {
                        auto slice = (cast(const(ubyte)*) view + cast(size_t) delta)[0 .. cast(size_t) pakLength];
                        if (mountAssetPak(slice, key, allowDiskFallback)) {
                            g_mapView = view;
                            g_mapHandle = hMap;
                            g_fileHandle = hFile;
                            return true;
                        }
                        UnmapViewOfFile(view);
                    }
                }
                CloseHandle(hMap);
            }
            CloseHandle(hFile);
        }
    }

    // Portable fallback: read pak bytes into heap memory
    try {
        auto f = File(binaryPath, "rb");
        scope (exit) f.close();
        f.seek(cast(long) pakOffset, SEEK_SET);
        auto bytes = new ubyte[cast(size_t) pakLength];
        auto got = f.rawRead(bytes);
        if (got.length != bytes.length) return false;
        return mountAssetPak(bytes, key, allowDiskFallback);
    } catch (Exception) {
        return false;
    }
}

/// Mount the `GEPK` v2 asset pak appended to the currently running executable.
bool mountSelfAssetPak(ulong key, bool allowDiskFallback = false) @trusted {
    return mountAssetPakFromBinary(thisExePath(), key, allowDiskFallback);
}
