#!/usr/bin/env python3
"""Read cameras and verified opening geometry from the Americas v1.0.2.1 process."""

from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import sys
import time
from typing import Any

# Verified ground-truth fingerprints from boxpcxs/cache/p0-scene-20261206/dorm09-opening-geometry.json
ROOMSHELL_14_TRUTH: dict[str, Any] = {
    "name": "tw2_01_prn1b_roomshell_14",
    "archetype_hash": 0x675A8530,
    "room_bounds": (
        (-2756.800537109375, -2920.1047353744507, 11.351499693300866),
        (-2749.461675643921, -2914.407475590706, 14.007259607315063),
    ),
    "geometries": {
        "geom2_main_wall": {
            "target_meshlets": [0, 1],
            "vb_byte_length": 21836,
            "vb_quantization_header_hex": "00806bbf00a003c000d0acbf0200000002d8ea340150b634aaf82938",
            "vb_sha256": "169f1e6382ab9f1384cfa14797ed02879b1198333cb01428062e7b0916ac4fa9",
            "meshlet_header_dwords": [0x80000007, 0x00000319, 0x00000291],
            "meshlet_encoded_byte_length": 4610,
            "meshlet_encoded_sha256": "b4dce507ddc00474cd8fcc8a58988675294d75252d6b08b178c51f197ff37780",
            "meshlet_descriptor_first_dwords": [
                0x450E3FE2, 0x44083FFD, 0x442D3FDC, 0x3EA23FD5,
                0x44D5317F, 0x38453FD4, 0x3BD01AA7,
            ],
        },
        "geom1_floor": {
            "target_meshlets": [0, 1, 3, 4],
            "vb_byte_length": 13556,
            "vb_quantization_header_hex": "00806bbf00a003c000d0acbf0200000002d8ea340150b634aaf82938",
            "vb_sha256": "d8a5ca0dfb3650fc5ec130d1de8da1c908ab02755d35a1f68b8e09527459f910",
            "meshlet_header_dwords": [0x80000006, 0x0000028D, 0x000001CE],
            "meshlet_encoded_byte_length": 3644,
            "meshlet_encoded_sha256": "69ccab1e591a22901c1ea0d69c7bfb888521e2c9496b6afd94144dbd976c6c0b",
            "meshlet_descriptor_first_dwords": [
                0x41473FD7, 0x42763FD7, 0x440A3FDB, 0x40BA3FD5,
                0x44843FDF, 0x39F5060B,
            ],
        },
    },
}

VERIFIED_PE_TIMESTAMP = 0x6AF783D4
VERIFIED_PE_SIZE_OF_IMAGE = 0x0B06D000
CAMERA_SELECTORS_RVA = 0xA210D10
CAMERA_RECORDS_RVA = 0xA94BBB0


class MEMORY_BASIC_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BaseAddress", ctypes.c_void_p),
        ("AllocationBase", ctypes.c_void_p),
        ("AllocationProtect", wintypes.DWORD),
        ("PartitionId", wintypes.WORD),
        ("RegionSize", ctypes.c_size_t),
        ("State", wintypes.DWORD),
        ("Protect", wintypes.DWORD),
        ("Type", wintypes.DWORD),
    ]


MEM_COMMIT = 0x1000
MEM_PRIVATE = 0x20000
MEM_MAPPED = 0x40000
PAGE_GUARD = 0x100
PAGE_NOACCESS = 0x01
PROCESS_VM_READ = 0x0010
PROCESS_QUERY_INFORMATION = 0x0400
STILL_ACTIVE = 259


def _open_kernel32() -> ctypes.WinDLL:
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL
    k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    k32.GetExitCodeProcess.restype = wintypes.BOOL
    k32.VirtualQueryEx.argtypes = [
        wintypes.HANDLE,
        ctypes.c_void_p,
        ctypes.POINTER(MEMORY_BASIC_INFORMATION),
        ctypes.c_size_t,
    ]
    k32.VirtualQueryEx.restype = ctypes.c_size_t
    k32.ReadProcessMemory.argtypes = [
        wintypes.HANDLE,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    k32.ReadProcessMemory.restype = wintypes.BOOL
    return k32


def _process_alive(k32: ctypes.WinDLL, handle: int) -> bool:
    code = wintypes.DWORD(0)
    if not k32.GetExitCodeProcess(handle, ctypes.byref(code)):
        return False
    return code.value == STILL_ACTIVE


def _rpm(k32: ctypes.WinDLL, handle: int, addr: int, size: int) -> bytes | None:
    buf = ctypes.create_string_buffer(size)
    got = ctypes.c_size_t()
    ok = k32.ReadProcessMemory(handle, ctypes.c_void_p(addr), buf, size, ctypes.byref(got))
    if not ok or got.value != size:
        return None
    return buf.raw


def _try_read_pid_and_base(run_dir: Path | None, pid: int | None, base: int | None) -> tuple[int | None, int | None]:
    if pid is None and run_dir is not None:
        proc_log = run_dir / "process_memory_timeline.jsonl"
        if proc_log.exists():
            for line in proc_log.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                    if "pid" in row and int(row["pid"]) > 0:
                        pid = int(row["pid"])
                        break
                except (ValueError, TypeError, KeyError):
                    continue
        if pid is None:
            for fname in ("launcher_stdout.txt", "telemetry.txt", "report.txt"):
                p = run_dir / fname
                if not p.exists():
                    continue
                txt = p.read_text(encoding="utf-8", errors="ignore")
                m = re.search(r"\bpid=(\d+)\b", txt, re.I)
                if m and int(m.group(1)) > 0:
                    pid = int(m.group(1))
                    break
    if base is None and run_dir is not None:
        launcher = run_dir / "launcher_stdout.txt"
        if launcher.exists():
            m = re.search(
                r"^HOST_TITLE_ENTRY base=(?:0x)?([0-9a-f]+)\b",
                launcher.read_text(encoding="utf-8", errors="ignore"),
                re.I | re.M,
            )
            if m:
                base = int(m.group(1), 16)
    return pid, base


def _discover_pid_and_base(
    run_dir: Path | None,
    pid: int | None,
    base: int | None,
    wait_pid_seconds: float = 180.0,
) -> tuple[int, int | None]:
    deadline = time.monotonic() + max(0.0, wait_pid_seconds)
    while True:
        cur_pid, cur_base = _try_read_pid_and_base(run_dir, pid, base)
        if cur_pid is not None:
            return cur_pid, cur_base
        if time.monotonic() >= deadline:
            break
        time.sleep(0.5)
    raise SystemExit(
        f"Unable to determine target PID after waiting {wait_pid_seconds:.1f}s; "
        "pass --pid or --run with process_memory_timeline.jsonl"
    )


def _matches_title_build(k32: ctypes.WinDLL, handle: int, title_base: int) -> bool:
    hdr = _rpm(k32, handle, title_base, 4096)
    if not hdr or hdr[:2] != b"MZ":
        return False
    pe = struct.unpack_from("<I", hdr, 0x3C)[0]
    if pe + 84 > len(hdr) or hdr[pe:pe + 4] != b"PE\0\0":
        return False
    timestamp = struct.unpack_from("<I", hdr, pe + 8)[0]
    image_size = struct.unpack_from("<I", hdr, pe + 24 + 56)[0]
    return timestamp == VERIFIED_PE_TIMESTAMP and image_size == VERIFIED_PE_SIZE_OF_IMAGE


def _read_live_cameras(k32: ctypes.WinDLL, handle: int, title_base: int) -> list[dict[str, Any]]:
    # Callers verify the image identity before passing its base to the camera reader.
    sel = _rpm(k32, handle, title_base + CAMERA_SELECTORS_RVA, 8)
    recs = _rpm(k32, handle, title_base + CAMERA_RECORDS_RVA, 16 * 0x730)
    if not sel or not recs or _rpm(k32, handle, title_base + CAMERA_SELECTORS_RVA, 8) != sel:
        return []
    out: list[dict[str, Any]] = []
    # Thread-local selection is unavailable to this reader. Preserve both candidates.
    for idx in sorted(set(struct.unpack_from("<2i", sel))):
        if not 0 <= idx < 16:
            continue
        mat = list(struct.unpack_from("<16f", recs, idx * 0x730 + 0xC0))
        persp = list(struct.unpack_from("<4f", recs, idx * 0x730 + 0x6D0))
        if all(math.isfinite(x) for x in mat + persp):
            out.append({"index": idx, "matrix": mat, "perspective": persp})
    return out


def _is_near_dorm09_room11(pos: list[float] | tuple[float, float, float], pad: float = 4.0) -> bool:
    lo, hi = ROOMSHELL_14_TRUTH["room_bounds"]
    return (
        lo[0] - pad <= pos[0] <= hi[0] + pad
        and lo[1] - pad <= pos[1] <= hi[1] + pad
        and lo[2] - pad <= pos[2] <= hi[2] + pad
    )


def _scan_process_for_roomshell_14(k32: ctypes.WinDLL, handle: int) -> dict[str, Any]:
    """Scan readable committed process regions for exact roomshell_14 G1 & G2 VB + meshlet buffers."""
    needles: dict[str, bytes] = {}
    for gname, ginfo in ROOMSHELL_14_TRUTH["geometries"].items():
        needles[f"{gname}_meshlet"] = struct.pack("<3I", *ginfo["meshlet_header_dwords"])
    vb_quant = bytes.fromhex(ROOMSHELL_14_TRUTH["geometries"]["geom2_main_wall"]["vb_quantization_header_hex"])

    found: dict[str, list[dict[str, Any]]] = {
        "geom2_main_wall_meshlet": [],
        "geom2_main_wall_vb": [],
        "geom1_floor_meshlet": [],
        "geom1_floor_vb": [],
    }
    regions_scanned = 0
    bytes_scanned = 0
    chunk_size = 4 * 1024 * 1024
    overlap = 32768
    addr = 0x10000
    max_addr = 0x7FFFFFFFFFFF
    mbi = MEMORY_BASIC_INFORMATION()
    mbi_size = ctypes.sizeof(mbi)

    while addr < max_addr:
        res = k32.VirtualQueryEx(handle, ctypes.c_void_p(addr), ctypes.byref(mbi), mbi_size)
        if res == 0:
            break
        rbase = int(mbi.BaseAddress or 0)
        rsize = int(mbi.RegionSize)
        next_addr = rbase + rsize
        if next_addr <= addr:
            break
        addr = next_addr

        if mbi.State != MEM_COMMIT:
            continue
        if mbi.Type not in (MEM_MAPPED, MEM_PRIVATE):
            continue
        prot = mbi.Protect
        if (prot & PAGE_GUARD) or (prot & PAGE_NOACCESS) or (prot & 0xFF) == 0:
            continue
        # Only scan readable pages (R, RW, RX, RWX, WC)
        if (prot & 0xFF) not in (0x02, 0x04, 0x08, 0x20, 0x40, 0x80):
            continue

        regions_scanned += 1
        off = 0
        while off < rsize:
            take = min(chunk_size, rsize - off)
            data = _rpm(k32, handle, rbase + off, take)
            if data is None:
                off += take
                continue
            bytes_scanned += len(data)
            base_va = rbase + off

            # Search meshlet headers first (12-byte unique signatures)
            for gname, ginfo in ROOMSHELL_14_TRUTH["geometries"].items():
                sig = needles[f"{gname}_meshlet"]
                pos = 0
                while True:
                    idx = data.find(sig, pos)
                    if idx < 0:
                        break
                    pos = idx + 4
                    cand_va = base_va + idx
                    ml_len = ginfo["meshlet_encoded_byte_length"]
                    blob = data[idx : idx + ml_len] if idx + ml_len <= len(data) else _rpm(k32, handle, cand_va, ml_len)
                    if not blob or len(blob) != ml_len:
                        continue
                    sha = hashlib.sha256(blob).hexdigest()
                    if sha == ginfo["meshlet_encoded_sha256"]:
                        # Verify descriptor first dwords for target meshlets
                        desc_checks = {}
                        for mi in ginfo["target_meshlets"]:
                            exp_dw = ginfo["meshlet_descriptor_first_dwords"][mi]
                            exp_bytes = struct.pack("<I", exp_dw)
                            desc_checks[str(mi)] = {
                                "expected_first_dword": f"0x{exp_dw:08x}",
                                "present_in_buffer": exp_bytes in blob,
                            }
                        found[f"{gname}_meshlet"].append({
                            "va": f"0x{cand_va:x}",
                            "va_int": cand_va,
                            "bytes": ml_len,
                            "sha256": sha,
                            "mem_type": "MEM_MAPPED" if mbi.Type == MEM_MAPPED else "MEM_PRIVATE",
                            "protect": f"0x{prot:x}",
                            "target_meshlets_verified": desc_checks,
                        })

            # Search shared VB quantization header -> verify exact G2 / G1 VB SHA-256
            pos = 0
            while True:
                idx = data.find(vb_quant, pos)
                if idx < 0:
                    break
                pos = idx + 4
                # Quantization header is inside the VB stream; check candidate starts around idx
                # In RAGE quantized VB, quantization header sits at byte offset 96 (0x60)
                # (confirmed in ms_G1_Depth/ms_G2_Depth RawBufferLoad offsets 96..123); check common offsets too.
                for back in (96, 0, 4, 8, 12, 16, 20, 24, 32, 48, 64, 80, 112, 128):
                    if idx < back:
                        continue
                    cand_va = base_va + idx - back
                    for gname, ginfo in ROOMSHELL_14_TRUTH["geometries"].items():
                        vlen = ginfo["vb_byte_length"]
                        s0 = idx - back
                        blob = data[s0 : s0 + vlen] if s0 + vlen <= len(data) else _rpm(k32, handle, cand_va, vlen)
                        if not blob or len(blob) != vlen:
                            continue
                        sha = hashlib.sha256(blob).hexdigest()
                        if sha == ginfo["vb_sha256"]:
                            entry = {
                                "va": f"0x{cand_va:x}",
                                "va_int": cand_va,
                                "bytes": vlen,
                                "sha256": sha,
                                "quant_header_offset": back,
                                "mem_type": "MEM_MAPPED" if mbi.Type == MEM_MAPPED else "MEM_PRIVATE",
                                "protect": f"0x{prot:x}",
                            }
                            if not any(e["va_int"] == cand_va for e in found[f"{gname}_vb"]):
                                found[f"{gname}_vb"].append(entry)

            if off + take >= rsize:
                break
            off += max(chunk_size - overlap, 4096)

    # Look for 64-bit references to discovered addresses in private heaps.
    target_vas = {
        e["va_int"]: k
        for k, lst in found.items()
        for e in lst
    }
    ptr_refs: dict[str, list[str]] = {k: [] for k in found}
    if target_vas:
        packed_targets = {struct.pack("<Q", va): (va, label) for va, label in target_vas.items()}
        addr = 0x10000
        while addr < max_addr:
            res = k32.VirtualQueryEx(handle, ctypes.c_void_p(addr), ctypes.byref(mbi), mbi_size)
            if res == 0:
                break
            rbase = int(mbi.BaseAddress or 0)
            rsize = int(mbi.RegionSize)
            next_addr = rbase + rsize
            if next_addr <= addr:
                break
            addr = next_addr
            if mbi.State != MEM_COMMIT or mbi.Type != MEM_PRIVATE:
                continue
            prot = mbi.Protect
            if (prot & PAGE_GUARD) or (prot & PAGE_NOACCESS) or (prot & 0xFF) not in (0x02, 0x04, 0x08):
                continue
            off = 0
            while off < rsize:
                take = min(chunk_size, rsize - off)
                data = _rpm(k32, handle, rbase + off, take)
                if data:
                    for needle, (va, label) in packed_targets.items():
                        p = 0
                        while len(ptr_refs[label]) < 16:
                            idx = data.find(needle, p)
                            if idx < 0:
                                break
                            p = idx + 8
                            ptr_refs[label].append(f"0x{rbase + off + idx:x}")
                off += take

    return {
        "utc": datetime.now(timezone.utc).isoformat(),
        "regions_scanned": regions_scanned,
        "bytes_scanned": bytes_scanned,
        "matches": found,
        "pointer_references_private_heap": ptr_refs,
    }


def _write_json_atomic(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def cmd_live_scan(args: argparse.Namespace) -> int:
    run_dir = Path(args.run) if args.run else None
    wait_s = getattr(args, "wait_pid_seconds", 180.0)
    pid, base = _discover_pid_and_base(
        run_dir, args.pid, int(args.base, 0) if args.base else None, wait_pid_seconds=wait_s
    )
    k32 = _open_kernel32()
    handle = k32.OpenProcess(PROCESS_VM_READ | PROCESS_QUERY_INFORMATION, False, pid)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    out_path = Path(args.out) if args.out else ((run_dir / "live_roomshell_14.json") if run_dir else Path("live_roomshell_14.json"))
    cam_out_path = (run_dir / "live_roomshell_cameras.jsonl") if run_dir else out_path.with_name("live_roomshell_cameras.jsonl")
    try:
        deadline = time.monotonic() + args.duration
        verified_base = None
        result: dict[str, Any] = {
            "target": ROOMSHELL_14_TRUTH["name"],
            "archetype": f"0x{ROOMSHELL_14_TRUTH['archetype_hash']:08x}",
            "pid": pid,
            "title_base": f"0x{base:x}" if base is not None else None,
            "samples": [],
        }
        while True:
            if not _process_alive(k32, handle):
                print(f"[live-scan] target pid={pid} exited; finalizing {len(result['samples'])} samples", flush=True)
                break
            if base is None and run_dir is not None:
                _, discovered_base = _try_read_pid_and_base(run_dir, pid, None)
                if discovered_base is not None:
                    base = discovered_base
                    result["title_base"] = f"0x{base:x}"
            if base is not None and verified_base is None and _matches_title_build(k32, handle, base):
                verified_base = base
            cams = _read_live_cameras(k32, handle, verified_base) if verified_base is not None else []
            in_room = any(_is_near_dorm09_room11(v["matrix"][12:15]) for v in cams)
            scan = _scan_process_for_roomshell_14(k32, handle)
            scan["cameras"] = cams
            scan["camera_near_dorm09_room11"] = in_room
            result["samples"].append(scan)
            _write_json_atomic(out_path, result)
            if cams:
                with cam_out_path.open("a", encoding="utf-8") as cf:
                    cf.write(json.dumps({"utc": scan["utc"], "pid": pid, "views": cams}) + "\n")
            have_all = all(len(scan["matches"][k]) > 0 for k in scan["matches"])
            min_samples = 1 if args.once else max(1, getattr(args, "min_samples", 3))
            print(
                f"[live-scan] sample={len(result['samples'])}/{min_samples} pid={pid} base={result['title_base']} utc={scan['utc']} in_room11={in_room} "
                + " ".join(f"{k}={len(v)}" for k, v in scan["matches"].items()),
                flush=True,
            )
            if args.once or (len(result["samples"]) >= min_samples and have_all and (in_room or not args.wait_room)) or time.monotonic() >= deadline:
                break
            time.sleep(args.interval)
        _write_json_atomic(out_path, result)
        print(f"Wrote {out_path}", flush=True)
        return 0
    finally:
        k32.CloseHandle(handle)



def cmd_cameras(args: argparse.Namespace) -> int:
    run_dir = args.run.resolve()
    pid, title_base = _discover_pid_and_base(run_dir, None, None, wait_pid_seconds=0.0)
    if title_base is None:
        raise SystemExit("Missing mapped title address in launcher_stdout.txt")
    k32 = _open_kernel32()
    handle = k32.OpenProcess(PROCESS_VM_READ | PROCESS_QUERY_INFORMATION, False, pid)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        if not _matches_title_build(k32, handle, title_base):
            raise SystemExit("Camera offsets require the verified Scarlett title build")
        deadline = time.monotonic() + args.duration
        with (run_dir / "opening-cameras.jsonl").open("x", encoding="utf-8", buffering=1) as output:
            while (time.monotonic() < deadline and _process_alive(k32, handle)
                   and not (run_dir / "playtest_report.json").exists()):
                views = _read_live_cameras(k32, handle, title_base)
                if views:
                    output.write(json.dumps({"utc": datetime.now(timezone.utc).isoformat(), "views": views}) + "\n")
                time.sleep(0.25)
    finally:
        k32.CloseHandle(handle)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)

    live = commands.add_parser("live-scan", help="Find verified roomshell_14 geometry and sample cameras")
    live.add_argument("--run", help="Playtest run directory")
    live.add_argument("--pid", type=int, help="Explicit title process PID")
    live.add_argument("--base", help="Explicit title image base hex address")
    live.add_argument("--duration", type=float, default=120.0)
    live.add_argument("--interval", type=float, default=2.0)
    live.add_argument("--wait-pid-seconds", type=float, default=180.0)
    live.add_argument("--once", action="store_true")
    live.add_argument("--min-samples", type=int, default=3)
    live.add_argument("--wait-room", action="store_true", help="Keep polling until camera enters Dorm09 room 11")
    live.add_argument("--out", help="Output JSON path, defaults to live_roomshell_14.json in the run directory")
    live.set_defaults(handler=cmd_live_scan)

    cameras = commands.add_parser("cameras", help="Write opening-cameras.jsonl without scanning geometry")
    cameras.add_argument("--run", type=Path, required=True, help="Playtest run directory")
    cameras.add_argument("--duration", type=float, default=120.0)
    cameras.set_defaults(handler=cmd_cameras)

    args = parser.parse_args()
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
