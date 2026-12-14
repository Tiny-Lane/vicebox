"""Correlate an Americas 1.0.2.1 compute bind fault within one Runner report."""

import argparse
from collections import Counter
from pathlib import Path
import re


def summarize(report: str) -> list[str]:
    # These two inlined bind sites read the cached blocks of the object
    # stored at R13+0x120. Other faults do not identify a PSO by this rule.
    if report.count("CREATE_PROCESS_DEBUG_EVENT pid=") != 1:
        raise ValueError("Expected a single Runner process report")
    before, _, fault = report.partition("EXCEPTION_DEBUG_EVENT SecondChance")
    records = [line for line in before.splitlines() if "Scarlett compute pipeline 0x1F0 " in line]
    events = "\n".join(records)
    totals = Counter(re.findall(r" -> (0x\w+)", events))
    reasons = Counter(re.findall(r"\breject=([\w-]+)", events))
    result = [f"compute={len(records)} results={dict(totals)} stages={dict(reasons)}"]
    if not fault:
        return result
    header = fault.splitlines()[0]
    site = re.search(r"game_scarlett_master\.exe(?:\.boxpcxs-host\.tmp)?\+0x(248C30D|248C700)\b",
                     header, re.I)
    regs = dict(re.findall(r"\b(RDX|R13)=0x([0-9a-fA-F]+)", fault.partition("RIP bytes:")[0]))
    if (not site or len(regs) != 2 or int(regs["RDX"], 16) != 0
            or "ExceptionInformation=[0x0, 0x10]" not in header):
        return result + ["No recognized null compute bind at the fault site."]
    slot = int(regs["R13"], 16) + 0x120
    destination = re.compile(fr"\bout={slot:016X}\b", re.I)
    matches = [line for line in records if destination.search(line)]
    result.append(f"site=0x{site[1]} slot=0x{slot:X} matching_creations={len(matches)}")
    # A reused output address alone cannot identify a unique failing shader.
    if len(matches) == 1 and re.search(r"\bpso=0+\b", matches[0]):
        result.append(matches[0])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    print(*summarize(args.report.read_text(encoding="utf-8", errors="replace")), sep="\n")
