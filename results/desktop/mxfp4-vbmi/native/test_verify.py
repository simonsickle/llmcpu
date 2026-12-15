"""In-memory failures for the native archive, requiring no native binaries."""
from copy import deepcopy
import coff
import patches
import verify


def reject(fn,*args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError("Accepted corrupted native result")


def main():
    e=verify.EVIDENCE
    original=patches.ROOT/"candidate.patch"
    source=original.read_text()
    verify.recipe(source)
    for old,new in (("mov eax,0x1ffff","mov eax,0x3ffff"),("81,34,34,34","80,34,34,34"),
                    ("vpslld zmm20,zmm20,21","vpslld zmm20,zmm20,22")):
        assert old in source
        reject(verify.recipe,source.replace(old,new))
    lines=(e/"guard/vbmi.txt").read_text().splitlines()
    verify.guard("vbmi",lines)
    for marker in verify.MARKS:
        copy=lines.copy()
        copy.remove(marker)
        reject(verify.guard,"vbmi",copy)
    for key in ("cases=768","stock=17280","prior=19200","declines=128","exponents=256"):
        reject(verify.guard,"vbmi",lines[:-1]+[lines[-1].replace(key,key.split("=")[0]+"=0")])
    for control in verify.CASES[:-1]:
        old=(e/("guard/"+control+".txt")).read_text().splitlines()
        verify.guard(control,old)
        reject(verify.guard,control,[*verify.MARKS,*old])
        reject(verify.guard,control,lines)
    for name in ("haswell-mx","haswell-mx2"):
        old=(e/(name+".txt")).read_text().splitlines()
        verify.guard("novnni",old)
        reject(verify.guard,"novnni",old+[verify.MARKS[0]])
        reject(verify.guard,"novnni",[old[-1].replace("declines=48","declines=8")])
    reject(verify.extra,(e/"haswell-mx2.txt").read_text())
    adapters=verify.load(e/"adapters.json")
    bridge=(e/"win64.txt").read_text().splitlines()
    verify.bridge(bridge,adapters)
    reject(verify.bridge,bridge[1:],adapters)
    reject(verify.bridge,bridge+[verify.MARKS[0]],adapters)
    for part in (verify.DIRECT,"Entered 273 of 479 Win64 assembly wrappers",*verify.MARKS):
        bad=bridge.copy()
        bad.remove(part)
        reject(verify.bridge,bad,adapters)
    for target in coff.TARGETS:
        bad=deepcopy(adapters)
        bad["targets"][target]["index"]=0
        reject(verify.bridge,bridge,bad)
    original=verify.load(e/"coff.json")
    coff.validate(original)
    for name in coff.TARGETS:
        for field in ("epilogue","prologue","unwind","pdata"):
            bad=deepcopy(original)
            row=bad[coff.WIDE]["targets"][name]
            row[field]="ff"+row[field][2:]
            reject(coff.validate,bad)
    bad=deepcopy(original)
    row=bad[coff.WIDE]["targets"][coff.TARGETS[1]]
    info=bytearray.fromhex(row["unwind"])
    info[5]^=16
    row["unwind"]=info.hex()
    reject(coff.validate,bad)
    bad=deepcopy(original)
    bad[coff.BASE]["targets"]=bad[coff.WIDE]["targets"]
    reject(coff.validate,bad)
    failed=(e/"cross.txt").read_text().replace("dispatch.cpp 0","dispatch.cpp 1").splitlines()
    reject(verify.cross,failed)
    print("Negative controls passed for code permutations, guarded dots, dispatch, Haswell, bridge and COFF.")


if __name__=="__main__":
    main()
