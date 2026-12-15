"""Small offline negative controls. No build, model or network access."""
from copy import deepcopy
import abi
import verify


def reject(fn,*args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError("Accepted invalid evidence")


def main():
    directory=verify.HERE/"evidence"
    saved=verify.load(directory/"record.json")
    verify.recorded(saved)
    bad=deepcopy(saved)
    bad["probes"]["v1"]["accepted"]=True
    reject(verify.recorded,bad)
    bad=deepcopy(saved)
    bad["probes"]["v2"]["include_sha256"]=saved["probes"]["v1"]["include_sha256"]
    reject(verify.recorded,bad)
    bad=deepcopy(saved)
    bad["call_sites"]["integrated_linux"]["locations"]=saved["call_sites"]["standalone_linux"]["locations"]
    reject(verify.recorded,bad)
    bad=deepcopy(saved)
    bad["linux"]["linux"][".text"]["sha256"]="0"*64
    reject(verify.recorded,bad)
    first=(directory/"v1-positive.txt").read_text()
    second=(directory/"v2-positive.txt").read_text()
    reject(abi.validate_probe,"v2",abi.FAIL,first,abi.NAMES)
    reject(abi.validate_probe,"v1",abi.FAIL,second,abi.NAMES[:1])
    reject(abi.validate_probe,"v2","",second,abi.NAMES)
    reject(abi.validate_probe,"v2",abi.FAIL,second.replace("309760","309759"),abi.NAMES)
    reject(abi.validate_probe,"v2",abi.FAIL,second,abi.NAMES[:1])
    for key,index in (("xdata",5),("xdata",46),("xdata",52+44),("xdata",104+51),("pdata",0)):
        bad=deepcopy(saved["coff"])
        data=bytearray.fromhex(bad[key])
        data[index]^=1
        bad[key]=data.hex()
        bad["sections"]["."+key]["sha256"]=abi.digest(data)
        reject(abi.validate_coff,bad)
    for field in ("references","pdata_relocations"):
        bad=deepcopy(saved["coff"])
        bad[field][0][2]=0
        reject(abi.validate_coff,bad)
    fresh=directory/"replay.json"
    if fresh.exists():
        report=verify.load(fresh)
        verify.replay(saved,report)
        for key in ("gcc","coff"):
            bad=deepcopy(report)
            bad["probes"]["v2"][key]["positive"]=first
            reject(verify.replay,saved,bad)
        bad=deepcopy(report)
        bad["probes"]["v2"]["linked_image_sha256"]="0"*64
        reject(verify.replay,saved,bad)
    print("Rejection, dispatcher, caller, score, Linux object and unwind controls passed.")


if __name__=="__main__":
    main()
