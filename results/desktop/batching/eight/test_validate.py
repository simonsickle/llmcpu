"""Check that changes to retained evidence fail validation, entirely in memory."""
from copy import deepcopy

from protocol import paired, validate
from validate import RAW, safe, source_files, inspect


def reject(check):
    try:
        check()
    except ValueError:
        return
    raise AssertionError("Altered evidence unexpectedly passed")


def main():
    binaries=source_files()
    records,links=inspect(sorted(RAW.glob("slots8-*.json")),binaries["llama-server"])
    bad_fields=("api_key","path","tokens","prompt")
    for _,doc in records.values():
        for key in bad_fields:
            altered=deepcopy(doc)
            altered["rounds"][0]["pool8"]["rows"][0][key]="omitted"
            reject(lambda:safe(altered))
        for arm in ("cap4","exact","pool8"):
            altered=deepcopy(doc)
            trial=altered["rounds"][0][arm]
            trial["eight_graph"]=not trial["eight_graph"]
            if doc["logit_audit"] or arm!="pool8":
                reject(lambda:validate(altered))
        if doc["logit_audit"]:
            changed=deepcopy(doc)
            changed["rounds"][0]["pool8"]["rows"][0]["scores_sha256"][0]="0"*64
            reject(lambda:validate(changed))
            changed=deepcopy(doc)
            changed["rounds"][0]["cap4"]["widths"]["8"]=1
            reject(lambda:validate(changed))
        else:
            changed=deepcopy(doc)
            changed["rounds"][0]["pool8"]["ids_s"]+=1
            reject(lambda:validate(changed))
            changed=deepcopy(doc)
            changed["summary"]["pool8"]["vs_exact"]["paired_median"]+=1
            reject(lambda:validate(changed))
    for name,proof in links.items():
        wrong=deepcopy(records[name][1])
        wrong["server_sha256"]="0"*64
        reject(lambda:paired(records[proof][1],wrong))
    print("Rejected unexpected fields and altered width, score and paired evidence")


if __name__=="__main__":
    main()
