"""Match the declared launcher, CPU sources and private executables without loading weights."""
import argparse
from pathlib import Path

import protocol as p


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,required=True)
    parser.add_argument("--binary",type=Path,required=True)
    parser.add_argument("--server-sha",required=True)
    parser.add_argument("--checker",type=Path)
    parser.add_argument("--checker-sha",required=True)
    parser.add_argument("--upstream",type=Path,default=p.ROOT/"build/upstream/bin/check-desktop-logits")
    args=parser.parse_args()
    server=args.binary.resolve(strict=True)
    checker=(args.checker or server.with_name("check-desktop-logits")).resolve(strict=True)
    tools=dict(server=server,checker=checker,upstream=args.upstream.resolve(strict=True))
    paths=p.manifest(args.repo.resolve(strict=True),tools)
    files={k:p.digest(v) for k,v in paths.items()}
    p.identity(files,args.server_sha)
    p.equal(files["checker"],args.checker_sha,"Candidate checker SHA")
    for exe in ("server","checker"):
        data=tools[exe].read_bytes()
        for token in (p.MARK,p.DETAIL,p.FLAG,p.s.FLAG,*p.ROW_MARKS):
            p.need(token.encode() in data,exe+" missing "+token)
        p.need(b"llmcpu_test_granite_hidden" not in data,"Production binary contains graph observer")
        if exe=="server":
            for name in ("LLMCPU_TEST_IDS","LLMCPU_TEST_SLOT_LOGITS"):
                p.need(name.encode() in data,"Server missing "+name)
    for name in sorted(files):
        print(files[name],"",name)
    print("PASS",len(files),"checked inputs")


if __name__=="__main__":
    main()
