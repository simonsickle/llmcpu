"""Exercise malformed saved reports in memory. No model, server, network or source edits."""
import json
from pathlib import Path

from validate import HERE, records, render, cross_build


class MemoryReport:
    def __init__(self,body,label):
        self.body=body
        self.name=label+".json"
        self.stem=label

    def read_bytes(self):
        return json.dumps(self.body).encode()

    def __lt__(self,other):
        return self.name<other.name


def bad(*reports):
    try:
        records("batch44",reports)
    except ValueError:
        return
    raise AssertionError("Unexpectedly accepted altered evidence")


def report(case):
    name="slot43-"+case+".json"
    return MemoryReport(json.loads((HERE/"pilot43"/"raw"/name).read_text()),"slot44-"+case)


if __name__=="__main__":
    score=report("granite")
    sample=records("batch44",[score])
    assert len(sample)==1 and "worker guard" in render("batch44",sample)
    assert cross_build(sample,sample)==(1,76,3735780)
    corrupt=report("granite")
    corrupt.body["rounds"][0]["exact"]["rows"][0]["scores_sha256"][0]="0"*64
    bad(corrupt)
    corrupt=report("granite")
    corrupt.body["rounds"][0]["native"]["different_vectors_same_input"]+=1
    bad(corrupt)
    corrupt=report("time-granite")
    corrupt.body["summary"]["exact"]["ttft_s"]+=1
    bad(corrupt)
    corrupt=report("q3")
    corrupt.body["server_sha256"]="0"*64
    bad(score,corrupt)
    corrupt=report("natural-q3")
    corrupt.body["runs"]["exact"]["rows"][0]["text_sha256"]="0"*64
    bad(corrupt)
    corrupt=report("granite-avx2")
    corrupt.body["rounds"][0]["exact"]["kernels"].append("llmcpu Q4_K AVX-512 VNNI")
    bad(corrupt)
    alternative=report("granite")
    alternative.body["server_sha256"]="0"*64
    for arm in alternative.body["rounds"][0].values():
        arm["rows"][0]["input_sha256"]="e"*64
    try:
        cross_build(sample,records("batch44",[alternative]))
    except ValueError:
        pass
    else:
        raise AssertionError("Accepted incompatible builds")
    print("Changed score, history, latency, binary, text, cross-build and ISA evidence all rejected")
