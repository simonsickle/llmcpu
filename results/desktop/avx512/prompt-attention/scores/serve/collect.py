"""Archive score scaling after replaying the five preceding prompt comparisons."""
import json
import sys
from unittest.mock import patch

import scores as run

# Only this copy of the older controller retains the original launch and trace settings.
previous = run.load(run.PRIOR/"mathrows.py",run.MATH_PIN)
with patch.dict(sys.modules,{"mathrows":previous}):
    prior = run.load(run.PRIOR/"collect.py","9639b007c12aa946fe8bda3d4d20d03d62f76fb88b72069c0197c393c6fb5f9d")
common = run.common


class ScoreArchive(prior.ReductionArchive):
    def __init__(self,folder):
        common.Archive.__init__(self,folder,run,"score107",prior.study)
        self.fixed = ("scores.py","test_scores.py","collect.py","test_collect.py","README.md")

    def generate(self,info,pins,entries):
        # The shared archive compares against the immediately preceding
        # experiment. Preserve both that digest and all earlier identities.
        files,docs = common.Archive.generate(self,info,pins,entries)
        raw = files[common.INDEX]
        index = json.loads(raw)
        controls = json.loads((self.base.folder/common.INDEX).read_bytes())["captures"]
        for key,record in index["captures"].items():
            if key=="time":
                continue
            control = controls[key]
            digest = control["files"][self.base.names(key)[0]]["sha256"]
            run.need(record.pop("tile_sha256")==digest,"Changed reduction comparison")
            record["reductions_sha256"] = digest
            for tag in ("tile","pack","mask","rows"):
                record[tag+"_sha256"] = control[tag+"_sha256"]
        updated = common.canonical(index)
        files[common.INDEX] = updated
        def line(body):
            return common.digest(body)+"  "+common.INDEX+"\n"
        files[common.HASHES] = run.base.edit(files[common.HASHES].decode(),line(raw),line(updated)).encode()
        return files,docs

    def summary(self,docs):
        lines = ["# Scaling AVX-512 attention scores on Qwen3 0.6B","",
                 "[Method](README.md) · [Native build](../build.json) · [Capture hashes](captures.json)","",
                 "Both processes request the same wide products, key transpose, mask handling, maximum and softmax. "
                 "B also requests scaling and zero-mask addition in registers on fully visible tiles. "
                 "The AVX2 control disables AVX-512 and VNNI for both processes.","",
                 "| Check | Requests per path | FP32 scores per path | Product A / B | Pack A / B | Mask A / B | "
                 "Maximum A / B | Softmax A / B | Fused scores A / B |",
                 "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for key,label in (("check","Automatic"),("avx2","AVX2 control")):
            if key not in docs:
                continue
            doc = docs[key]
            logs = [doc["launches"][arm]["events"] for arm in run.ARMS]
            marks = (run.MARK,run.PACK,run.MASK,run.MAX,run.SOFTMAX,run.SCORES)
            columns = [" / ".join(str(log.count(m)) for log in logs) for m in marks]
            totals = doc["summary"]
            lines.append(f'| [{label}]({self.names(key)[0]}) | {totals["requests_per_arm"]} | '
                         f'{totals["compared_fp32"]:,} | '+" | ".join(columns)+" |")
        lines.extend(["","Each marker counts first use per process. All score digests, prompt IDs, generated IDs, "
                      "text, stop conditions and prompt work matched the [reduction comparison]"
                      "(../../reductions/both/serve/summary.md) and its four predecessors at the same CPU setting.",""])
        if "time" in docs:
            _,marker,tables = super().summary(docs).decode().partition("[Timing data](")
            run.need(marker,"Missing paired timings")
            lines.append(marker+tables)
        return "\n".join(lines).encode()


study = ScoreArchive(run.HERE)


if __name__=="__main__":
    study.main()
