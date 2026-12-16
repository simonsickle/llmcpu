"""Archive the two reductions against all four earlier prompt comparisons."""
import json
import sys
from unittest.mock import patch

import mathrows as run

# The new driver adapts its own prefill module. Keep the historical driver
# isolated so it still validates the original marker sets on every replay.
rows = run.parent("rows",run.ROWS_PIN)
with patch.dict(sys.modules,{"rows":rows}):
    prior = run.parent("collect","f94b890062c31168a746e606aeb0d7aa44e99f11a3bbbdb215eb322ae6f2fbdc")
common = prior.common


class ReductionArchive(prior.RowsArchive):
    def __init__(self,folder,baseline):
        common.Archive.__init__(self,folder,run,"reduce102",baseline)
        self.fixed = ("mathrows.py","test_mathrows.py","collect.py","test_collect.py","README.md")

    def generate(self,info,pins,entries):
        # Archive.generate compares all score hashes, IDs and prompt work
        # with the immediately preceding study. That study replays its own
        # controls, down to the first tiled-products comparison.
        files,docs = common.Archive.generate(self,info,pins,entries)
        original = files[common.INDEX]
        index = json.loads(original)
        controls = json.loads((self.base.folder/common.INDEX).read_bytes())["captures"]
        for key,record in index["captures"].items():
            if key=="time":
                continue
            parent = controls[key]
            sha = parent["files"][self.base.names(key)[0]]["sha256"]
            run.need(record.pop("tile_sha256")==sha,"Unexpected row-bound comparison")
            record["rows_sha256"] = sha
            for k in ("mask_sha256","pack_sha256","tile_sha256"):
                record[k] = parent[k]
        revised = common.canonical(index)
        files[common.INDEX] = revised
        def receipt(data):
            return common.digest(data)+"  "+common.INDEX+"\n"
        files[common.HASHES] = rows.mask.edit(files[common.HASHES].decode(),
                                             receipt(original),receipt(revised)).encode()
        return files,docs

    def summary(self,docs):
        out = ["# AVX-512 maximum and softmax on Qwen3 0.6B","",
               "[Method](README.md) · [Native build](../build.json) · [Capture hashes](captures.json)","",
               "A and B request the same wide products, transposed keys and uniform mask shortcuts. "
               "B also requests the maximum and softmax reductions. The AVX2 control disables wide "
               "execution on both servers.","",
               "| Check | Requests per path | FP32 values per path | Product A / B | Pack A / B | Mask A / B | "
               "Maximum A / B | Softmax A / B |",
               "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for key,label in (("check","Automatic"),("avx2","AVX2 control")):
            if key not in docs:
                continue
            doc = docs[key]
            logs = [doc["launches"][arm]["events"] for arm in run.ARMS]
            markers = (run.MARK,run.PACK,run.MASK,run.MAX,run.SOFTMAX)
            counts = [" / ".join(str(log.count(m)) for log in logs) for m in markers]
            totals = doc["summary"]
            out.append(f'| [{label}]({self.names(key)[0]}) | {totals["requests_per_arm"]} | '
                       f'{totals["compared_fp32"]:,} | '+" | ".join(counts)+" |")
        out.extend(["","Feature counts record first use in each server. Each check matched the "
                    "[earlier combined prefill](../../../mask/rows/serve/summary.md) and its three preceding "
                    "comparisons at the same dispatch setting. The checks compare all score-vector digests, "
                    "prompt IDs, generated IDs, text, stop reasons and cached work.",""])
        if "time" in docs:
            _,marker,tail = super().summary(docs).decode().partition("[Timing data](")
            run.need(marker,"Missing paired timing tables")
            out.append(marker+tail)
        return "\n".join(out).encode()


study = ReductionArchive(run.HERE,prior.study)


if __name__=="__main__":
    study.main()
