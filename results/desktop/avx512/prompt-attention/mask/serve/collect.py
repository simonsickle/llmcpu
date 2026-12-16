"""Validate the attention mask captures against both earlier prefill experiments."""
import gzip
import json
import sys
from unittest.mock import patch

import mask

# Reload the original pack driver separately so its controls stay unchanged.
with patch.dict(sys.modules,{"pack":mask.parent("pack",mask.PACK_PIN)}):
    previous = mask.parent("collect","d6ea9d52ae5294d50828238b354d8421716db97789a557bf66b6852487c1bfc6")
common = previous.shared


class MaskArchive(common.Archive):
    def __init__(self,folder,baseline):
        super().__init__(folder,mask,"mask98",baseline)
        self.fixed = ("mask.py","test_mask.py","collect.py","test_collect.py","README.md")

    def generate(self,info,pins,entries):
        # The shared collector replays both previous archives recursively.
        # Bind their original uncompressed score JSON digests separately.
        files,docs = super().generate(info,pins,entries)
        raw = files[common.INDEX]
        index = json.loads(raw)
        for key,record in index["captures"].items():
            if key=="time":
                continue
            packed = record.pop("tile_sha256")
            for name,study in (("pack",self.base),("tile",self.base.base)):
                path = study.names(key)[0]
                data = gzip.decompress((study.folder/path).read_bytes())
                prior = json.loads((study.folder/common.INDEX).read_bytes())["captures"][key]
                sha = common.digest(data)
                mask.need(sha==prior["files"][path]["sha256"],"Changed "+name+" proof")
                common.compare(json.loads(data),docs[key])
                record[name+"_sha256"] = sha
            mask.need(record["pack_sha256"]==packed,"Different pack comparison")
        revised = common.canonical(index)
        files[common.INDEX] = revised
        def line(data):
            return common.digest(data)+"  "+common.INDEX+"\n"
        files[common.HASHES] = mask.edit(files[common.HASHES].decode(),line(raw),line(revised)).encode()
        return files,docs

    def summary(self,docs):
        out = ["# AVX-512 masks on Qwen3 0.6B","",
               "[Method](README.md) · [Native build](../build.json) · [Capture hashes](captures.json)","",
               "Both servers request AVX-512 attention products and key packing. Only B requests the additional "
               "mask path. The AVX2 control disables wide execution on both servers.","",
               "| Check | Requests per path | FP32 values per path | Tile markers A / B | Pack markers A / B | Mask markers A / B |",
               "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for key,label in (("check","Automatic"),("avx2","AVX2 control")):
            if key not in docs:
                continue
            doc = docs[key]
            logs = [doc["launches"][arm]["events"] for arm in mask.ARMS]
            markers = [" / ".join(str(log.count(m)) for log in logs) for m in (mask.MARK,mask.PACK,mask.MASK)]
            totals = doc["summary"]
            out.append(f'| [{label}]({self.names(key)[0]}) | {totals["requests_per_arm"]} | '
                       f'{totals["compared_fp32"]:,} | '+" | ".join(markers)+" |")
        out.extend(["","Each marker reports first use in a process. Every check matched the earlier "
                    "[tiled products](../../serve/summary.md) and [key packing](../../pack/serve/summary.md) runs "
                    "at the same dispatch setting. The checks compare all score-vector digests, prompt IDs, "
                    "generated IDs, text, stop reasons and cached work.",""])
        if "time" in docs:
            _,marker,tail = super().summary(docs).decode().partition("[Timing data](")
            mask.need(marker,"Missing timing table")
            out.append(marker+tail)
        return "\n".join(out).encode()


study = MaskArchive(mask.HERE,previous.study)


if __name__=="__main__":
    study.main()
