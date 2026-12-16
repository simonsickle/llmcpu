"""Archive the combined comparison after replaying the tile, packing and mask checks."""
import json
import sys
from unittest.mock import patch

import rows

with patch.dict(sys.modules,{"mask":rows.mask}):
    prior = rows.parent("collect","b88d7ae0695f064aad740d35ade9c0f8bf230ec29bd5e55aeeb0e01813f29757")
common = prior.common


def workload(doc):
    """Sum the elapsed intervals for each path, excluding the warm-up pairs."""
    data = {}
    for arm in rows.ARMS:
        measured = [r for r in doc["rows"] if r["case"]["arm"]==arm and r["case"]["pair"]>=0]
        data[arm] = (sum(r["timings"]["prompt_ms"] for r in measured)/1000,
                     sum(r["clock"][1]-r["clock"][0] for r in measured),
                     sum(r["clock"][-1]-r["clock"][0] for r in measured))
    return data


class RowsArchive(prior.MaskArchive):
    def __init__(self,folder,baseline):
        common.Archive.__init__(self,folder,rows,"rows98",baseline)
        self.fixed = ("rows.py","test_rows.py","collect.py","test_collect.py","README.md")

    def generate(self,info,pins,entries):
        # The ordinary writer compares this run to the mask run. The mask
        # collector independently verifies both predecessors on every replay.
        files,docs = common.Archive.generate(self,info,pins,entries)
        raw = files[common.INDEX]
        index = json.loads(raw)
        controls = json.loads((self.base.folder/common.INDEX).read_bytes())["captures"]
        for key,record in index["captures"].items():
            if key=="time":
                continue
            control = controls[key]
            identity = control["files"][self.base.names(key)[0]]["sha256"]
            rows.need(record["tile_sha256"]==identity,"Unexpected mask proof")
            record.update(mask_sha256=identity,pack_sha256=control["pack_sha256"],tile_sha256=control["tile_sha256"])
        revised = common.canonical(index)
        files[common.INDEX] = revised
        def line(data):
            return common.digest(data)+"  "+common.INDEX+"\n"
        files[common.HASHES] = rows.mask.edit(files[common.HASHES].decode(),line(raw),line(revised)).encode()
        return files,docs

    def summary(self,docs):
        page = super().summary(docs).decode()
        edit = rows.mask.edit
        page = edit(page,"# AVX-512 masks on Qwen3 0.6B","# Combined AVX-512 prefill on Qwen3 0.6B")
        page = edit(page,"Both servers request AVX-512 attention products and key packing. "
                    "Only B requests the additional mask path.",
                    "A uses ordinary attention. B requests tiled products, packed keys and uniform mask handling. "
                    "The candidate processes only valid query rows in the final partial tile.")
        page = edit(page,"[tiled products](../../serve/summary.md) and [key packing](../../pack/serve/summary.md) runs",
                    "[tiled products](../../../serve/summary.md), [key packing](../../../pack/serve/summary.md) "
                    "and [mask](../../serve/summary.md) runs")
        if "time" in docs:
            totals = workload(docs["time"])
            page += ("\n## Total time across the measured requests\n\n"
                     "Each path processes 39,936 input IDs and delivers 72 output IDs in 18 requests. "
                     "The table sums each path's measured intervals. Warm-ups, server startup and tokenization are excluded.\n\n"
                     "| Interval | A seconds | B seconds | A / B |\n| --- | ---: | ---: | ---: |\n")
            for name,a,b in zip(("Server prompt","To first streamed ID","Full response"),
                                totals["plain"],totals["wide"],strict=True):
                page += f"| {name} | {a:.3f} | {b:.3f} | {a/b:.4f}× |\n"
        return page.encode()


study = RowsArchive(rows.HERE,prior.study)


if __name__=="__main__":
    study.main()
