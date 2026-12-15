"""Optional cross-check against the published GPT-OSS controls. No model or runtime needed."""
from statistics import median

from validate import CHECKER, EXPECTED, MODEL, SERVER, SINGLE, load, need


def verify(folder):
    def read(name):
        result = load(folder/(name+".json"))
        need(result["model_sha256"] == MODEL and result["drop_gguf"] is True, "Wrong model or cache control")
        return result

    prior = []
    for name, (logical, tokens, answer) in EXPECTED.items():
        for row in read("oss-repeat-"+name)["rounds"]:
            layer = row["layer"]
            need(layer["layer_selected_bytes"] == ([logical]+[SINGLE]*7)*2 and
                 layer["input_sha256"] == tokens and layer["first"]["output_sha256"] ==
                 layer["repeat"]["output_sha256"] == answer, "Changed prompt or answer reference")
        study = read("router-"+name)
        arms = ["layer", "meta", "observe", "issue"]
        need(study["server_sha256"] == SERVER and study["prompt"] == name and study["steps"] == 8 and
             [list(r) for r in study["rounds"]] == [arms[i:]+arms[:i] for i in range(4)], "Prior design changed")
        for group in study["rounds"]:
            for row in group.values():
                need(row["prelaunch_resident_pages"] == 0 and row["input_sha256"] == tokens and
                     row["first"]["output_sha256"] == row["repeat"]["output_sha256"] == answer,
                     "Original four-way study used a different workload")
        prior.extend(study["rounds"])
    totals = [sum(f[k] for g in prior for f in g["issue"]["next_plane"][:8])
              for k in ("sent","selected","ready")]
    need(totals == [1862, 1810, 1804] and
         sum(list(g).index("issue") < list(g).index("layer") for g in prior) == 9,
         "Prior window counts or ordering changed")
    for base, estimate, wins in (("layer", 1.037, 8), ("observe", 0.932, 4)):
        ratios = [g[base]["launch"]["wall_s"]/g["issue"]["launch"]["wall_s"] for g in prior]
        need(round(median(ratios),3) == estimate and sum(x > 1 for x in ratios) == wins,
             "Earlier paired results changed")
    for new, original, positions in (("router-decode", "oss-active", 16), ("router-dropfull", "oss-full", 456)):
        ref = load(folder/(original+".json"))
        data = read(new)
        scores = ref["modes"]["mapped"]["scores"]
        need(ref["model_sha256"] == MODEL and data["checker_sha256"] == CHECKER and
             (scores["positions"], scores["width"], scores["logits"]) == (positions, 201088, 201088*positions) and
             set(data["modes"]) == {"mapped", *arms} and
             all(v["scores"] == scores and v["prelaunch_resident_pages"] == 0 for v in data["modes"].values()),
             "Published score parity changed")
    print("Verified ID references, four-way study and both separate cold score checks.")
