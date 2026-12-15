"""Independent saved-record audit. No weight or executable reads."""
import json
from statistics import median

from experiment import HERE, digest, load, need
ON, OFF = "avx512", "avx512_no_q40_large"
ARMS = ["stock",ON,OFF]
def eq(x, y, label):
    if json.dumps(x,sort_keys=True,allow_nan=False) != json.dumps(y,sort_keys=True,allow_nan=False):
        raise ValueError(f"{label} differs: {x!r} vs {y!r}")



def verify():
    proof = HERE/"large42-proof.json"
    need(digest(proof)=="b39f384cea1a211be12c6ffd849ab088494205a1f977df567e3327f7bf4b2831",
         "Changed checker metadata")
    meta=load(proof)
    two="llmcpu Q4_0 split prompt x2 AVX-512 VNNI"
    data=load(HERE/"large42-128.json")
    meta["binaries_sha256"]["current_bench"]="bc2e1fde4aff0849cd9156629c97c896c5641cc329822d9f923d95ac14e3ab37"
    eq(set(data)==set(meta)|{"benchmark_mask","warmup","prompt_tokens","decode_tokens","repeats",
                              "timing_only","rounds_ns","timing_evidence","prompt","decode"},True,"fields")
    meta.update(benchmark_mask="0x15",warmup=True,prompt_tokens=128,decode_tokens=16,repeats=2,timing_only=[])
    for k,v in meta.items():eq(data[k],v,k)
    rows, markers=data["rounds_ns"],data["timing_evidence"]
    eq([len(rows),len(markers)],[9,9],"rounds")
    common = {"llmcpu Q4_0 raw GEMV AVX-512 VNNI","llmcpu Q4_0 raw prompt AVX-512 VNNI",
              "llmcpu Q4_0_raw AVX-VNNI","llmcpu Q6_K AVX-VNNI","llmcpu Q6_K dot AVX-512 VNNI",
              "llmcpu Q8_K quantize AVX-512 VNNI","llmcpu VNNI encoding AVX-512VL"}
    timed = {"stock":["llmcpu Q4_0_raw stock","llmcpu Q6_K stock","llmcpu Q8_K quantize stock"],
             ON:sorted(common|{two}),OFF:sorted(common|{"llmcpu Q4_0 raw rows AVX-512 VNNI"})}
    for i,(r,e) in enumerate(zip(rows,markers)):
        order=ARMS[i%3:]+ARMS[:i%3]
        eq(list(r),order,"order")
        eq(list(e),order,"trace order")
        eq(e,timed,"trace")
        for raw in r.values():
            eq(sorted(raw),["decode","prompt"],"phases")
            for times in raw.values():
                if len(times)!=2 or not all(type(v) is int and v>0 for v in times):raise ValueError("invalid ns")
    print("Verified two checker records, 27 timed launches, 108 positive samples and pinned dispatch")
    for k,n in [("prompt",128),("decode",16)]:
        v={m:[median(n*1e9/t for t in r[m][k]) for r in rows] for m in ARMS}
        rates={m:round(median(x),3) for m,x in v.items()}
        ratio={b:[x/y for x,y in zip(v[ON],v[b])] for b in ("stock",OFF)}
        eq(data[k],dict(median_tokens_s=rates,median_paired_avx512_over={b:round(median(s),4) for b,s in ratio.items()}),k)
        print(k,rates)
        for b,s in ratio.items():
            by_i=[median(r[b][k][j]/r[ON][k][j] for r in rows) for j in range(2)]
            print(b,"ratio",round(median(s),5),f"{sum(t>1 for t in s)}/9",
                  "by repeat", [round(x,4) for x in by_i])


if __name__=="__main__":
    verify()
