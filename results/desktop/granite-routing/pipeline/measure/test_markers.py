"""Negative checks for prefix and singleton coverage. No native invocations."""
import run

rejected = 0
for n in (8,15,128,509):
    prefix = 2 if n == 509 else 1
    for threads in (2,4):
        for group, count in ((1,4),(2,2)):
            # Expected down types from the 24-layer Granite Q4_K_M inventory.
            ids = (0,1,2,5,8,11,14,17,20,21,22,23)
            order = [23]*prefix + (list(range(24))*count if group == 1 else [])
            reference = [f"llmcpu Granite mapped pipeline AVX-512 VNNI {threads} "
                         f"q{6 if i in ids else 4}_K blk.{i}.ffn_down_exps.weight" for i in order]
            check = lambda rows: run.check_markers(rows,n,count,1,threads,group)
            check(reference)
            trials = [reference[1:], reference[:-1], reference+[reference[-1]],
                      [reference[0].replace("q6_K","q4_K")]+reference[1:],
                      [reference[0].replace("blk.23","blk.3")]+reference[1:],
                      [reference[0].replace(f"VNNI {threads} ", "VNNI 3 ")]+reference[1:]]
            if group == 1:
                wrong=reference.copy()
                wrong[prefix],wrong[prefix+1]=wrong[prefix+1],wrong[prefix]
                trials.extend([wrong,reference[prefix:]+reference[:prefix]])
            for data in trials:
                try:
                    check(data)
                except ValueError:
                    rejected += 1
                else:
                    raise AssertionError("Invalid layer order accepted")
if rejected != 112:
    raise AssertionError(rejected)
print("PASS 16 exact schedules and 112 negative controls")
