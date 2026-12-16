"""Generate the optional Linux KV transparent huge page hint."""
from argparse import ArgumentParser
from difflib import unified_diff
from hashlib import sha256
from pathlib import Path


HEADER = "src/desktop/kv_pages.hpp"
BEFORE = "3b7f7aaee8dc4efc2a6448fd1f691f21324342b671520f583847169d61036f57"
ANCHOR = '    trace("mapped", bytes);\n'
ADVICE = r'''    // Advise only our own KV mapping, before its first write. Acceptance
    // lets Linux use transparent huge pages without guaranteeing promotion.
    const char * huge = std::getenv("LLMCPU_KV_HUGE");
    if (huge && !std::strcmp(huge, "1")) {
        bool advised = false;
#ifdef MADV_HUGEPAGE
        advised = madvise(base, bytes, MADV_HUGEPAGE) == 0;
#endif
        trace(advised ? "huge-advised" : "huge-unavailable", bytes);
    }
'''


def render(root):
    source = (root / HEADER).read_bytes()
    old = source.decode()
    if sha256(source).hexdigest() != BEFORE or old.count(ANCHOR) != 1:
        raise ValueError("Unexpected KV allocator")
    new = old.replace(ANCHOR, ANCHOR + ADVICE)
    names = "a/" + HEADER, "b/" + HEADER
    delta = unified_diff(old.splitlines(True), new.splitlines(True), *names)
    return ("diff --git " + " ".join(names) + "\n" + "".join(delta)).encode()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    data = render(options.source)
    with options.output.open("xb") as stream:
        stream.write(data)
