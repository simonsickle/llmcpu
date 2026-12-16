"""Append packed-key captures only when they agree with the earlier tiled prefill run."""
import pack

shared = pack.shared("collect","b18a736f96a1d83821f43fcecc6139ede5ce25b59e87c06bada408b4af8de59f")
baseline = shared.Archive(pack.COMMON,pack.shared("prefill",pack.BASE_PIN),"fa97")
study = shared.Archive(pack.HERE,pack,"pack97",baseline)


if __name__=="__main__":
    study.main()
