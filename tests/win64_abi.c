#include <stdio.h>
#include <stdlib.h>

extern const unsigned char coverage[ENTRY_COUNT];
extern int abi_probe(int, int, int, int, int, int);

__attribute__((constructor)) static void check_bridge(void) {
    if (getenv("LLMCPU_ABI_CLOBBER")) {
        abi_probe(0,2,3,4,5,6);
        _Exit(3);
    }
    if (abi_probe(1,2,3,4,5,6) != 123456) _Exit(4);
}

void abi_error(const char * function, const char * name) {
    fprintf(stderr,"Win64 ABI mismatch in %s, %s not preserved\n",function,name);
    _Exit(90);
}

__attribute__((destructor)) static void summary(void) {
    unsigned count=0;
    for (size_t i=0; i<ENTRY_COUNT; ++i) count+=!!coverage[i];
    if (!count) {
        fprintf(stderr,"No assembly wrappers called\n");
        abort();
    }
    fprintf(stderr,"Entered %u of %d Win64 assembly wrappers\n",count,ENTRY_COUNT);
}
