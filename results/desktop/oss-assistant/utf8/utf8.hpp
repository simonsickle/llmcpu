// A candidate must be complete UTF-8 before either tokenizer sees it.
// Reject overlong forms, surrogates, code points beyond U+10FFFF, C0/C1
// controls except plain whitespace, and DEL. A split committed character
// can become complete again when the next verified target token arrives.
bool supported(const std::string & s) {
    size_t i=0;
    while (i<s.size()) {
        unsigned char first=s[i++];
        if (first=='\t' || first=='\r' || first=='\n') continue;
        if (first<32 || first==127) return false;
        if (first<128) continue;
        if (first<0xc2 || first>0xf4) return false;
        unsigned size=first<0xe0 ? 1 : first<0xf0 ? 2 : 3;
        if (size>s.size()-i) return false;
        unsigned value=first & (0x3f>>size);
        for (unsigned j=0;j<size;++j) {
            unsigned char next=s[i++];
            if ((next & 0xc0)!=0x80) return false;
            value=(value<<6) | (next & 0x3f);
        }
        const unsigned minimum=size==1 ? 0xa0 : size==2 ? 0x800 : 0x10000;
        if (value<minimum || value>0x10ffff || (value>=0xd800 && value<=0xdfff)) return false;
    }
    return !s.empty();
}
