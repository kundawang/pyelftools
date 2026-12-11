#!/usr/bin/env python3
#-------------------------------------------------------------------------------
# Build the fixed ELF fixtures used by test_symbol_index_identity.py.
#
# The fixtures are hand-laid ELF relocatable objects (no external compiler
# needed) whose symbol table deliberately contains:
#   * several definitions sharing one name at different indices / addresses /
#     bindings (indices 3, 4 and 11 for 'same_name');
#   * empty-name symbols (the null symbol at index 0 and a STT_SECTION symbol
#     at index 1, both with st_name == 0);
#   * an absolute symbol (st_shndx == SHN_ABS, index 7);
#   * a zero-length defined symbol (st_size == 0, index 8);
#   * two distinct-name aliases at the same address (indices 5 and 6);
#   * a symbol whose name bytes are not valid UTF-8 in the middle of the
#     table (index 9), with good symbols after it;
#   * an undefined symbol (index 12).
#
# The generated binaries are committed next to this script so the unit tests
# do not need to run the builder. Regenerate with:
#     python3 test/build_symbol_index_fixture.py
# The manifest encoded here is the *builder's* layout; the test file keeps its
# own independent byte parser and hard-coded expected listing, so the tests
# do not validate the fixture against this script's constants.
#-------------------------------------------------------------------------------
from __future__ import print_function

import os
import struct

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, 'testfiles_for_unittests')

# ELF constants
ET_REL = 1
EM_386 = 3
EM_X86_64 = 62
SHT_NULL = 0
SHT_PROGBITS = 1
SHT_SYMTAB = 2
SHT_STRTAB = 3
SHF_WRITE = 0x1
SHF_ALLOC = 0x2
SHF_EXECINSTR = 0x4
SHN_UNDEF = 0
SHN_ABS = 0xFFF1

STB_LOCAL = 0
STB_GLOBAL = 1
STB_WEAK = 2
STT_NOTYPE = 0
STT_OBJECT = 1
STT_FUNC = 2
STT_SECTION = 3

# Logical symbol manifest, in exact file/index order.
# Each row: (name key or raw bytes, bind, type, other, shndx, value, size)
# A name key of None means st_name == 0 (the leading empty string).
# A bytes value is inserted verbatim (used for the corrupt UTF-8 name).
MANIFEST = [
    (None,                          STB_LOCAL,  STT_NOTYPE,  0, SHN_UNDEF,  0x0000,      0x00),  # 0 null
    (None,                          STB_LOCAL,  STT_SECTION, 0, 0x0001,     0x0000,      0x00),  # 1 empty section symbol -> .text
    (b'local_helper',               STB_LOCAL,  STT_FUNC,    0, 0x0001,     0x0F00,      0x10),  # 2
    (b'same_name',                  STB_GLOBAL, STT_FUNC,    0, 0x0001,     0x1000,      0x20),  # 3 same-name definition #1
    (b'same_name',                  STB_WEAK,   STT_OBJECT,  0, 0x0002,     0x2000,      0x08),  # 4 same-name definition #2 (other bind/section)
    (b'alias_primary',              STB_GLOBAL, STT_FUNC,    0, 0x0001,     0x3000,      0x10),  # 5 alias primary
    (b'alias_alt',                  STB_GLOBAL, STT_FUNC,    0, 0x0001,     0x3000,      0x10),  # 6 same-address alias
    (b'abs_const',                  STB_GLOBAL, STT_NOTYPE,  0, SHN_ABS,    0xDEADBEEF,  0x00),  # 7 absolute
    (b'zero_len',                   STB_GLOBAL, STT_FUNC,    0, 0x0001,     0x4000,      0x00),  # 8 zero length
    (b'bad_\xff_name',              STB_GLOBAL, STT_FUNC,    0, 0x0001,     0x4010,      0x04),  # 9 bad (non-UTF-8) name
    (b'after_bad',                  STB_GLOBAL, STT_OBJECT,  0, 0x0002,     0x2100,      0x04),  # 10 good symbol after the bad one
    (b'same_name',                  STB_GLOBAL, STT_FUNC,    0, 0x0001,     0x5000,      0x40),  # 11 same-name definition #3 (after bad)
    (b'extern_undef',               STB_GLOBAL, STT_NOTYPE,  0, SHN_UNDEF,  0x0000,      0x00),  # 12 undefined
]

SECTION_NAMES = [b'', b'.text', b'.data', b'.strtab', b'.symtab', b'.shstrtab']


class StringTable(object):
    def __init__(self):
        self._buf = bytearray(b'\x00')  # offset 0 is the empty string
        self._offsets = {b'': 0}

    def add(self, data):
        """Add a NUL-terminated string; identical bytes share one offset."""
        if data in self._offsets:
            return self._offsets[data]
        off = len(self._buf)
        self._buf += data + b'\x00'
        self._offsets[data] = off
        return off

    def bytes(self):
        return bytes(self._buf)


def align_up(pos, alignment):
    return (pos + alignment - 1) // alignment * alignment


def build_elf(elfclass=64, little_endian=True):
    """Return the fixture ELF as bytes for the requested class/endianness."""
    assert elfclass in (32, 64)
    endian = '<' if little_endian else '>'
    is64 = elfclass == 64

    # --- string tables -----------------------------------------------------
    strtab = StringTable()
    name_offsets = []
    for name, bind, sttype, other, shndx, value, size in MANIFEST:
        if name is None:
            name_offsets.append(0)
        else:
            name_offsets.append(strtab.add(name))
    strtab_bytes = strtab.bytes()

    shstr = StringTable()
    shname_offsets = [shstr.add(n) for n in SECTION_NAMES]
    shstr_bytes = shstr.bytes()

    # --- section payloads --------------------------------------------------
    text_bytes = b'\x55\x48\x89\xe5' + b'\x90' * 12   # 16 bytes
    data_bytes = b'\x01\x02\x03\x04\x05\x06\x07\x08'  # 8 bytes

    ehdr_size = 64 if is64 else 52
    shdr_size = 64 if is64 else 40
    sym_size = 24 if is64 else 16
    sym_align = 8 if is64 else 4
    shdr_align = 8 if is64 else 4

    text_off = ehdr_size
    data_off = text_off + len(text_bytes)
    str_off = data_off + len(data_bytes)
    sym_off = align_up(str_off + len(strtab_bytes), sym_align)
    symtab_bytes = b''
    for (name, bind, sttype, other, shndx, value, size), noff in zip(
            MANIFEST, name_offsets):
        info = (bind << 4) | sttype
        if is64:
            # Elf64_Sym: st_name I, st_info B, st_other B, st_shndx H,
            #            st_value Q, st_size Q
            symtab_bytes += struct.pack(endian + 'IBBHQQ',
                                        noff, info, other, shndx, value, size)
        else:
            # Elf32_Sym: st_name I, st_value I, st_size I,
            #            st_info B, st_other B, st_shndx H
            symtab_bytes += struct.pack(endian + 'IIIBBH',
                                        noff, value, size, info, other, shndx)

    shstr_off = sym_off + len(symtab_bytes)
    shoff = align_up(shstr_off + len(shstr_bytes), shdr_align)
    total_size = shoff + len(SECTION_NAMES) * shdr_size

    # --- ELF header --------------------------------------------------------
    ident = bytearray(16)
    ident[0:4] = b'\x7fELF'
    ident[4] = 2 if is64 else 1       # EI_CLASS
    ident[5] = 1 if little_endian else 2  # EI_DATA
    ident[6] = 1                       # EI_VERSION
    ident[7] = 0                       # EI_OSABI (System V)
    ident[8:16] = b'\x00' * 8
    machine = EM_X86_64 if is64 else EM_386
    if is64:
        ehdr = struct.pack(endian + '16sHHIQQQIHHHHHH',
                           bytes(ident), ET_REL, machine, 1,
                           0,            # e_entry
                           0,            # e_phoff
                           shoff,        # e_shoff
                           0,            # e_flags
                           ehdr_size,    # e_ehsize
                           0, 0,         # e_phentsize, e_phnum
                           shdr_size, len(SECTION_NAMES), 5)  # e_shentsize, e_shnum, e_shstrndx
    else:
        ehdr = struct.pack(endian + '16sHHIIIIIHHHHHH',
                           bytes(ident), ET_REL, machine, 1,
                           0,            # e_entry
                           0,            # e_phoff
                           shoff,        # e_shoff
                           0,            # e_flags
                           ehdr_size,
                           0, 0,
                           shdr_size, len(SECTION_NAMES), 5)

    # --- section headers ---------------------------------------------------
    # (name offset, type, flags, addr, offset, size, link, info, align, entsize)
    shdrs = [
        (0, 0, 0, 0, 0, 0, 0, 0, 0, 0),                                  # 0 NULL
        (shname_offsets[1], SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR,
         0, text_off, len(text_bytes), 0, 0, 1, 0),                       # 1 .text
        (shname_offsets[2], SHT_PROGBITS, SHF_ALLOC | SHF_WRITE,
         0, data_off, len(data_bytes), 0, 0, 4, 0),                       # 2 .data
        (shname_offsets[3], SHT_STRTAB, 0,
         0, str_off, len(strtab_bytes), 0, 0, 1, 0),                       # 3 .strtab
        (shname_offsets[4], SHT_SYMTAB, 0,
         0, sym_off, len(symtab_bytes), 3, 3, sym_align, sym_size),        # 4 .symtab
        (shname_offsets[5], SHT_STRTAB, 0,
         0, shstr_off, len(shstr_bytes), 0, 0, 1, 0),                      # 5 .shstrtab
    ]
    shdr_table = b''
    for row in shdrs:
        if is64:
            shdr_table += struct.pack(endian + 'IIQQQQIIQQ', *row)
        else:
            shdr_table += struct.pack(endian + 'IIIIIIIIII', *row)

    # --- assemble ----------------------------------------------------------
    image = bytearray(total_size)
    image[0:len(ehdr)] = ehdr
    image[text_off:text_off + len(text_bytes)] = text_bytes
    image[data_off:data_off + len(data_bytes)] = data_bytes
    image[str_off:str_off + len(strtab_bytes)] = strtab_bytes
    image[sym_off:sym_off + len(symtab_bytes)] = symtab_bytes
    image[shstr_off:shstr_off + len(shstr_bytes)] = shstr_bytes
    image[shoff:shoff + len(shdr_table)] = shdr_table
    return bytes(image)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    targets = [
        ('symbol_index_identity64.elf', build_elf(64, True)),
        ('symbol_index_identity32.elf', build_elf(32, True)),
    ]
    for filename, data in targets:
        path = os.path.join(OUT_DIR, filename)
        with open(path, 'wb') as f:
            f.write(data)
        print('wrote %s (%d bytes)' % (path, len(data)))


if __name__ == '__main__':
    main()
