#-------------------------------------------------------------------------------
# elftools tests
#
# Tests for ELF extended section numbering:
#   * e_shnum == 0 with a section header table present -> the real section
#     count is in section #0's sh_size (gABI extended numbering);
#   * e_shstrndx == SHN_XINDEX (0xffff) -> the real section-name string
#     table index is in section #0's sh_link;
# and for the lifecycle guarantees of the section table parser.
#
# The fixtures are synthesized in-memory from an explicit, independent
# layout table (LAYOUT): every section's identity (index, name, type and
# key header fields) is asserted against that table rather than against
# values re-derived from the parser.
#
# This code is in the public domain
#-------------------------------------------------------------------------------
import io
import struct
import unittest

from elftools.elf.elffile import ELFFile
from elftools.elf.constants import SHN_INDICES
from elftools.elf.sections import (
    NullSection, StringTableSection, SymbolTableSection, Section)
from elftools.common.exceptions import ELFError


SHT_NULL = 0
SHT_PROGBITS = 1
SHT_STRTAB = 3
SHT_SYMTAB = 2

# Independent layout table. Index 0 is the null section; the second entry is
# deliberately another null section ("空节"), and one index is left without
# a name table entry to exercise unnamed sections.
LAYOUT = [
    # index, name, sh_type
    (0, '', SHT_NULL),
    (1, '.strtab', SHT_STRTAB),
    (2, '', SHT_NULL),
    (3, '.shstrtab', SHT_STRTAB),
    (4, '.text', SHT_PROGBITS),
    (5, '.data', SHT_PROGBITS),
    (6, '.symtab', SHT_SYMTAB),
    (7, '.rodata', SHT_PROGBITS),
]

N_SECTIONS = len(LAYOUT)
SHSTRNDX = 3
STRNDX = 1
SYMTABNDX = 6

# SHN_XINDEX: escape value for *indices* (e.g. e_shstrndx). It is not a
# valid escape for the section count.
XN = 0xffff


def build_shstrtab():
    """ Build the section-name string table. Offsets are returned alongside
        the table so the layout stays self-describing.
    """
    blob = bytearray(b'\x00')
    name_offsets = {}
    for _, name, _ in LAYOUT:
        if name and name not in name_offsets:
            name_offsets[name] = len(blob)
            blob += name.encode('utf-8') + b'\x00'
    name_offsets[''] = 0
    return bytes(blob), name_offsets


class ELFBuilder(object):
    """ Minimal ELF32/ELF64 little-endian file builder supporting the
        extended section-count / string-table-index escape values and
        controlled truncation of the section header table.
    """

    def __init__(self, elfclass=64, e_shnum=None, e_shstrndx=None,
                 e_shoff_override=None, truncate_after=None):
        assert elfclass in (32, 64)
        self.elfclass = elfclass
        self.is64 = elfclass == 64
        self.shstrtab, self.name_offsets = build_shstrtab()

        # A small, well-formed symbol string table (empty symbol table with
        # a valid linked string table keeps SymbolTableSection construction
        # honest: sh_entsize > 0 and size a multiple of entsize).
        self.strtab = b'\x00'
        self.sym_entsize = 24 if self.is64 else 16
        self.symtab = b'\x00' * self.sym_entsize

        # Section data blobs.
        self.data = {
            STRNDX: self.strtab,
            SHSTRNDX: self.shstrtab,
            SYMTABNDX: self.symtab,
            4: b'CODE',
            5: b'\x00' * 8,
            7: b'RO',
        }
        self.e_shnum = N_SECTIONS if e_shnum is None else e_shnum
        self.e_shstrndx = SHSTRNDX if e_shstrndx is None else e_shstrndx
        self.e_shoff_override = e_shoff_override
        # truncate_after: keep section headers [0 .. truncate_after) only.
        self.truncate_after = truncate_after

    #---- low level packing ----#

    def _ehdr(self, e_shoff):
        e_ident = (b'\x7fELF'
                   + bytes([2 if self.is64 else 1])  # EI_CLASS
                   + bytes([1])                       # EI_DATA (LE)
                   + bytes([1])                       # EI_VERSION
                   + b'\x00' * 9)
        if self.is64:
            return e_ident + struct.pack(
                '<HHIQQQIHHHHHH',
                1,          # e_type ET_REL
                62,         # e_machine EM_X86_64
                1,          # e_version
                0,          # e_entry
                0,          # e_phoff
                e_shoff,    # e_shoff
                0,          # e_flags
                64,         # e_ehsize
                0,          # e_phentsize
                0,          # e_phnum
                64,         # e_shentsize
                self.e_shnum,
                self.e_shstrndx)
        else:
            return e_ident + struct.pack(
                '<HHIIIIIHHHHHH',
                1, 3,       # ET_REL, EM_386
                1, 0, 0, e_shoff, 0,
                52,         # e_ehsize
                0, 0,       # e_phentsize, e_phnum
                40,         # e_shentsize
                self.e_shnum,
                self.e_shstrndx)

    def _shdr(self, fields):
        """ fields: sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size,
            sh_link, sh_info, sh_addralign, sh_entsize
        """
        if self.is64:
            return struct.pack('<IIQQQQIIQQ', *fields)
        else:
            (sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size,
             sh_link, sh_info, sh_addralign, sh_entsize) = fields
            return struct.pack('<IIIIIIIIII',
                               sh_name, sh_type, sh_flags, sh_addr,
                               sh_offset, sh_size, sh_link, sh_info,
                               sh_addralign, sh_entsize)

    #---- assembly ----#

    def build(self):
        ehsize = 64 if self.is64 else 52
        shentsize = 64 if self.is64 else 40

        # Lay section data out after the ELF header, each naturally placed.
        offset = ehsize
        data_layout = {}
        for index in sorted(self.data):
            data_layout[index] = offset
            offset += len(self.data[index])

        e_shoff = self.e_shoff_override
        if e_shoff is None:
            e_shoff = offset

        headers = []
        for index, name, sh_type in LAYOUT:
            sh_name = self.name_offsets[name]
            sh_size = len(self.data.get(index, b''))
            sh_offset = data_layout.get(index, 0)
            sh_link = 0
            sh_entsize = 0
            sh_addralign = 1
            if index == SYMTABNDX:
                sh_link = STRNDX
                sh_entsize = self.sym_entsize
                sh_addralign = 8 if self.is64 else 4
            if index == 0:
                # Section #0 anchors the extended count and the extended
                # section-name string-table index.
                sh_size = N_SECTIONS
                sh_link = SHSTRNDX
            headers.append(self._shdr((
                sh_name, sh_type, 0, 0, sh_offset, sh_size,
                sh_link, 0, sh_addralign, sh_entsize)))

        out = bytearray(ehsize)
        out += b''.join(self.data[i] for i in sorted(self.data))
        if self.e_shoff_override is None:
            out += b''.join(headers)
        else:
            # Place the header table at the explicitly requested offset.
            if len(out) < e_shoff:
                out += b'\x00' * (e_shoff - len(out))
            out += b''.join(headers)
        out[0:ehsize] = self._ehdr(e_shoff)

        if self.truncate_after is not None:
            out = out[:e_shoff + shentsize * self.truncate_after]
        return bytes(out)


def make_elf(**kwargs):
    return ELFFile(io.BytesIO(ELFBuilder(**kwargs).build()))


def assert_layout_matches(testcase, elf):
    """ Assert every section's identity against the independent LAYOUT. """
    testcase.assertEqual(elf.num_sections(), N_SECTIONS)
    sections = list(elf.iter_sections())
    testcase.assertEqual(len(sections), N_SECTIONS)

    expected_types = {
        SHT_NULL: NullSection,
        SHT_STRTAB: StringTableSection,
        SHT_SYMTAB: SymbolTableSection,
        SHT_PROGBITS: Section,
    }
    for index, name, sh_type in LAYOUT:
        sec = sections[index]
        # The direct-index view and the iterator view describe the same
        # header at the same index (fresh Section objects per call).
        testcase.assertEqual(elf.get_section(index), sec)
        testcase.assertEqual(elf.get_section(index).name, name)
        testcase.assertEqual(sec.name, name)
        testcase.assertIsInstance(sec, expected_types[sh_type])
        testcase.assertIn(sec['sh_type'],
                          ('SHT_NULL', 'SHT_STRTAB', 'SHT_SYMTAB',
                           'SHT_PROGBITS'))
        # Named sections must be findable by name, at the same index.
        if name:
            testcase.assertEqual(elf.get_section_by_name(name), sec)
            testcase.assertEqual(
                elf._section_name_map[name], index)


class TestExtendedSectionNumbering(unittest.TestCase):

    #---- compatibility: ordinary ELF stays unchanged ----#

    def test_plain_count_is_unchanged(self):
        elf = make_elf()
        self.assertEqual(elf['e_shnum'], N_SECTIONS)
        self.assertEqual(elf.num_sections(), N_SECTIONS)
        assert_layout_matches(self, elf)

    def test_real_elf_unchanged(self):
        with open('test/testfiles_for_unittests/sample_exe64.elf',
                  'rb') as f:
            elf = ELFFile(f)
            names = [s.name for s in elf.iter_sections()]
            self.assertEqual(len(names), elf['e_shnum'])
            self.assertEqual(
                elf.get_section_by_name('.text').name, '.text')

    #---- extended count (e_shnum == 0, real count in section #0 sh_size) ----#

    def test_extended_count_zero_shnum(self):
        elf = make_elf(e_shnum=0)
        # The raw header carries the escape form...
        self.assertEqual(elf['e_shnum'], 0)
        # ...while the parser resolves the real count from section #0.
        self.assertEqual(
            elf._get_section_zero_header()['sh_size'], N_SECTIONS)
        self.assertEqual(elf.num_sections(), N_SECTIONS)
        assert_layout_matches(self, elf)

    #---- extended string-table index (e_shstrndx == SHN_XINDEX) ----#

    def test_extended_shstrndx_xindex(self):
        elf = make_elf(e_shstrndx=XN)
        self.assertEqual(elf['e_shstrndx'], SHN_INDICES.SHN_XINDEX)
        # The real index lives in section #0's sh_link.
        self.assertEqual(
            elf._get_section_zero_header()['sh_link'], SHSTRNDX)
        assert_layout_matches(self, elf)

    #---- extended count and extended index resolvable in the same file ----#

    def test_both_extended_forms_together(self):
        # gABI: e_shnum == 0 -> count in section #0 sh_size;
        #        e_shstrndx == SHN_XINDEX -> index in section #0 sh_link.
        elf = make_elf(e_shnum=0, e_shstrndx=XN)
        self.assertEqual(elf.num_sections(), N_SECTIONS)
        # The extended string-table index and the ordinary per-section
        # indices coexist and resolve independently.
        self.assertIsInstance(elf.get_section(SHSTRNDX), StringTableSection)
        self.assertEqual(elf.get_section(SHSTRNDX).name, '.shstrtab')
        assert_layout_matches(self, elf)

    def test_elf32_extended_forms(self):
        elf = make_elf(elfclass=32, e_shnum=0, e_shstrndx=XN)
        self.assertEqual(elf.elfclass, 32)
        assert_layout_matches(self, elf)

    def test_plain_shnum_ffff_is_taken_literally(self):
        # SHN_XINDEX (0xffff) is an *index* escape, not a section-count
        # escape: a plain e_shnum of 0xffff must not be redirected to
        # section #0's sh_size. The parser reports the header value and the
        # cursor walks that many slots.
        elf = make_elf(e_shnum=XN)
        self.assertEqual(elf['e_shnum'], SHN_INDICES.SHN_XINDEX)
        self.assertEqual(elf.num_sections(), XN)

    #---- e_shnum == 0 forms ----#

    def test_no_section_header_table(self):
        # Legitimate "no section header table" file: e_shnum == 0 and
        # e_shoff == 0. The count is zero, not a fabricated value.
        elf = make_elf(e_shnum=0, e_shoff_override=0,
                       e_shstrndx=SHN_INDICES.SHN_UNDEF)
        self.assertEqual(elf.num_sections(), 0)
        self.assertEqual(list(elf.iter_sections()), [])
        self.assertIsNone(elf.get_section_by_name('.text'))
        self.assertIsNone(elf._file_stringtable_section)

    def test_xindex_with_zero_shoff_is_an_error(self):
        # An extended index pointing at a nonexistent table must never be
        # converted into a zero offset / null-section reference. The escape
        # value is resolved eagerly during construction (shstrndx); the
        # extended count is resolved lazily but deterministically (shnum).
        with self.assertRaises(ELFError):
            make_elf(e_shstrndx=XN, e_shoff_override=0)
        elf = make_elf(e_shnum=0, e_shoff_override=0,
                       e_shstrndx=SHN_INDICES.SHN_UNDEF)
        # e_shoff == 0 makes this a genuine table-less file, count zero.
        self.assertEqual(elf.num_sections(), 0)

    #---- lifecycle: bad entries don't publish guesses or shift indices ----#

    def test_first_entry_out_of_bounds_raises(self):
        # The table claims an extended count but section #0 itself is past
        # EOF. Construction (extended shstrndx) / count resolution fails
        # loudly instead of returning a guessed zero-count object.
        with self.assertRaises(ELFError):
            make_elf(e_shnum=0, e_shstrndx=XN, truncate_after=0)
        elf = make_elf(e_shnum=0, truncate_after=0,
                       e_shstrndx=SHN_INDICES.SHN_UNDEF)
        with self.assertRaises(ELFError):
            elf.num_sections()

    def test_bad_entry_does_not_shift_later_indices(self):
        # Truncate the table so the last section header is unreadable.
        elf = make_elf(e_shnum=0, e_shstrndx=XN,
                       truncate_after=N_SECTIONS - 1)
        self.assertEqual(elf.num_sections(), N_SECTIONS)

        # Reaching the bad entry raises rather than yielding a guessed item.
        with self.assertRaises(ELFError):
            list(elf.iter_sections())
        with self.assertRaises(ELFError):
            elf.get_section(N_SECTIONS - 1)

        # Earlier indices remain exactly where the layout says they are;
        # no partial name map was published by the failed lookup.
        self.assertIsNone(elf._section_name_map)
        self.assertEqual(elf.get_section(4).name, '.text')
        self.assertEqual(elf.get_section(SHSTRNDX).name, '.shstrtab')
        with self.assertRaises(ELFError):
            elf.get_section_by_name('.rodata')
        self.assertIsNone(elf._section_name_map)

    def test_retry_after_tail_fixed_continues_from_deterministic_pos(self):
        # Same object, broken stream first: retries must keep working from
        # the computed offsets rather than a moved cursor.
        builder = ELFBuilder(e_shnum=0, e_shstrndx=XN,
                             truncate_after=N_SECTIONS - 1)
        stream = io.BytesIO(builder.build())
        elf = ELFFile(stream)
        with self.assertRaises(ELFError):
            list(elf.iter_sections())

        # "Fix the tail": replace the stream with the complete file while
        # keeping the same ELFFile object.
        fixed = ELFBuilder(e_shnum=0, e_shstrndx=XN).build()
        stream.seek(0)
        stream.write(fixed)
        stream.truncate(len(fixed))

        assert_layout_matches(self, elf)
        # Repeated reads on the same object are stable.
        assert_layout_matches(self, elf)

    def test_name_lookup_uses_same_count_as_cursor(self):
        elf = make_elf(e_shnum=0, e_shstrndx=XN)
        seen = list(elf.iter_sections())
        # The name map covers precisely the same indices the cursor visits.
        elf.get_section_by_name('.text')
        unique_names = {name for _, name, _ in LAYOUT}
        self.assertEqual(set(elf._section_name_map), unique_names)
        self.assertEqual(len(seen), elf.num_sections())
        for index, name, _ in LAYOUT:
            if name:
                self.assertEqual(elf._section_name_map[name], index)


if __name__ == '__main__':
    unittest.main()
