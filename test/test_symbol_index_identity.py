#-------------------------------------------------------------------------------
# Tests for index-preserving, fault-isolated symbol enumeration.
#
# The fixed fixtures symbol_index_identity{64,32}.elf are built by
# build_symbol_index_fixture.py and committed next to this file. They contain
# same-named definitions at different indices, empty names, an absolute symbol,
# a zero-length symbol, a same-address alias pair and one symbol whose name
# bytes are not valid UTF-8 in the middle of the table.
#
# The expected listing below is an independent manifest: the test also parses
# the fixture bytes with a small struct-only ELF reader (no elftools symbol
# code) and cross-checks the well-formed rows against the system readelf.
#-------------------------------------------------------------------------------
import importlib.util
import os
import re
import shutil
import struct
import subprocess
import unittest
from io import BytesIO
from types import SimpleNamespace

from elftools.common.exceptions import ELFParseError
from elftools.construct import Container
from elftools.elf.elffile import ELFFile
from elftools.elf.sections import StringTableSection, SymbolTableSection
from elftools.elf.structs import ELFStructs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURE_DIR = os.path.join(ROOT, 'test', 'testfiles_for_unittests')
FIXTURE64 = os.path.join(FIXTURE_DIR, 'symbol_index_identity64.elf')
FIXTURE32 = os.path.join(FIXTURE_DIR, 'symbol_index_identity32.elf')
ARM_FIXTURE = os.path.join(FIXTURE_DIR, 'simple_gcc.elf.arm')
FIXTURES = (FIXTURE64, FIXTURE32)

BAD_NAME_RAW = b'bad_\xff_name'
BAD_NAME_DISPLAY = BAD_NAME_RAW.decode('utf-8', errors='replace')  # 'bad�_name'

# Independent expected listing, in exact file/index order.
# 'elf_shndx' is how the *current* Elf_Sym enum adapter renders st_shndx:
# special values become enum names, ordinary section indices stay ints.
EXPECTED = [
    dict(index=0,  name_off=0,  name_raw=b'',              bind='STB_LOCAL',  type='STT_NOTYPE',  visibility='STV_DEFAULT', shndx_raw=0x0000,    elf_shndx='SHN_UNDEF', value=0x0000000000000000, size=0x00, bad=False),
    dict(index=1,  name_off=0,  name_raw=b'',              bind='STB_LOCAL',  type='STT_SECTION', visibility='STV_DEFAULT', shndx_raw=0x0001,    elf_shndx=1,           value=0x0000000000000000, size=0x00, bad=False),
    dict(index=2,  name_off=1,  name_raw=b'local_helper',  bind='STB_LOCAL',  type='STT_FUNC',    visibility='STV_DEFAULT', shndx_raw=0x0001,    elf_shndx=1,           value=0x0000000000000F00, size=0x10, bad=False),
    dict(index=3,  name_off=14, name_raw=b'same_name',     bind='STB_GLOBAL', type='STT_FUNC',    visibility='STV_DEFAULT', shndx_raw=0x0001,    elf_shndx=1,           value=0x0000000000001000, size=0x20, bad=False),
    dict(index=4,  name_off=14, name_raw=b'same_name',     bind='STB_WEAK',  type='STT_OBJECT',  visibility='STV_DEFAULT', shndx_raw=0x0002,    elf_shndx=2,           value=0x0000000000002000, size=0x08, bad=False),
    dict(index=5,  name_off=24, name_raw=b'alias_primary', bind='STB_GLOBAL', type='STT_FUNC',    visibility='STV_DEFAULT', shndx_raw=0x0001,    elf_shndx=1,           value=0x0000000000003000, size=0x10, bad=False),
    dict(index=6,  name_off=38, name_raw=b'alias_alt',      bind='STB_GLOBAL', type='STT_FUNC',    visibility='STV_DEFAULT', shndx_raw=0x0001,    elf_shndx=1,           value=0x0000000000003000, size=0x10, bad=False),
    dict(index=7,  name_off=48, name_raw=b'abs_const',     bind='STB_GLOBAL', type='STT_NOTYPE',  visibility='STV_DEFAULT', shndx_raw=0xFFF1,    elf_shndx='SHN_ABS',   value=0x00000000DEADBEEF, size=0x00, bad=False),
    dict(index=8,  name_off=58, name_raw=b'zero_len',      bind='STB_GLOBAL', type='STT_FUNC',    visibility='STV_DEFAULT', shndx_raw=0x0001,    elf_shndx=1,           value=0x0000000000004000, size=0x00, bad=False),
    dict(index=9,  name_off=67, name_raw=BAD_NAME_RAW,    bind='STB_GLOBAL', type='STT_FUNC',    visibility='STV_DEFAULT', shndx_raw=0x0001,    elf_shndx=1,           value=0x0000000000004010, size=0x04, bad=True),
    dict(index=10, name_off=78, name_raw=b'after_bad',     bind='STB_GLOBAL', type='STT_OBJECT',  visibility='STV_DEFAULT', shndx_raw=0x0002,    elf_shndx=2,           value=0x0000000000002100, size=0x04, bad=False),
    dict(index=11, name_off=14, name_raw=b'same_name',     bind='STB_GLOBAL', type='STT_FUNC',    visibility='STV_DEFAULT', shndx_raw=0x0001,    elf_shndx=1,           value=0x0000000000005000, size=0x40, bad=False),
    dict(index=12, name_off=88, name_raw=b'extern_undef',  bind='STB_GLOBAL', type='STT_NOTYPE',  visibility='STV_DEFAULT', shndx_raw=0x0000,    elf_shndx='SHN_UNDEF', value=0x0000000000000000, size=0x00, bad=False),
]

BIND_NAMES = {0: 'STB_LOCAL', 1: 'STB_GLOBAL', 2: 'STB_WEAK'}
TYPE_NAMES = {0: 'STT_NOTYPE', 1: 'STT_OBJECT', 2: 'STT_FUNC', 3: 'STT_SECTION'}
VIS_NAMES = {0: 'STV_DEFAULT', 1: 'STV_INTERNAL', 2: 'STV_HIDDEN', 3: 'STV_PROTECTED'}

READELF_ROW_RE = re.compile(
    r'^\s*(\d+):\s+([0-9a-fA-F]+)\s+(\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)'
    r'(?:\s+(.*\S))?\s*$')

# readelf prints the short form of the binding/type enums.
READELF_BIND = {'LOCAL': 'STB_LOCAL', 'GLOBAL': 'STB_GLOBAL', 'WEAK': 'STB_WEAK'}
READELF_TYPE = {
    'NOTYPE': 'STT_NOTYPE', 'OBJECT': 'STT_OBJECT', 'FUNC': 'STT_FUNC',
    'SECTION': 'STT_SECTION',
}
READELF_NDX = {0: 'UND', 0xFFF1: 'ABS', 0xFFF2: 'COMMON'}


def parse_independent_symbol_table(path):
    """Parse an ELF symbol table with plain structs.

    Deliberately does not import elftools symbol/section code: this is the
    independent 'symbol table listing' the enumeration is measured against.
    """
    with open(path, 'rb') as f:
        data = f.read()

    ei_class = data[4]
    ei_data = data[5]
    endian = '<' if ei_data == 1 else '>'
    is64 = ei_class == 2

    if is64:
        e_shoff = struct.unpack_from(endian + 'Q', data, 0x28)[0]
        e_shentsize = struct.unpack_from(endian + 'H', data, 0x3A)[0]
        e_shnum = struct.unpack_from(endian + 'H', data, 0x3C)[0]
        shdr_fmt = endian + 'IIQQQQIIQQ'
        sym_fmt = endian + 'IBBHQQ'
        sym_size = 24
    else:
        e_shoff = struct.unpack_from(endian + 'I', data, 0x20)[0]
        e_shentsize = struct.unpack_from(endian + 'H', data, 0x2E)[0]
        e_shnum = struct.unpack_from(endian + 'H', data, 0x30)[0]
        shdr_fmt = endian + 'IIIIIIIIII'
        sym_fmt = endian + 'IIIBBH'
        sym_size = 16

    shdr_keys = ('sh_name', 'sh_type', 'sh_flags', 'sh_addr', 'sh_offset',
                 'sh_size', 'sh_link', 'sh_info', 'sh_addralign', 'sh_entsize')
    sections = []
    for i in range(e_shnum):
        values = struct.unpack_from(shdr_fmt, data, e_shoff + i * e_shentsize)
        sections.append(dict(zip(shdr_keys, values)))

    symsec = next(s for s in sections if s['sh_type'] == 2)  # SHT_SYMTAB
    strsec = sections[symsec['sh_link']]
    strtab = data[strsec['sh_offset']:strsec['sh_offset'] + strsec['sh_size']]

    entsize = symsec['sh_entsize'] or sym_size
    count = symsec['sh_size'] // entsize
    rows = []
    for i in range(count):
        base = symsec['sh_offset'] + i * entsize
        fields = struct.unpack(sym_fmt, data[base:base + sym_size])
        if is64:
            st_name, st_info, st_other, st_shndx, st_value, st_size = fields
        else:
            st_name, st_value, st_size, st_info, st_other, st_shndx = fields

        end = strtab.find(b'\x00', st_name)
        name_raw = strtab[st_name:end] if end >= 0 else strtab[st_name:]
        rows.append(dict(
            index=i,
            name_off=st_name,
            name_bytes=name_raw,
            info_raw=st_info,
            bind=BIND_NAMES.get(st_info >> 4, st_info >> 4),
            type=TYPE_NAMES.get(st_info & 0x0F, st_info & 0x0F),
            visibility=VIS_NAMES.get((st_other >> 0) & 0x07, (st_other & 0x07)),
            shndx_raw=st_shndx,
            value=st_value,
            size=st_size,
        ))
    return rows


def parse_readelf_symbols(output):
    rows = []
    for line in output.splitlines():
        match = READELF_ROW_RE.match(line)
        if not match:
            continue
        num, value_hex, size, sttype, bind, _vis, ndx, _name = match.groups()
        rows.append(dict(
            num=int(num),
            value=int(value_hex, 16),
            size=int(size),
            type=sttype,
            bind=bind,
            ndx=ndx,
        ))
    return rows


def snapshot_symbols(symbols):
    """Comparable, stream-independent snapshot of enumerated symbols."""
    out = []
    for s in symbols:
        out.append((
            s.index,
            s.name,
            s.name_bytes,
            type(s.name_error).__name__ if s.name_error is not None else None,
            s['st_name'],
            s['st_value'],
            s['st_size'],
            s['st_info']['bind'],
            s['st_info']['type'],
            s['st_other']['visibility'],
            s['st_shndx'],
        ))
    return out


class FixtureOracleTests(unittest.TestCase):
    """The committed fixed ELF must agree with an independent byte parse."""

    def test_committed_fixtures_match_builder(self):
        builder_path = os.path.join(ROOT, 'test', 'build_symbol_index_fixture.py')
        spec = importlib.util.spec_from_file_location(
            'build_symbol_index_fixture', builder_path)
        builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builder)
        for path, elfclass in ((FIXTURE64, 64), (FIXTURE32, 32)):
            with open(path, 'rb') as f:
                committed = f.read()
            self.assertEqual(committed, builder.build_elf(elfclass, True))

    def test_independent_byte_parser_matches_manifest(self):
        for path in FIXTURES:
            with self.subTest(path=path):
                rows = parse_independent_symbol_table(path)
                self.assertEqual(len(rows), len(EXPECTED))
                for got, exp in zip(rows, EXPECTED):
                    self.assertEqual(got['index'], exp['index'])
                    self.assertEqual(got['name_off'], exp['name_off'])
                    self.assertEqual(got['name_bytes'], exp['name_raw'])
                    self.assertEqual(got['bind'], exp['bind'])
                    self.assertEqual(got['type'], exp['type'])
                    self.assertEqual(got['visibility'], exp['visibility'])
                    self.assertEqual(got['shndx_raw'], exp['shndx_raw'])
                    self.assertEqual(got['value'], exp['value'])
                    self.assertEqual(got['size'], exp['size'])

    @unittest.skipUnless(shutil.which('readelf'), 'system readelf not available')
    def test_readelf_crosscheck_structural_fields(self):
        for path in FIXTURES:
            with self.subTest(path=path):
                proc = subprocess.run(
                    ['readelf', '-sW', path],
                    capture_output=True, encoding='utf-8', errors='replace',
                    timeout=30)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                rows = parse_readelf_symbols(proc.stdout)
                self.assertEqual([r['num'] for r in rows],
                                 list(range(len(EXPECTED))))
                for got, exp in zip(rows, EXPECTED):
                    self.assertEqual(got['value'], exp['value'])
                    self.assertEqual(got['size'], exp['size'])
                    self.assertEqual(READELF_TYPE[got['type']], exp['type'])
                    self.assertEqual(READELF_BIND[got['bind']], exp['bind'])
                    expected_ndx = READELF_NDX.get(exp['shndx_raw'],
                                                   str(exp['shndx_raw']))
                    self.assertEqual(got['ndx'], expected_ndx)


class IndexIdentityEnumerationTests(unittest.TestCase):
    def setUp(self):
        self._files = []

    def tearDown(self):
        for f in self._files:
            f.close()

    def symtab(self, path=FIXTURE64):
        f = open(path, 'rb')
        self._files.append(f)
        elf = ELFFile(f)
        symtab = elf.get_section_by_name('.symtab')
        self.assertIsNotNone(symtab)
        return symtab

    def assertSymbolMatches(self, symbol, exp):
        self.assertEqual(symbol.index, exp['index'])
        # Dict-like entry access keeps working for every old field.
        self.assertEqual(symbol['st_name'], exp['name_off'])
        self.assertEqual(symbol['st_value'], exp['value'])
        self.assertEqual(symbol['st_size'], exp['size'])
        self.assertEqual(symbol['st_info']['bind'], exp['bind'])
        self.assertEqual(symbol['st_info']['type'], exp['type'])
        self.assertEqual(symbol['st_other']['visibility'], exp['visibility'])
        self.assertEqual(symbol['st_shndx'], exp['elf_shndx'])

        if exp['bad']:
            self.assertTrue(symbol.bad_name)
            self.assertIsNotNone(symbol.name_error)
            self.assertIsInstance(symbol.name_error, UnicodeDecodeError)
            self.assertEqual(symbol.name_bytes, exp['name_raw'])
            # Lossy display rendering only; never a guessed original name.
            self.assertEqual(symbol.name, BAD_NAME_DISPLAY)
        else:
            self.assertFalse(symbol.bad_name)
            self.assertIsNone(symbol.name_error)
            self.assertEqual(symbol.name_bytes, exp['name_raw'])
            self.assertEqual(symbol.name, exp['name_raw'].decode('utf-8'))

    def test_enumeration_order_indices_and_bindings_match_table(self):
        for path in FIXTURES:
            with self.subTest(path=path):
                symtab = self.symtab(path)
                symbols = list(symtab.iter_symbols())

                self.assertEqual(symtab.num_symbols(), len(EXPECTED))
                self.assertEqual(len(symbols), len(EXPECTED))
                # Index identity is the original file position, ascending.
                self.assertEqual([s.index for s in symbols],
                                 list(range(len(EXPECTED))))
                for symbol, exp in zip(symbols, EXPECTED):
                    self.assertSymbolMatches(symbol, exp)

                # The explicit (index, symbol) enumeration agrees.
                pairs = list(symtab.iter_symbols_with_index())
                self.assertEqual([i for i, _ in pairs],
                                 list(range(len(EXPECTED))))
                for i, symbol in pairs:
                    self.assertEqual(symbol.index, i)

                # Direct index access carries the same identity and fields.
                for exp in EXPECTED:
                    direct = symtab.get_symbol(exp['index'])
                    self.assertSymbolMatches(direct, exp)

    def test_special_categories_in_fixed_elf(self):
        symtab = self.symtab()
        by_index = {s.index: s for s in symtab.iter_symbols()}

        # Empty names: the null symbol and a STT_SECTION symbol, both at
        # st_name == 0, remain two distinct entries.
        self.assertEqual(by_index[0].name, '')
        self.assertEqual(by_index[1].name, '')
        self.assertEqual(by_index[1]['st_info']['type'], 'STT_SECTION')
        self.assertNotEqual(by_index[0].entry, by_index[1].entry)

        # Absolute symbol keeps SHN_ABS and its raw value.
        abs_sym = by_index[7]
        self.assertEqual(abs_sym['st_shndx'], 'SHN_ABS')
        self.assertEqual(abs_sym['st_value'], 0xDEADBEEF)
        self.assertEqual(abs_sym.name, 'abs_const')

        # Zero-length defined symbol.
        zero = by_index[8]
        self.assertEqual(zero['st_size'], 0)
        self.assertEqual(zero['st_value'], 0x4000)
        self.assertEqual(zero['st_info']['type'], 'STT_FUNC')

        # Same-address aliases at two distinct indices/names are both retained.
        primary, alias = by_index[5], by_index[6]
        self.assertEqual(primary['st_value'], alias['st_value'], 0x3000)
        self.assertNotEqual(primary.name, alias.name)
        self.assertEqual((primary.index, alias.index), (5, 6))

        # A mapping keyed only by address would overwrite one alias; the
        # index-preserving enumeration still exposes both positions.
        by_address = {}
        for symbol in symtab.iter_symbols():
            by_address.setdefault(symbol['st_value'], []).append(symbol.index)
        self.assertEqual(by_address[0x3000], [5, 6])

    def test_duplicate_name_returns_every_candidate_with_identity(self):
        symtab = self.symtab()
        candidates = symtab.get_symbol_by_name('same_name')
        self.assertIsInstance(candidates, list)
        self.assertEqual([s.index for s in candidates], [3, 4, 11])
        self.assertEqual([s.name for s in candidates],
                         ['same_name', 'same_name', 'same_name'])
        self.assertEqual([s['st_value'] for s in candidates],
                         [0x1000, 0x2000, 0x5000])
        self.assertEqual([s['st_size'] for s in candidates],
                         [0x20, 0x08, 0x40])
        self.assertEqual([s['st_info']['bind'] for s in candidates],
                         ['STB_GLOBAL', 'STB_WEAK', 'STB_GLOBAL'])
        self.assertEqual([s['st_info']['type'] for s in candidates],
                         ['STT_FUNC', 'STT_OBJECT', 'STT_FUNC'])
        self.assertEqual([s['st_shndx'] for s in candidates], [1, 2, 1])

        # Candidates are distinct objects and match direct index access.
        self.assertEqual(len({id(s) for s in candidates}), 3)
        for candidate in candidates:
            direct = symtab.get_symbol(candidate.index)
            self.assertEqual(direct.index, candidate.index)
            self.assertEqual(direct.name, candidate.name)
            self.assertEqual(direct.entry, candidate.entry)

        # The internal name index is a multi-value map, never a overwrite dict.
        self.assertEqual(symtab._symbol_name_map['same_name'], [3, 4, 11])

    def test_empty_name_is_a_complete_candidate_list_not_a_merge(self):
        symtab = self.symtab()
        empties = symtab.get_symbol_by_name('')
        self.assertEqual([s.index for s in empties], [0, 1])
        self.assertEqual([s['st_info']['bind'] for s in empties],
                         ['STB_LOCAL', 'STB_LOCAL'])
        self.assertEqual([s['st_info']['type'] for s in empties],
                         ['STT_NOTYPE', 'STT_SECTION'])
        # The empty-name group does not absorb the bad-name or other symbols.
        self.assertEqual(len(list(symtab.iter_symbols())), 13)

    def test_missing_name_returns_none_unchanged(self):
        symtab = self.symtab()
        self.assertIsNone(symtab.get_symbol_by_name('no_such_symbol'))
        self.assertIsNone(symtab.get_first_symbol_by_name('no_such_symbol'))

    def test_single_result_convenience_does_not_change_enumeration(self):
        symtab = self.symtab()

        # Convenience entry before any full enumeration.
        first = symtab.get_first_symbol_by_name('same_name')
        self.assertIsNotNone(first)
        self.assertEqual(first.index, 3)
        self.assertEqual(first['st_value'], 0x1000)

        # The list API still returns all candidates.
        self.assertEqual(
            [s.index for s in symtab.get_symbol_by_name('same_name')],
            [3, 4, 11])

        # Full enumeration identity/order is unchanged by the convenience call.
        indices = [s.index for s in symtab.iter_symbols()]
        self.assertEqual(indices, list(range(13)))

        # Repeated convenience calls always return the lowest index and never
        # advance a shared cursor.
        for _ in range(3):
            self.assertEqual(
                symtab.get_first_symbol_by_name('same_name').index, 3)
        self.assertEqual(
            symtab.get_symbol_by_name('same_name')[0].index, 3)
        self.assertEqual(
            [s.index for s in symtab.iter_symbols()], list(range(13)))

    def test_convenience_call_interleaved_with_live_generator(self):
        symtab = self.symtab()
        # A generator is already in flight when the convenience entry is used.
        iterator = symtab.iter_symbols()
        first_three = [next(iterator) for _ in range(3)]
        self.assertEqual([s.index for s in first_three], [0, 1, 2])

        first_same = symtab.get_first_symbol_by_name('same_name')
        self.assertEqual(first_same.index, 3)
        all_same = symtab.get_symbol_by_name('same_name')
        self.assertEqual([s.index for s in all_same], [3, 4, 11])

        # The in-flight enumeration continues at exactly index 3 and reaches
        # every index in order; the convenience calls did not consume it.
        rest = list(iterator)
        self.assertEqual([s.index for s in rest], list(range(3, 13)))
        self.assertEqual([s.index for s in first_three] +
                         [s.index for s in rest], list(range(13)))
        self.assertEqual(rest[0].index, 3)
        self.assertEqual(rest[0].name, 'same_name')
        self.assertEqual(rest[0]['st_value'], 0x1000)


class BadNameLifecycleTests(unittest.TestCase):
    def setUp(self):
        self._files = []

    def tearDown(self):
        for f in self._files:
            f.close()

    def symtab(self, path=FIXTURE64):
        f = open(path, 'rb')
        self._files.append(f)
        return ELFFile(f).get_section_by_name('.symtab')

    def test_bad_name_affects_only_its_item_and_iteration_continues(self):
        symtab = self.symtab()
        symbols = list(symtab.iter_symbols())

        # Every index is present in order despite the bad name at index 9.
        self.assertEqual([s.index for s in symbols], list(range(13)))
        bad = symbols[9]
        self.assertTrue(bad.bad_name)
        self.assertEqual(bad.name_bytes, BAD_NAME_RAW)
        self.assertIsInstance(bad.name_error, UnicodeDecodeError)
        # The item's structural identity is fully intact.
        self.assertEqual(bad['st_value'], 0x4010)
        self.assertEqual(bad['st_size'], 0x04)
        self.assertEqual(bad['st_info']['bind'], 'STB_GLOBAL')
        self.assertEqual(bad['st_shndx'], 1)

        # Good symbols on both sides of the bad item are exact.
        self.assertEqual(symbols[8].name, 'zero_len')
        self.assertEqual(symbols[10].name, 'after_bad')
        self.assertEqual(symbols[11].name, 'same_name')
        self.assertEqual(symbols[12].name, 'extern_undef')

        idx, error = symtab.first_name_error()
        self.assertEqual(idx, 9)
        self.assertIs(error, bad.name_error)

    def test_bad_item_does_not_commit_guessed_name(self):
        symtab = self.symtab()
        bad_once = symtab.get_symbol(9)
        error = bad_once.name_error
        self.assertIsInstance(error, UnicodeDecodeError)

        # Retrying the same index reuses the confirmed failure record rather
        # than re-decoding or substituting a guessed name.
        for _ in range(3):
            bad_retry = symtab.get_symbol(9)
            self.assertIs(bad_retry.name_error, error)
            self.assertEqual(bad_retry.name_bytes, BAD_NAME_RAW)
            self.assertEqual(bad_retry.name, BAD_NAME_DISPLAY)

        # A full enumeration and a name-map build must not publish the lossy
        # display string (or any guess) as a queryable confirmed name.
        list(symtab.iter_symbols())
        symtab.get_symbol_by_name('same_name')
        self.assertNotIn(BAD_NAME_DISPLAY, symtab._symbol_name_map)
        self.assertIsNone(symtab.get_symbol_by_name(BAD_NAME_DISPLAY))
        self.assertIsNone(symtab.get_symbol_by_name(
            BAD_NAME_RAW.decode('utf-8', errors='ignore')))

        # Confirmed names and candidates are untouched by the bad item.
        self.assertEqual(
            [s.index for s in symtab.get_symbol_by_name('same_name')],
            [3, 4, 11])
        self.assertEqual(symtab.first_name_error()[0], 9)

    def test_cancelled_enumeration_then_retry_keeps_confirmed_items(self):
        symtab = self.symtab()

        # Start an enumeration and cancel it after the first three (good)
        # entries, simulating an interrupted audit pass.
        iterator = symtab.iter_symbols()
        prefix = [next(iterator) for _ in range(3)]
        iterator.close()
        prefix_snapshot = snapshot_symbols(prefix)
        self.assertEqual([s.index for s in prefix], [0, 1, 2])

        # A name lookup pass scans the whole table, including the bad entry,
        # and builds the mapping.
        candidates = symtab.get_symbol_by_name('same_name')
        self.assertEqual([s.index for s in candidates], [3, 4, 11])

        # The earlier confirmed prefix is exactly preserved.
        full = list(symtab.iter_symbols())
        self.assertEqual(snapshot_symbols(full[:3]), prefix_snapshot)

        # Every index now has one resolved record; nothing was overwritten.
        self.assertEqual(set(symtab._name_records.keys()), set(range(13)))
        for i, record in symtab._name_records.items():
            self.assertEqual(len(record), 3)

        # Repeated enumeration ("retry") is stable.
        again = list(symtab.iter_symbols())
        self.assertEqual(snapshot_symbols(again), snapshot_symbols(full))

        # The cancelled prefix's cached name records are the same ones used
        # by the later full pass.
        for i in range(3):
            self.assertIs(full[i].name_error, prefix[i].name_error)

    def test_repeated_full_enumeration_is_stable(self):
        symtab = self.symtab()
        first = snapshot_symbols(list(symtab.iter_symbols()))
        # Interleave lookups and convenience accesses.
        symtab.get_symbol_by_name('same_name')
        symtab.get_first_symbol_by_name('alias_alt')
        second = snapshot_symbols(list(symtab.iter_symbols()))
        self.assertEqual(second, first)
        self.assertEqual(symtab.first_name_error()[0], 9)

    def test_state_isolated_between_sections_and_files(self):
        bad_file = open(FIXTURE64, 'rb')
        self._files.append(bad_file)
        bad_elf = ELFFile(bad_file)
        bad_symtab = bad_elf.get_section_by_name('.symtab')
        list(bad_symtab.iter_symbols())
        self.assertEqual(bad_symtab.first_name_error()[0], 9)

        # A different, known-good ELF must see no bad-name state and its
        # historical name queries keep working.
        with open(ARM_FIXTURE, 'rb') as arm_file:
            arm_elf = ELFFile(arm_file)
            arm_symtab = arm_elf.get_section_by_name('.symtab')
            arm_symbols = list(arm_symtab.iter_symbols())
            self.assertEqual(len(arm_symbols), 50)
            self.assertIsNone(arm_symtab.first_name_error())
            markers = arm_symtab.get_symbol_by_name('$a')
            self.assertEqual(len(markers), 7)
            self.assertEqual(
                sorted(s['st_value'] for s in markers),
                sorted([0x8000, 0x8034, 0x8090, 0x800c, 0x809c,
                        0x8018, 0x8068]))

        # The bad section's state was not affected by the other file.
        self.assertEqual(bad_symtab.first_name_error()[0], 9)
        self.assertEqual(
            [s.index for s in bad_symtab.iter_symbols() if s.bad_name], [9])

        # A fresh ELFFile/section over the same fixture starts with no cached
        # state but reaches the same result.
        fresh_file = open(FIXTURE64, 'rb')
        self._files.append(fresh_file)
        fresh_symtab = ELFFile(fresh_file).get_section_by_name('.symtab')
        self.assertEqual(fresh_symtab._name_records, {})
        self.assertIsNone(fresh_symtab.first_name_error())
        self.assertEqual(
            [s.index for s in fresh_symtab.iter_symbols() if s.bad_name], [9])


class InMemoryTableTests(unittest.TestCase):
    """Exercise SymbolTableSection directly with crafted in-memory bytes."""

    def _make_table(self):
        structs = ELFStructs(elfclass=64, little_endian=True)
        structs.create_basic_structs()
        structs.create_advanced_structs()
        entsize = structs.Elf_Sym.sizeof()
        self.assertEqual(entsize, 24)

        strings = bytearray(b'\x00')
        offsets = {}

        def add_string(data):
            if data in offsets:
                return offsets[data]
            off = len(strings)
            strings.extend(data + b'\x00')
            offsets[data] = off
            return off

        off_ok0 = add_string(b'ok0')
        off_bad = add_string(b'bad_\xff_name')
        off_after = add_string(b'ok_after')
        strings = bytes(strings)

        def sym(noff, info, shndx, value, size):
            return struct.pack('<IBBHQQ', noff, info, 0, shndx, value, size)

        records = b''.join([
            sym(off_ok0, 0x12, 1, 0x100, 0x10),    # 0 good GLOBAL FUNC
            sym(off_bad, 0x12, 1, 0x200, 0x04),    # 1 bad name
            sym(off_after, 0x11, 2, 0x300, 0x08),  # 2 good GLOBAL OBJECT
        ])

        elf = SimpleNamespace(stream=BytesIO(records), structs=structs)
        strtab = StringTableSection(
            Container(sh_offset=0, sh_size=len(strings), sh_flags=0,
                      sh_addralign=1),
            '.strtab', elf)
        # The helper normally shares the ELF stream; point the string table at
        # its own bytes, mirroring a separately seekable string table.
        strtab.stream = BytesIO(strings)
        symtab = SymbolTableSection(
            Container(sh_offset=0, sh_size=len(records), sh_entsize=entsize,
                      sh_flags=0, sh_addralign=8),
            '.symtab', elf, strtab)
        return symtab

    def test_bad_name_isolated_in_memory(self):
        symtab = self._make_table()
        symbols = list(symtab.iter_symbols())
        self.assertEqual([s.index for s in symbols], [0, 1, 2])
        self.assertEqual(symbols[0].name, 'ok0')
        self.assertEqual(symbols[1].name, BAD_NAME_DISPLAY)
        self.assertTrue(symbols[1].bad_name)
        self.assertEqual(symbols[1].name_bytes, BAD_NAME_RAW)
        self.assertEqual(symbols[2].name, 'ok_after')

        self.assertEqual([s.index for s in symtab.get_symbol_by_name('ok0')],
                         [0])
        self.assertEqual(
            [s.index for s in symtab.get_symbol_by_name('ok_after')], [2])
        self.assertIsNone(symtab.get_symbol_by_name(BAD_NAME_DISPLAY))
        self.assertEqual(symtab.first_name_error()[0], 1)

    def test_index_bounds(self):
        symtab = self._make_table()
        for bad_index in (-1, 3, 2 ** 64):
            with self.subTest(bad_index=bad_index):
                with self.assertRaises(ELFParseError):
                    symtab.get_symbol(bad_index)


if __name__ == '__main__':
    unittest.main()
