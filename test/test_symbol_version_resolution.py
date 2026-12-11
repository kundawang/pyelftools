#------------------------------------------------------------------------------
# elftools tests
#
# Version-aware symbol resolution: default vs hidden (non-default)
# definitions, undefined versioned dependencies, string name collisions
# between definition and dependency entries, and the state lifecycle of a
# missing/corrupt version table.
#
# This code is in the public domain
#------------------------------------------------------------------------------
import io
import os
import unittest

from elftools.elf.elffile import ELFFile
from elftools.elf.gnuversions import (
    GNUVerSymSection, GNUVerDefSection, GNUVerNeedSection,
    SymbolVersion, build_symbol_version_resolver)
from elftools.elf.sections import SymbolTableSection
from elftools.common.exceptions import ELFError


VERSIONED_LIB = os.path.join(
    'test', 'testfiles_for_unittests', 'lib_versioned64.so.1.elf')
COLLISION_LIB = os.path.join(
    'test', 'testfiles_for_unittests', 'lib_version_collision64.so')
ARM_ELF = os.path.join(
    'test', 'testfiles_for_unittests', 'simple_gcc.elf.arm')


def _open(path):
    return open(path, 'rb')


def _section(elf, cls):
    for section in elf.iter_sections():
        if isinstance(section, cls):
            return section
    return None


class TestVersionIdentity(unittest.TestCase):
    """ The resolved SymbolVersion objects must agree with the independent
        symbol / version listing produced by walking the versym, verdef and
        verneed sections separately.
    """
    def test_resolution_matches_independent_listing(self):
        with _open(VERSIONED_LIB) as f:
            elf = ELFFile(f)
            dynsym = elf.get_section_by_name('.dynsym')
            versym = _section(elf, GNUVerSymSection)
            verdef = _section(elf, GNUVerDefSection)
            verneed = _section(elf, GNUVerNeedSection)

            # Independent ground truth, built without using any of the new
            # resolution code, straight from the version sections.
            expected = {}
            for nsym in range(dynsym.num_symbols()):
                raw = versym.get_symbol(nsym).entry['ndx']
                if isinstance(raw, str) or raw >= 0xff00:
                    # Reserved entry (VER_NDX_LOCAL/GLOBAL/...): no name,
                    # no definition/dependency source.
                    expected[nsym] = ('special', raw)
                else:
                    hidden = bool(raw & 0x8000)
                    index = raw & 0x7fff
                    name = verdef.get_version_name(index)
                    if name is not None:
                        expected[nsym] = ('def', name, hidden, None)
                    else:
                        dependency = verneed.get_version_dependency(index)
                        self.assertIsNotNone(dependency)
                        expected[nsym] = ('need', dependency[1],
                                          hidden, dependency[0])

            for nsym, sym, symver in dynsym.iter_symbol_versions():
                exp = expected[nsym]
                if exp[0] == 'special':
                    self.assertTrue(symver.is_special)
                    self.assertIsNone(symver.name)
                    self.assertIsNone(symver.dependency)
                else:
                    kind, name, hidden, dependency = exp
                    self.assertEqual(symver.name, name)
                    self.assertEqual(symver.hidden, hidden)
                    self.assertEqual(symver.defined, kind == 'def')
                    self.assertEqual(symver.dependency, dependency)

    def test_default_and_hidden_definitions_kept_distinct(self):
        # lib_versioned64 has two definitions of 'function1':
        # a default VER_1.0 (raw 2) and a hidden VER_1.2 (raw 0x8004).
        with _open(VERSIONED_LIB) as f:
            elf = ELFFile(f)
            dynsym = elf.get_section_by_name('.dynsym')

            hidden = dynsym.get_symbol_version(15)
            default = dynsym.get_symbol_version(17)

            self.assertTrue(hidden.hidden)
            self.assertEqual(hidden.name, 'VER_1.2')
            self.assertTrue(hidden.defined)
            self.assertFalse(default.hidden)
            self.assertEqual(default.name, 'VER_1.0')
            self.assertNotEqual(hidden, default)

            # Name-only lookup must still return both, never merged.
            legacy = dynsym.get_symbol_by_name('function1')
            self.assertEqual(len(legacy), 2)
            self.assertEqual({s['st_value'] for s in legacy},
                             {0x990, 0x9a2})

            # Version name lookup disambiguates the two definitions.
            by_name = dynsym.get_symbol_by_name('function1',
                                                version='VER_1.2')
            self.assertEqual(len(by_name), 1)
            self.assertEqual(by_name[0]['st_value'], 0x9a2)

            # Raw versym index lookup treats the hidden bit as identity.
            by_raw = dynsym.get_symbol_by_name('function1', version=0x8004)
            self.assertEqual(len(by_raw), 1)
            self.assertEqual(by_raw[0]['st_value'], 0x9a2)
            by_default_raw = dynsym.get_symbol_by_name(
                'function1', version=2)
            self.assertEqual(len(by_default_raw), 1)
            self.assertEqual(by_default_raw[0]['st_value'], 0x990)

            # Full SymbolVersion identity lookup.
            by_identity = dynsym.get_symbol_by_name(
                'function1', version=hidden)
            self.assertEqual(len(by_identity), 1)
            self.assertEqual(by_identity[0]['st_value'], 0x9a2)

    def test_undefined_dependency_carries_source_file(self):
        with _open(VERSIONED_LIB) as f:
            elf = ELFFile(f)
            dynsym = elf.get_section_by_name('.dynsym')

            puts = dynsym.get_symbol_version(3)
            self.assertEqual(puts.name, 'GLIBC_2.2.5')
            self.assertFalse(puts.defined)
            self.assertEqual(puts.dependency, 'libc.so.6')
            self.assertFalse(puts.hidden)

            # The symbol itself is undefined in this object.
            sym = dynsym.get_symbol(3)
            self.assertEqual(sym['st_shndx'], 'SHN_UNDEF')

            # Two undefined symbols may share the same dependency version;
            # both are returned and both point at the same source file.
            for nsym in (3, 10):
                self.assertEqual(
                    dynsym.get_symbol_version(nsym).name, 'GLIBC_2.2.5')
            self.assertEqual(
                len(dynsym.get_symbol_by_name('puts',
                                              version='GLIBC_2.2.5')),
                1)

            gz = dynsym.get_symbol_version(7)
            self.assertEqual(gz.dependency, 'libz.so.1')
            self.assertEqual(gz.name, 'ZLIB_1.2.3.5')

    def test_string_name_collision_not_merged(self):
        # In lib_version_collision64 the symbol 'svc' exists twice:
        #   - an undefined dependency svc@MYVER_1 from libprovider.so
        #     (verneed index 3), and
        #   - a hidden local definition svc@MYVER_2 (raw 0x8002).
        # Separately, the MYVER_1 name string also appears as a version
        # *definition* elsewhere; identity must not collapse on the string.
        with _open(COLLISION_LIB) as f:
            elf = ELFFile(f)
            dynsym = elf.get_section_by_name('.dynsym')

            versions = {nsym: sv for nsym, _, sv
                        in dynsym.iter_symbol_versions()}
            undef = versions[1]
            hidden_def = versions[6]

            self.assertEqual(undef.name, 'MYVER_1')
            self.assertFalse(undef.defined)
            self.assertEqual(undef.dependency, 'libprovider.so')
            self.assertFalse(undef.hidden)

            self.assertEqual(hidden_def.name, 'MYVER_2')
            self.assertTrue(hidden_def.defined)
            self.assertTrue(hidden_def.hidden)
            self.assertIsNone(hidden_def.dependency)
            self.assertNotEqual(undef, hidden_def)

            # Legacy name lookup preserves the dependency *and* the
            # definition source.
            legacy = dynsym.get_symbol_by_name('svc')
            self.assertEqual(len(legacy), 2)
            self.assertEqual({s['st_shndx'] for s in legacy},
                             {'SHN_UNDEF', 15})

            # Name-string lookup only matches the dependency entry here.
            only_dep = dynsym.get_symbol_by_name(
                'svc', version='MYVER_1')
            self.assertEqual(len(only_dep), 1)
            self.assertEqual(only_dep[0]['st_shndx'], 'SHN_UNDEF')

            # Identity lookup cannot be spoofed by an equal name string.
            forged = SymbolVersion(
                raw_index=2, index=2, hidden=False, name='MYVER_1',
                defined=True, dependency=None, is_special=False)
            self.assertIsNone(
                dynsym.get_symbol_by_name('svc', version=forged))
            self.assertEqual(
                dynsym.get_symbol_by_name('svc', version=undef)[0][
                    'st_shndx'],
                'SHN_UNDEF')

    def test_special_versym_entries(self):
        with _open(VERSIONED_LIB) as f:
            elf = ELFFile(f)
            dynsym = elf.get_section_by_name('.dynsym')

            local = dynsym.get_symbol_version(0)
            global_ = dynsym.get_symbol_version(11)
            self.assertTrue(local.is_special)
            self.assertEqual(local.index, 0)
            self.assertTrue(global_.is_special)
            self.assertEqual(global_.index, 1)
            self.assertIsNone(local.name)
            self.assertIsNone(local.dependency)

    def test_solaris_versioning_keeps_raw_index(self):
        # Solaris-style versioning has no DT_VERSYM tag: the GNU hidden
        # bit (0x8000) must not be interpreted, so raw indices survive.
        solaris = os.path.join(
            'test', 'testfiles_for_unittests',
            'exe_solaris64_cc.elf')
        with _open(solaris) as f:
            elf = ELFFile(f)
            dynsym = elf.get_section_by_name('.dynsym')
            resolver = build_symbol_version_resolver(dynsym)
            self.assertFalse(resolver.gnu_mode)

            atexit = dynsym.get_symbol_version(4)
            self.assertEqual(atexit.name, 'SUNW_0.7')
            self.assertFalse(atexit.defined)
            self.assertEqual(atexit.dependency, 'libc.so.1')
            self.assertEqual(atexit.raw_index, 2)
            self.assertFalse(atexit.hidden)

            self.assertEqual(
                dynsym.get_symbol_by_name(
                    'atexit', version='SUNW_0.7')[0].name,
                'atexit')


class TestVersionlessBehavior(unittest.TestCase):
    """ Files and symbol tables without version information keep the
        historical behavior exactly.
    """
    def test_no_versym_section_returns_none(self):
        with _open(ARM_ELF) as f:
            elf = ELFFile(f)
            symtab = elf.get_section_by_name('.symtab')
            self.assertIsNone(build_symbol_version_resolver(symtab))
            for nsym in range(symtab.num_symbols()):
                self.assertIsNone(symtab.get_symbol_version(nsym))

    def test_legacy_lookup_unchanged_without_versions(self):
        with _open(ARM_ELF) as f:
            elf = ELFFile(f)
            symtab = elf.get_section_by_name('.symtab')
            mains = symtab.get_symbol_by_name('main')
            self.assertEqual(len(mains), 1)
            self.assertEqual(mains[0]['st_value'], 0x8068)
            self.assertIsNone(
                symtab.get_symbol_by_name('non-existent symbol'))
            self.assertIsNone(symtab.get_version_resolution_error())

    def test_version_argument_on_table_without_versions(self):
        # A version filter on a table without versym matches nothing:
        # every symbol is version-less, but no error is raised and the
        # historical no-argument lookup still works.
        with _open(ARM_ELF) as f:
            elf = ELFFile(f)
            symtab = elf.get_section_by_name('.symtab')
            self.assertIsNone(
                symtab.get_symbol_by_name('main', version='ANY_VER'))
            self.assertIsNone(
                symtab.get_symbol_by_name('main', version=1))
            self.assertEqual(
                len(symtab.get_symbol_by_name('main')), 1)

    def test_legacy_lookup_unchanged_in_versioned_file(self):
        with _open(VERSIONED_LIB) as f:
            elf = ELFFile(f)
            dynsym = elf.get_section_by_name('.dynsym')
            # No version argument: every same-named symbol is returned.
            self.assertEqual(
                len(dynsym.get_symbol_by_name('function1')), 2)
            self.assertIsNone(dynsym.get_symbol_by_name('missing_symbol'))


def _mutate(path, mutations):
    """ Return a BytesIO copy of the ELF at path with (offset, bytes)
        byte mutations applied.
    """
    with open(path, 'rb') as f:
        data = bytearray(f.read())
    for offset, value in mutations:
        data[offset:offset + len(value)] = value
    return io.BytesIO(bytes(data))


class TestCorruptionAndStateLifecycle(unittest.TestCase):
    """ A missing or corrupt version table entry must only affect the
        symbols that need it: the first failure is retained while confirmed
        candidates survive, later symbols keep resolving, and state never
        leaks into another object file.
    """
    def _offsets(self, elf, section_name):
        section = elf.get_section_by_name(section_name)
        return section['sh_offset'], section['sh_size']

    def test_dangling_versym_index_isolated_per_symbol(self):
        # Point the versym entry of symbol #3 (puts, index 5) at a version
        # table row that does not exist. Only symbol #3 must fail.
        with _open(VERSIONED_LIB) as f:
            good = ELFFile(f)
            versym_off, _ = self._offsets(good, '.gnu.version')
        stream = _mutate(VERSIONED_LIB, [
            (versym_off + 3 * 2, b'\xff\x02')])  # raw 0x02ff

        elf = ELFFile(stream)
        dynsym = elf.get_section_by_name('.dynsym')

        # The damaged symbol raises, and the first error is recorded.
        with self.assertRaises(ELFError):
            dynsym.get_symbol_version(3)
        nsym, first_error = dynsym.get_version_resolution_error()
        self.assertEqual(nsym, 3)
        self.assertIsInstance(first_error, ELFError)

        # Other symbols are unaffected: definitions and other dependencies
        # still resolve (no state poisoning).
        self.assertEqual(
            dynsym.get_symbol_version(17).name, 'VER_1.0')
        self.assertEqual(
            dynsym.get_symbol_version(7).dependency, 'libz.so.1')

        # Name lookup involving the broken symbol still returns every
        # confirmed candidate; the broken one is skipped, not fatal.
        # 'function1' does not touch symbol #3, so it resolves fully.
        f1 = dynsym.get_symbol_by_name('function1', version='VER_1.0')
        self.assertEqual(len(f1), 1)

        # iter_symbol_versions skips the broken symbol instead of aborting.
        seen = [nsym for nsym, _, sv in dynsym.iter_symbol_versions()
                if sv is not None]
        self.assertNotIn(3, seen)
        self.assertIn(17, seen)

    def test_corrupt_verneed_does_not_poison_definitions(self):
        # Corrupt the verneed section's first Verneed header so walking it
        # fails. Dependency symbols fail, but verdef-based definitions keep
        # resolving independently because the two tables are separate.
        with _open(VERSIONED_LIB) as f:
            good = ELFFile(f)
            verneed_section = good.get_section_by_name('.gnu.version_r')
            verneed_off = verneed_section['sh_offset']
            verneed_size = verneed_section['sh_size']

            # Zero the whole verneed section: its entries can no longer be
            # parsed into valid version dependencies.
            f.seek(0)
            data = bytearray(f.read())
        data[verneed_off:verneed_off + verneed_size] = b'\x00' * verneed_size
        stream = io.BytesIO(bytes(data))

        elf = ELFFile(stream)
        dynsym = elf.get_section_by_name('.dynsym')

        # A dependency symbol (puts, index 5) fails.
        with self.assertRaises(ELFError):
            dynsym.get_symbol_version(3)

        # Definition-based symbols still resolve: separate table, separate
        # cache, no pollution.
        hidden = dynsym.get_symbol_version(15)
        self.assertEqual(hidden.name, 'VER_1.2')
        self.assertTrue(hidden.hidden)
        default = dynsym.get_symbol_version(17)
        self.assertEqual(default.name, 'VER_1.0')
        self.assertTrue(
            dynsym.get_symbol_by_name('function2', version='VER_1.1'))

        # First error retained on the section, pointing at puts.
        self.assertEqual(dynsym.get_version_resolution_error()[0], 3)

    def test_corrupt_versym_entry_does_not_poison_neighbors(self):
        # Truncate the versym section by shrinking its header size: the
        # last symbol loses its entry while the preceding ones stay valid.
        with _open(VERSIONED_LIB) as f:
            good = ELFFile(f)
            versym = good.get_section_by_name('.gnu.version')
            shoff = good['e_shoff']
            versym_index = None
            for i, section in enumerate(good.iter_sections()):
                if isinstance(section, GNUVerSymSection):
                    versym_index = i
            self.assertIsNotNone(versym_index)
            # sh_size is at offset 32 in both 32/64-bit section headers.
            size_field = shoff + versym_index * good['e_shentsize'] + 32
            original_size = versym['sh_size']

        stream = _mutate(VERSIONED_LIB, [
            (size_field, (original_size - 2).to_bytes(8, 'little'))])
        elf = ELFFile(stream)
        dynsym = elf.get_section_by_name('.dynsym')

        # The last symbol (23) now has no versym entry: treated as having
        # no version, not as an error.
        self.assertIsNone(dynsym.get_symbol_version(23))
        # Earlier symbols still resolve.
        self.assertEqual(
            dynsym.get_symbol_version(17).name, 'VER_1.0')

    def test_state_isolated_between_files(self):
        # Damage one file; a freshly opened file must have completely clean
        # resolution state.
        with _open(VERSIONED_LIB) as f:
            good = ELFFile(f)
            versym_off, _ = self._offsets(good, '.gnu.version')
        stream = _mutate(VERSIONED_LIB, [
            (versym_off + 3 * 2, b'\xff\x02')])

        damaged = ELFFile(stream)
        damaged_dynsym = damaged.get_section_by_name('.dynsym')
        with self.assertRaises(ELFError):
            damaged_dynsym.get_symbol_version(3)
        self.assertIsNotNone(
            damaged_dynsym.get_version_resolution_error())

        # Independent open of the same on-disk file: no shared state.
        with _open(VERSIONED_LIB) as f2:
            fresh = ELFFile(f2)
            fresh_dynsym = fresh.get_section_by_name('.dynsym')
            puts = fresh_dynsym.get_symbol_version(3)
            self.assertEqual(puts.name, 'GLIBC_2.2.5')
            self.assertIsNone(
                fresh_dynsym.get_version_resolution_error())

    def test_state_isolated_between_symbol_tables(self):
        # The .symtab and .dynsym tables of one file must not share
        # resolver state.
        with _open(VERSIONED_LIB) as f:
            elf = ELFFile(f)
            dynsym = elf.get_section_by_name('.dynsym')
            symtab = elf.get_section_by_name('.symtab')

            self.assertIsNotNone(
                build_symbol_version_resolver(dynsym))
            self.assertIsNone(
                build_symbol_version_resolver(symtab))
            self.assertIsNone(symtab.get_symbol_version(0))
            self.assertIsNone(symtab.get_version_resolution_error())

    def test_resolver_cache_does_not_cache_failures(self):
        # Repeated attempts at the same broken symbol must keep raising,
        # and must not turn into a cached None/wrong answer.
        with _open(VERSIONED_LIB) as f:
            good = ELFFile(f)
            versym_off, _ = self._offsets(good, '.gnu.version')
        stream = _mutate(VERSIONED_LIB, [
            (versym_off + 5 * 2, b'\xff\x02')])

        elf = ELFFile(stream)
        dynsym = elf.get_section_by_name('.dynsym')
        for _ in range(3):
            with self.assertRaises(ELFError):
                dynsym.get_symbol_version(5)
        # The error is recorded once (first failure), symbol index kept.
        self.assertEqual(dynsym.get_version_resolution_error()[0], 5)
        # Good symbols still cached and correct.
        self.assertEqual(
            dynsym.get_symbol_version(17).name, 'VER_1.0')


class TestSymbolVersionValueSemantics(unittest.TestCase):
    def test_equality_and_hash(self):
        a = SymbolVersion(0x8004, 4, True, 'V2', True, None, False)
        b = SymbolVersion(0x8004, 4, True, 'V2', True, None, False)
        c = SymbolVersion(0x4, 4, False, 'V2', True, None, False)
        self.assertEqual(a, b)
        self.assertEqual(hash(a), hash(b))
        self.assertNotEqual(a, c)
        self.assertEqual(len({a, b, c}), 2)
        self.assertNotEqual(a, 'V2')

    def test_repr_is_informative(self):
        sv = SymbolVersion(5, 5, False, 'GLIBC_2.2.5', False,
                           'libc.so.6', False)
        self.assertIn('GLIBC_2.2.5', repr(sv))
        self.assertIn('libc.so.6', repr(sv))


if __name__ == '__main__':
    unittest.main()
