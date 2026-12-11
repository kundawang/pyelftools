#------------------------------------------------------------------------------
# elftools: elf/gnuversions.py
#
# ELF sections
#
# Yann Rouillard (yann@pleiades.fr.eu.org)
# This code is in the public domain
#------------------------------------------------------------------------------
from ..construct import CString
from ..common.utils import struct_parse, elf_assert
from ..common.exceptions import ELFError
from .constants import VERSYM
from .enums import ENUM_VERSYM
from .sections import Section, Symbol


class SymbolVersion(object):
    """ Version information attached to a single dynamic symbol.

        This is an identity-aware, immutable value object. Two
        SymbolVersion objects are equal only when they refer to the very
        same version table entry (same stripped version index *and* same
        hidden flag, with the same source), so a default and a hidden
        (non-default) definition of a symbol, or a local definition and
        an undefined dependency that happen to share a version name
        string, are never merged together.

        Useful attributes:
        - raw_index: the versym value exactly as stored in the file,
          including the hidden bit (e.g. 0x8004 for a hidden version).
        - index: the version table index with the hidden bit stripped.
        - hidden: True for a hidden (non-default) version definition.
        - name: the version name (e.g. 'GLIBC_2.2.5', 'VER_1.0'), or
          None for the special VER_NDX_LOCAL / VER_NDX_GLOBAL entries.
        - defined: True when the index resolves to a version definition
          of this object, False when it resolves to a version needed
          (undefined dependency), None for special entries.
        - dependency: for an undefined dependency, the name of the source
          file recorded in the version needed table (e.g. 'libc.so.6');
          None for definitions and special entries.
        - is_special: True for the reserved VER_NDX_LOCAL,
          VER_NDX_GLOBAL, VER_NDX_LORESERVE and VER_NDX_ELIMINATE
          entries, which do not reference any version table row.
    """
    def __init__(self, raw_index, index, hidden, name, defined,
                 dependency, is_special):
        self.raw_index = raw_index
        self.index = index
        self.hidden = hidden
        self.name = name
        self.defined = defined
        self.dependency = dependency
        self.is_special = is_special

    @property
    def is_default_version(self):
        """ True for a named, non-hidden version definition or dependency.
        """
        return self.name is not None and not self.hidden

    def __eq__(self, other):
        if not isinstance(other, SymbolVersion):
            return NotImplemented
        return (self.raw_index == other.raw_index
                and self.index == other.index
                and self.hidden == other.hidden
                and self.name == other.name
                and self.defined == other.defined
                and self.dependency == other.dependency
                and self.is_special == other.is_special)

    def __ne__(self, other):
        result = self.__eq__(other)
        if result is NotImplemented:
            return result
        return not result

    def __hash__(self):
        return hash((self.raw_index, self.index, self.hidden, self.name,
                     self.defined, self.dependency, self.is_special))

    def __repr__(self):
        return ('SymbolVersion(raw_index=%#x, index=%#r, hidden=%r, '
                'name=%r, defined=%r, dependency=%r, is_special=%r)' % (
                    self.raw_index, self.index, self.hidden, self.name,
                    self.defined, self.dependency, self.is_special))


class SymbolVersionResolver(object):
    """ Resolves versym indices of one symbol table into SymbolVersion
        objects, using the ELF file's version definition / version needed
        sections.

        All state is local to one resolver instance, which itself is tied
        to one symbol table of one ELFFile. A failure while resolving one
        symbol's version is raised to the caller and cached nowhere, so it
        can never poison the resolution of another symbol or of a symbol in
        another object file. Successfully resolved entries are cached to
        avoid re-parsing the version tables.
    """
    def __init__(self, elffile, versym_section, verdef_section,
                 verneed_section, gnu_mode):
        self.elffile = elffile
        self.versym = versym_section
        self.verdef = verdef_section
        self.verneed = verneed_section
        # In GNU versioning mode the top bit of the versym index marks
        # hidden versions; Solaris versioning has no such bit.
        self.gnu_mode = gnu_mode
        self._cache = {}

    def resolve(self, nsym):
        """ Resolve the version of symbol #nsym of the associated table.

            Return a SymbolVersion, or None when the symbol has no versym
            entry (no version information at all). Raise ELFError if the
            version information is missing or corrupt for this symbol.
        """
        if nsym in self._cache:
            return self._cache[nsym]

        if nsym >= self.versym.num_symbols():
            # A versym table shorter than its symbol table simply means
            # that the trailing symbols carry no version information.
            return None

        # Parsing the versym entry may raise ELFParseError; let it
        # propagate to the caller, which is responsible for isolation.
        entry = self.versym.get_symbol(nsym)
        raw_index = entry.entry['ndx']

        if isinstance(raw_index, str):
            # Named enum values: VER_NDX_LOCAL, VER_NDX_GLOBAL,
            # VER_NDX_LORESERVE, VER_NDX_ELIMINATE.
            value = ENUM_VERSYM[raw_index]
            result = SymbolVersion(
                raw_index=value, index=value, hidden=False, name=None,
                defined=None, dependency=None, is_special=True)
        elif raw_index >= VERSYM.VER_NDX_LORESERVE:
            # Reserved indices that were not given an enum name.
            result = SymbolVersion(
                raw_index=raw_index, index=raw_index, hidden=False,
                name=None, defined=None, dependency=None, is_special=True)
        else:
            result = self._resolve_named_version(raw_index)

        self._cache[nsym] = result
        return result

    def _resolve_named_version(self, raw_index):
        """ Resolve a regular, table-referencing versym index.
        """
        hidden = False
        index = raw_index
        if self.gnu_mode and raw_index & VERSYM.VER_NDX_HIDDEN:
            hidden = True
            index = raw_index & VERSYM.VER_NDX_MASK

        if self.verdef is not None:
            name = self.verdef.get_version_name(index)
            if name is not None:
                return SymbolVersion(
                    raw_index=raw_index, index=index, hidden=hidden,
                    name=name, defined=True, dependency=None,
                    is_special=False)

        if self.verneed is not None:
            dependency = self.verneed.get_version_dependency(index)
            if dependency is not None:
                filename, name = dependency
                return SymbolVersion(
                    raw_index=raw_index, index=index, hidden=hidden,
                    name=name, defined=False, dependency=filename,
                    is_special=False)

        raise ELFError(
            'versym index %d (raw %#x) does not match any version '
            'definition or dependency entry' % (index, raw_index))


def build_symbol_version_resolver(symboltable_section):
    """ Build a SymbolVersionResolver for the given symbol table section,
        or return None if the ELF file has no versym section associated
        with it. In that case symbol lookups keep their version-less
        behavior.
    """
    elffile = symboltable_section.elffile
    versym_section = None
    verdef_section = None
    verneed_section = None

    for section in elffile.iter_sections():
        if isinstance(section, GNUVerSymSection):
            # A versym section is linked (sh_link) to the symbol table it
            # describes. Section objects are created on demand, so compare
            # them through their parsed headers.
            if elffile.get_section(section['sh_link']) == symboltable_section:
                versym_section = section
        elif isinstance(section, GNUVerDefSection):
            verdef_section = section
        elif isinstance(section, GNUVerNeedSection):
            verneed_section = section

    if versym_section is None:
        return None

    return SymbolVersionResolver(
        elffile, versym_section, verdef_section, verneed_section,
        gnu_mode=_detect_gnu_versioning(elffile))


def _detect_gnu_versioning(elffile):
    """ Return True when the file uses GNU symbol versioning, i.e. its
        dynamic section carries a DT_VERSYM tag. Files that only have
        verdef/verneed sections use the Solaris variant, where the versym
        hidden bit does not exist.
    """
    # Imported lazily to avoid an import cycle between the elf submodules.
    from .dynamic import DynamicSection

    for section in elffile.iter_sections():
        if isinstance(section, DynamicSection):
            for tag in section.iter_tags():
                if tag['d_tag'] == 'DT_VERSYM':
                    return True
    return False


class Version(object):
    """ Version object - representing a version definition or dependency
        entry from a "Version Needed" or a "Version Dependency" table section.

        This kind of entry contains a pointer to an array of auxiliary entries
        that store the information about version names or dependencies.
        These entries are not stored in this object and should be accessed
        through the appropriate method of a section object which will return
        an iterator of VersionAuxiliary objects.

        Similarly to Section objects, allows dictionary-like access to
        verdef/verneed entry
    """
    def __init__(self, entry, name=None):
        self.entry = entry
        self.name = name

    def __getitem__(self, name):
        """ Implement dict-like access to entry
        """
        return self.entry[name]


class VersionAuxiliary(object):
    """ Version Auxiliary object - representing an auxiliary entry of a version
        definition or dependency entry

        Similarly to Section objects, allows dictionary-like access to the
        verdaux/vernaux entry
    """
    def __init__(self, entry, name):
        self.entry = entry
        self.name = name

    def __getitem__(self, name):
        """ Implement dict-like access to entries
        """
        return self.entry[name]


class GNUVersionSection(Section):
    """ Common ancestor class for ELF SUNW|GNU Version Needed/Dependency
        sections class which contains shareable code
    """

    def __init__(self, header, name, elffile, stringtable,
                 field_prefix, version_struct, version_auxiliaries_struct):
        super(GNUVersionSection, self).__init__(header, name, elffile)
        self.stringtable = stringtable
        self.field_prefix = field_prefix
        self.version_struct = version_struct
        self.version_auxiliaries_struct = version_auxiliaries_struct

    def num_versions(self):
        """ Number of version entries in the section
        """
        return self['sh_info']

    def _field_name(self, name, auxiliary=False):
        """ Return the real field's name of version or a version auxiliary
            entry
        """
        middle = 'a_' if auxiliary else '_'
        return self.field_prefix + middle + name

    def _iter_version_auxiliaries(self, entry_offset, count):
        """ Yield all auxiliary entries of a version entry
        """
        name_field = self._field_name('name', auxiliary=True)
        next_field = self._field_name('next', auxiliary=True)

        for _ in range(count):
            entry = struct_parse(
                        self.version_auxiliaries_struct,
                        self.stream,
                        stream_pos=entry_offset)

            name = self.stringtable.get_string(entry[name_field])
            version_aux = VersionAuxiliary(entry, name)
            yield version_aux

            entry_offset += entry[next_field]

    def iter_versions(self):
        """ Yield all the version entries in the section
            Each time it returns the main version structure
            and an iterator to walk through its auxiliaries entries
        """
        aux_field = self._field_name('aux')
        count_field = self._field_name('cnt')
        next_field = self._field_name('next')

        entry_offset = self['sh_offset']
        for _ in range(self.num_versions()):
            entry = struct_parse(
                self.version_struct,
                self.stream,
                stream_pos=entry_offset)

            elf_assert(entry[count_field] > 0,
                'Expected number of version auxiliary entries (%s) to be > 0'
                'for the following version entry: %s' % (
                    count_field, str(entry)))

            version = Version(entry)
            aux_entries_offset = entry_offset + entry[aux_field]
            version_auxiliaries_iter = self._iter_version_auxiliaries(
                    aux_entries_offset, entry[count_field])

            yield version, version_auxiliaries_iter

            entry_offset += entry[next_field]


class GNUVerNeedSection(GNUVersionSection):
    """ ELF SUNW or GNU Version Needed table section.
        Has an associated StringTableSection that's passed in the constructor.
    """
    def __init__(self, header, name, elffile, stringtable):
        super(GNUVerNeedSection, self).__init__(
                header, name, elffile, stringtable, 'vn',
                elffile.structs.Elf_Verneed, elffile.structs.Elf_Vernaux)
        self._has_indexes = None

    def has_indexes(self):
        """ Return True if at least one version definition entry has an index
            that is stored in the vna_other field.
            This information is used for symbol versioning
        """
        if self._has_indexes is None:
            self._has_indexes = False
            for _, vernaux_iter in self.iter_versions():
                for vernaux in vernaux_iter:
                    if vernaux['vna_other']:
                        self._has_indexes = True
                        break

        return self._has_indexes

    def iter_versions(self):
        for verneed, vernaux in super(GNUVerNeedSection, self).iter_versions():
            verneed.name = self.stringtable.get_string(verneed['vn_file'])
            yield verneed, vernaux

    def get_version(self, index):
        """ Get the version information located at index #n in the table
            Return boths the verneed structure and the vernaux structure
            that contains the name of the version
        """
        for verneed, vernaux_iter in self.iter_versions():
            for vernaux in vernaux_iter:
                if vernaux['vna_other'] == index:
                    return verneed, vernaux

        return None

    def get_version_dependency(self, index):
        """ Look up the (source file, version name) pair associated with
            the given version index, or None when no needed version uses
            this index.

            The mapping is built once and cached; building it walks the
            section and therefore raises ELFParseError when the table is
            corrupt. The cache only stores fully successful results.
        """
        if not hasattr(self, '_index_to_dependency'):
            index_to_dependency = {}
            for verneed, vernaux_iter in self.iter_versions():
                source_file = verneed.name
                for vernaux in vernaux_iter:
                    index_to_dependency[vernaux['vna_other']] = (
                        source_file, vernaux.name)
            self._index_to_dependency = index_to_dependency
        return self._index_to_dependency.get(index)


class GNUVerDefSection(GNUVersionSection):
    """ ELF SUNW or GNU Version Definition table section.
        Has an associated StringTableSection that's passed in the constructor.
    """
    def __init__(self, header, name, elffile, stringtable):
        super(GNUVerDefSection, self).__init__(
                header, name, elffile, stringtable, 'vd',
                elffile.structs.Elf_Verdef, elffile.structs.Elf_Verdaux)

    def get_version(self, index):
        """ Get the version information located at index #n in the table
            Return boths the verdef structure and an iterator to retrieve
            both the version names and dependencies in the form of
            verdaux entries
        """
        for verdef, verdaux_iter in self.iter_versions():
            if verdef['vd_ndx'] == index:
                return verdef, verdaux_iter

        return None

    def get_version_name(self, index):
        """ Look up the name of the version definition at the given
            version index, or None when no definition uses this index.
            Only the first verdaux entry (the version's own name) is used;
            further entries are parent versions.

            The mapping is built once and cached; building it walks the
            section and therefore raises ELFParseError when the table is
            corrupt. The cache only stores fully successful results.
        """
        if not hasattr(self, '_index_to_name'):
            index_to_name = {}
            for verdef, verdaux_iter in self.iter_versions():
                index_to_name[verdef['vd_ndx']] = next(verdaux_iter).name
            self._index_to_name = index_to_name
        return self._index_to_name.get(index)


class GNUVerSymSection(Section):
    """ ELF SUNW or GNU Versym table section.
        Has an associated SymbolTableSection that's passed in the constructor.
    """
    def __init__(self, header, name, elffile, symboltable):
        super(GNUVerSymSection, self).__init__(header, name, elffile)
        self.symboltable = symboltable

    def num_symbols(self):
        """ Number of symbols in the table
        """
        return self['sh_size'] // self['sh_entsize']

    def get_symbol(self, n):
        """ Get the symbol at index #n from the table (Symbol object)
            It begins at 1 and not 0 since the first entry is used to
            store the current version of the syminfo table
        """
        # Grab the symbol's entry from the stream
        entry_offset = self['sh_offset'] + n * self['sh_entsize']
        entry = struct_parse(
            self.structs.Elf_Versym,
            self.stream,
            stream_pos=entry_offset)
        # Find the symbol name in the associated symbol table
        name = self.symboltable.get_symbol(n).name
        return Symbol(entry, name)

    def iter_symbols(self):
        """ Yield all the symbols in the table
        """
        for i in range(self.num_symbols()):
            yield self.get_symbol(i)
