#-------------------------------------------------------------------------------
# elftools: elf/sections.py
#
# ELF sections
#
# Eli Bendersky (eliben@gmail.com)
# This code is in the public domain
#-------------------------------------------------------------------------------
from ..common.exceptions import ELFCompressionError, ELFParseError
from ..common.utils import struct_parse, elf_assert, parse_cstring_from_stream
from collections import defaultdict
from .constants import SH_FLAGS
from .notes import iter_notes

import zlib


class Section(object):
    """ Base class for ELF sections. Also used for all sections types that have
        no special functionality.

        Allows dictionary-like access to the section header. For example:
         > sec = Section(...)
         > sec['sh_type']  # section type
    """
    def __init__(self, header, name, elffile):
        self.header = header
        self.name = name
        self.elffile = elffile
        self.stream = self.elffile.stream
        self.structs = self.elffile.structs
        self._compressed = header['sh_flags'] & SH_FLAGS.SHF_COMPRESSED

        if self.compressed:
            # Read the compression header now to know about the size/alignment
            # of the decompressed data.
            header = struct_parse(self.structs.Elf_Chdr,
                                  self.stream,
                                  stream_pos=self['sh_offset'])
            self._compression_type = header['ch_type']
            self._decompressed_size = header['ch_size']
            self._decompressed_align = header['ch_addralign']
        else:
            self._decompressed_size = header['sh_size']
            self._decompressed_align = header['sh_addralign']

    @property
    def compressed(self):
        """ Is this section compressed?
        """
        return self._compressed

    @property
    def data_size(self):
        """ Return the logical size for this section's data.

        This can be different from the .sh_size header field when the section
        is compressed.
        """
        return self._decompressed_size

    @property
    def data_alignment(self):
        """ Return the logical alignment for this section's data.

        This can be different from the .sh_addralign header field when the
        section is compressed.
        """
        return self._decompressed_align

    def data(self):
        """ The section data from the file.

        Note that data is decompressed if the stored section data is
        compressed.
        """
        # If this section is compressed, deflate it
        if self.compressed:
            c_type = self._compression_type
            if c_type == 'ELFCOMPRESS_ZLIB':
                # Read the data to decompress starting right after the
                # compression header until the end of the section.
                hdr_size = self.structs.Elf_Chdr.sizeof()
                self.stream.seek(self['sh_offset'] + hdr_size)
                compressed = self.stream.read(self['sh_size'] - hdr_size)

                decomp = zlib.decompressobj()
                result = decomp.decompress(compressed, self.data_size)
            else:
                raise ELFCompressionError(
                    'Unknown compression type: {:#0x}'.format(c_type)
                )

            if len(result) != self._decompressed_size:
                raise ELFCompressionError(
                    'Decompressed data is {} bytes long, should be {} bytes'
                    ' long'.format(len(result), self._decompressed_size)
                )
        else:
            self.stream.seek(self['sh_offset'])
            result = self.stream.read(self._decompressed_size)

        return result

    def is_null(self):
        """ Is this a null section?
        """
        return False

    def __getitem__(self, name):
        """ Implement dict-like access to header entries
        """
        return self.header[name]

    def __eq__(self, other):
        try:
            return self.header == other.header
        except AttributeError:
            return False

    def __hash__(self):
        return hash(self.header)


class NullSection(Section):
    """ ELF NULL section
    """
    def is_null(self):
        return True


class StringTableSection(Section):
    """ ELF string table section.
    """
    def get_string(self, offset):
        """ Get the string stored at the given offset in this string table.
        """
        table_offset = self['sh_offset']
        s = parse_cstring_from_stream(self.stream, table_offset + offset)
        return s.decode('utf-8') if s else ''


class SymbolTableSection(Section):
    """ ELF symbol table section. Has an associated StringTableSection that's
        passed in the constructor.

        Enumeration preserves the identity of every table entry: the symbols
        yielded by :meth:`iter_symbols` (and returned by :meth:`get_symbol`)
        carry their zero-based table index in ``Symbol.index`` and are emitted
        in the original file order, so equal names, aliases and symbols that
        share an address never collapse into one mapping entry.

        Symbol names are decoded per entry. A name whose bytes are not valid
        UTF-8 (or that cannot be read as a NUL-terminated string) only affects
        that one symbol: the symbol is still yielded at its original index with
        its entry fields intact, while ``Symbol.name_error`` and
        ``Symbol.name_bytes`` expose the failure and the exact bytes. The
        outcome of each index is resolved at most once and memoized on this
        section; later enumeration and retries reuse the recorded, confirmed
        result instead of re-decoding or overwriting it with a guessed name.
        All state lives on the section instance, so it never leaks to another
        symbol table or another ELF file.
    """
    def __init__(self, header, name, elffile, stringtable):
        super(SymbolTableSection, self).__init__(header, name, elffile)
        self.stringtable = stringtable
        elf_assert(self['sh_entsize'] > 0,
                'Expected entry size of section %r to be > 0' % name)
        elf_assert(self['sh_size'] % self['sh_entsize'] == 0,
                'Expected section size to be a multiple of entry size in section %r' % name)
        # Name to the *list* of indices carrying that confirmed name. The
        # value is always a list, so duplicate definitions, aliases and
        # repeated names at different indices are all retained. Symbols with
        # an unconfirmed (bad) name are never inserted under a guessed key.
        self._symbol_name_map = None
        # index -> (display_name, name_bytes, name_error). One resolution
        # record per table index; records are append-only and never replaced.
        self._name_records = {}
        # (index, error) of the first bad name encountered, smallest index
        # wins even if a later index was resolved first by a direct get_symbol.
        self._first_name_error = None

    def num_symbols(self):
        """ Number of symbols in the table
        """
        return self['sh_size'] // self['sh_entsize']

    def get_symbol(self, n):
        """ Get the symbol at index #n from the table (Symbol object)

        The returned symbol has ``index`` set to *n*. Name decoding failures
        are attached to the symbol (``name_error``/``name_bytes``) rather than
        raised, so a bad name at one index does not prevent reading the rest
        of the table.
        """
        num = self.num_symbols()
        if n < 0 or n >= num:
            raise ELFParseError(
                'Symbol index %r out of range for section %r that has %d '
                'symbol%s' % (n, self.name, num, '' if num == 1 else 's'))
        # Grab the symbol's entry from the stream
        entry_offset = self['sh_offset'] + n * self['sh_entsize']
        entry = struct_parse(
            self.structs.Elf_Sym,
            self.stream,
            stream_pos=entry_offset)
        # Resolve the symbol name in the associated string table. The record
        # is memoized by index, so repeated calls/retries see the same result.
        name, name_bytes, name_error = self._resolve_name(entry['st_name'], n)
        return Symbol(entry, name, index=n,
                     name_bytes=name_bytes, name_error=name_error)

    def get_symbol_by_name(self, name):
        """ Get a symbol(s) by name. Return None if no symbol by the given name
            exists.

        Every symbol whose name was confirmed by strict UTF-8 decoding and
        equals *name* is returned, in original file order; each result keeps
        its table index in ``Symbol.index``. In particular, repeated names
        (multiple definitions) and the empty name are returned as separate
        candidates - they are never merged into a single symbol. A symbol
        with a bad name is not reachable through this lookup because it has no
        confirmed name.
        """
        # The first time this method is called, construct a name to number
        # mapping. The map build runs through the same per-index path as
        # enumeration, so a bad name cannot abort or partially poison it.
        if self._symbol_name_map is None:
            self._symbol_name_map = self._build_name_map()
        symnums = self._symbol_name_map.get(name)
        return [self.get_symbol(i) for i in symnums] if symnums else None

    def get_first_symbol_by_name(self, name):
        """ Convenience entry returning the first (lowest-index) symbol with
            the given confirmed name, or None when there is no such symbol.

        This is a thin wrapper around :meth:`get_symbol_by_name`; it uses the
        same index-preserving mapping and does not advance or consume the
        :meth:`iter_symbols` generator, so calling it - even repeatedly and
        interleaved with enumeration - cannot change enumeration identity or
        order.
        """
        symbols = self.get_symbol_by_name(name)
        return symbols[0] if symbols else None

    def first_name_error(self):
        """ Return the ``(index, error)`` pair for the first symbol name that
            could not be decoded, or None when all names are valid.

        The first failure is retained for the lifetime of this section object;
        later enumeration and retries do not clear or overwrite it.
        """
        return self._first_name_error

    def iter_symbols(self):
        """ Yield all the symbols in the table, in original file order.

        Each yielded :class:`Symbol` carries its table index in ``index``.
        A bad name is reported on that symbol via ``name_error`` and does not
        interrupt the iteration.
        """
        for i in range(self.num_symbols()):
            yield self.get_symbol(i)

    def iter_symbols_with_index(self):
        """ Yield ``(index, symbol)`` pairs for every symbol, in file order.

        This is the explicit index-identity form of :meth:`iter_symbols`; the
        index is the symbol's position in the independent symbol table and is
        identical to ``symbol.index``.
        """
        for symbol in self.iter_symbols():
            yield symbol.index, symbol

    def _build_name_map(self):
        """ Build the confirmed-name -> [indices] mapping in file order.

        Returns a fresh mapping; the caller publishes it only after the full
        scan succeeds, so a failure mid-scan leaves the previous state (or
        None) intact and a retry starts from a clean build.
        """
        name_map = defaultdict(list)
        for i in range(self.num_symbols()):
            symbol = self.get_symbol(i)
            if symbol.name_error is None:
                name_map[symbol.name].append(i)
        return name_map

    def _resolve_name(self, st_name, index):
        """ Resolve the name of symbol *index* at string-table offset
            *st_name*.

        Returns a ``(display_name, name_bytes, name_error)`` record. The record
        is cached per index and never recomputed: a valid name is the exact
        decoded string, while a bad name keeps its raw bytes and decode error
        and gets a deterministic replacement rendering for display only - no
        guessed name is ever committed.
        """
        if index in self._name_records:
            return self._name_records[index]

        raw = parse_cstring_from_stream(
            self.stringtable.stream,
            self.stringtable['sh_offset'] + st_name)

        name_error = None
        if raw is None:
            # No NUL terminator was found before the stream ended (an
            # out-of-table offset or a truncated string). Keep the historical
            # empty-string display behavior, but record the item as bad rather
            # than inventing a name for it.
            display_name = ''
            name_bytes = None
            name_error = ELFParseError(
                'Symbol at index %d (st_name=%d) in section %r has a name '
                'that is not NUL-terminated in its string table'
                % (index, st_name, self.name))
        else:
            name_bytes = raw
            try:
                display_name = raw.decode('utf-8')
            except UnicodeDecodeError as exc:
                name_error = exc
                # Lossy rendering for callers that only want a str; the
                # authoritative bytes/error stay on the Symbol.
                display_name = raw.decode('utf-8', errors='replace')

        record = (display_name, name_bytes, name_error)
        self._name_records[index] = record
        if name_error is not None:
            first = self._first_name_error
            if first is None or index < first[0]:
                self._first_name_error = (index, name_error)
        return record


class Symbol(object):
    """ Symbol object - representing a single symbol entry from a symbol table
        section.

        Similarly to Section objects, allows dictionary-like access to the
        symbol entry.

        For symbols from :class:`SymbolTableSection`, ``index`` is the symbol's
        zero-based index in that table and is stable across repeated
        enumerations. ``name_bytes`` is the exact raw name bytes (without the
        terminating NUL) and ``name_error`` is non-None when the name could not
        be decoded as UTF-8; in that case ``name`` is a replacement-decoded
        display string and :attr:`bad_name` is True.
    """
    def __init__(self, entry, name, index=None, name_bytes=None,
                 name_error=None):
        self.entry = entry
        self.name = name
        self.index = index
        self.name_bytes = name_bytes
        self.name_error = name_error

    @property
    def bad_name(self):
        """ True if this symbol's name bytes failed strict decoding.
        """
        return self.name_error is not None

    def __getitem__(self, name):
        """ Implement dict-like access to entries
        """
        return self.entry[name]

    def __repr__(self):
        value = self.entry.get('st_value') if hasattr(self.entry, 'get') else None
        return '<Symbol index=%r name=%r value=%#x>' % (
            self.index, self.name, value if value is not None else 0)



class SUNWSyminfoTableSection(Section):
    """ ELF .SUNW Syminfo table section.
        Has an associated SymbolTableSection that's passed in the constructor.
    """
    def __init__(self, header, name, elffile, symboltable):
        super(SUNWSyminfoTableSection, self).__init__(header, name, elffile)
        self.symboltable = symboltable

    def num_symbols(self):
        """ Number of symbols in the table
        """
        return self['sh_size'] // self['sh_entsize'] - 1

    def get_symbol(self, n):
        """ Get the symbol at index #n from the table (Symbol object).
            It begins at 1 and not 0 since the first entry is used to
            store the current version of the syminfo table.
        """
        # Grab the symbol's entry from the stream
        entry_offset = self['sh_offset'] + n * self['sh_entsize']
        entry = struct_parse(
            self.structs.Elf_Sunw_Syminfo,
            self.stream,
            stream_pos=entry_offset)
        # Find the symbol name in the associated symbol table
        name = self.symboltable.get_symbol(n).name
        return Symbol(entry, name)

    def iter_symbols(self):
        """ Yield all the symbols in the table
        """
        for i in range(1, self.num_symbols() + 1):
            yield self.get_symbol(i)


class NoteSection(Section):
    """ ELF NOTE section. Knows how to parse notes.
    """
    def iter_notes(self):
        """ Yield all the notes in the section.  Each result is a dictionary-
            like object with "n_name", "n_type", and "n_desc" fields, amongst
            others.
        """
        return iter_notes(self.elffile, self['sh_offset'], self['sh_size'])


class StabSection(Section):
    """ ELF stab section.
    """
    def iter_stabs(self):
        """ Yield all stab entries.  Result type is ELFStructs.Elf_Stabs.
        """
        offset = self['sh_offset']
        size = self['sh_size']
        end = offset + size
        while offset < end:
            stabs = struct_parse(
                self.structs.Elf_Stabs,
                self.elffile.stream,
                stream_pos=offset)
            stabs['n_offset'] = offset
            offset += self.structs.Elf_Stabs.sizeof()
            self.stream.seek(offset)
            yield stabs


class ARMAttribute(object):
    """ ARM attribute object - representing a build attribute of ARM ELF files.
    """
    def __init__(self, structs, stream):
        self._tag = struct_parse(structs.Elf_Attribute_Tag, stream)
        self.extra = None

        if self.tag in ('TAG_FILE', 'TAG_SECTION', 'TAG_SYMBOL'):
            self.value = struct_parse(structs.Elf_word('value'), stream)

            if self.tag != 'TAG_FILE':
                self.extra = []
                s_number = struct_parse(structs.Elf_uleb128('s_number'), stream)

                while s_number != 0:
                    self.extra.append(s_number)
                    s_number = struct_parse(structs.Elf_uleb128('s_number'),
                                            stream
                               )

        elif self.tag in ('TAG_CPU_RAW_NAME', 'TAG_CPU_NAME', 'TAG_CONFORMANCE'):
            self.value = struct_parse(structs.Elf_ntbs('value',
                                                       encoding='utf-8'),
                                      stream)

        elif self.tag == 'TAG_COMPATIBILITY':
            self.value = struct_parse(structs.Elf_uleb128('value'), stream)
            self.extra = struct_parse(structs.Elf_ntbs('vendor_name',
                                                       encoding='utf-8'),
                                      stream)

        elif self.tag == 'TAG_ALSO_COMPATIBLE_WITH':
            self.value = ARMAttribute(structs, stream)

            if type(self.value.value) is not str:
                nul = struct_parse(structs.Elf_byte('nul'), stream)
                elf_assert(nul == 0,
                           "Invalid terminating byte %r, expecting NUL." % nul)

        else:
            self.value = struct_parse(structs.Elf_uleb128('value'), stream)

    @property
    def tag(self):
        return self._tag['tag']

    def __repr__(self):
        s = '<ARMAttribute (%s): %r>' % (self.tag, self.value) 
        s += ' %s' % self.extra if self.extra is not None else ''
        return s


class ARMAttributesSubsubsection(object):
    """ Subsubsection of an ELF .ARM.attributes section's subsection.
    """
    def __init__(self, stream, structs, offset):
        self.stream = stream
        self.offset = offset
        self.structs = structs

        self.header = ARMAttribute(self.structs, self.stream)

        self.attr_start = self.stream.tell()

    def iter_attributes(self, tag=None):
        """ Yield all attributes (limit to |tag| if specified).
        """
        for attribute in self._make_attributes():
            if tag is None or attribute.tag == tag:
                yield attribute

    @property
    def num_attributes(self):
        """ Number of attributes in the subsubsection.
        """
        return sum(1 for _ in self.iter_attributes()) + 1

    @property
    def attributes(self):
        """ List of all attributes in the subsubsection.
        """
        return [self.header] + list(self.iter_attributes())

    def _make_attributes(self):
        """ Create all attributes for this subsubsection except the first one
            which is the header.
        """
        end = self.offset + self.header.value

        self.stream.seek(self.attr_start)

        while self.stream.tell() != end:
            yield ARMAttribute(self.structs, self.stream)

    def __repr__(self):
        s = "<ARMAttributesSubsubsection (%s): %d bytes>" 
        return s % (self.header.tag[4:], self.header.value)


class ARMAttributesSubsection(object):
    """ Subsection of an ELF .ARM.attributes section.
    """
    def __init__(self, stream, structs, offset):
        self.stream = stream
        self.offset = offset
        self.structs = structs

        self.header = struct_parse(self.structs.Elf_Attr_Subsection_Header,
                                   self.stream,
                                   self.offset
                      )

        self.subsubsec_start = self.stream.tell()

    def iter_subsubsections(self, scope=None):
        """ Yield all subsubsections (limit to |scope| if specified).
        """
        for subsubsec in self._make_subsubsections():
            if scope is None or subsubsec.header.tag == scope:
                yield subsubsec

    @property
    def num_subsubsections(self):
        """ Number of subsubsections in the subsection.
        """
        return sum(1 for _ in self.iter_subsubsections())

    @property
    def subsubsections(self):
        """ List of all subsubsections in the subsection.
        """
        return list(self.iter_subsubsections())

    def _make_subsubsections(self):
        """ Create all subsubsections for this subsection.
        """
        end = self.offset + self['length']

        self.stream.seek(self.subsubsec_start)

        while self.stream.tell() != end:
            subsubsec = ARMAttributesSubsubsection(self.stream,
                                                   self.structs,
                                                   self.stream.tell())
            self.stream.seek(self.subsubsec_start + subsubsec.header.value)
            yield subsubsec

    def __getitem__(self, name):
        """ Implement dict-like access to header entries.
        """
        return self.header[name]

    def __repr__(self):
        s = "<ARMAttributesSubsection (%s): %d bytes>"
        return s  % (self.header['vendor_name'], self.header['length'])


class ARMAttributesSection(Section):
    """ ELF .ARM.attributes section.
    """
    def __init__(self, header, name, elffile):
        super(ARMAttributesSection, self).__init__(header, name, elffile)

        fv = struct_parse(self.structs.Elf_byte('format_version'),
                          self.stream,
                          self['sh_offset']
             )

        elf_assert(chr(fv) == 'A',
                   "Unknown attributes version %s, expecting 'A'." % chr(fv)
        )

        self.subsec_start = self.stream.tell()

    def iter_subsections(self, vendor_name=None):
        """ Yield all subsections (limit to |vendor_name| if specified).
        """
        for subsec in self._make_subsections():
            if vendor_name is None or subsec['vendor_name'] == vendor_name:
                yield subsec

    @property
    def num_subsections(self):
        """ Number of subsections in the section.
        """
        return sum(1 for _ in self.iter_subsections())

    @property
    def subsections(self):
        """ List of all subsections in the section.
        """
        return list(self.iter_subsections())

    def _make_subsections(self):
        """ Create all subsections for this section.
        """
        end = self['sh_offset'] + self.data_size

        self.stream.seek(self.subsec_start)

        while self.stream.tell() != end:
            subsec = ARMAttributesSubsection(self.stream,
                                             self.structs,
                                             self.stream.tell())
            self.stream.seek(self.subsec_start + subsec['length'])
            yield subsec
