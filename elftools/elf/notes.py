#-------------------------------------------------------------------------------
# elftools: elf/notes.py
#
# ELF notes
#
# Eli Bendersky (eliben@gmail.com)
# This code is in the public domain
#-------------------------------------------------------------------------------
import struct
from collections import namedtuple

from ..common.exceptions import ELFError
from ..common.py3compat import bytes2str, BytesIO
from ..common.utils import struct_parse, roundup
from .enums import ENUM_NOTE_N_TYPE, ENUM_CORE_NOTE_N_TYPE


# Size of Elf_Nhdr: three 4-byte words (n_namesz, n_descsz, n_type).
NOTE_HEADER_SIZE = 12

# Note type numbers are scoped by the owner name. The Nhdr enum is selected
# from the ELF type (ET_CORE vs the generic GNU set), which matches the
# "CORE" owner in core dumps and the GNU owners in ordinary objects. Other
# owners keep their own namespace; the Android ident note uses type 1
# (NT_VERSION) and must not be dispatched as NT_GNU_ABI_TAG.
_ANDROID_NOTE_TYPE_NAMES = {1: 'NT_VERSION'}


def _invert_note_enum(enum_map):
    return dict((value, name)
                for name, value in enum_map.items()
                if name != '_default_')


_GNU_NOTE_TYPE_NAMES = _invert_note_enum(ENUM_NOTE_N_TYPE)
_CORE_NOTE_TYPE_NAMES = _invert_note_enum(ENUM_CORE_NOTE_N_TYPE)


def _elffile_is_core(elffile):
    """ Best-effort ET_CORE check; bare stream/struct harnesses omit the
        ELFFile header and simply fall back to the struct's own mapping.
    """
    try:
        return elffile['e_type'] == 'ET_CORE'
    except Exception:
        return False


def _resolve_owner_type(elffile, owner, raw_type, mapped_type):
    """ Return the symbolic type name (or the raw integer) for a note.

        The Nhdr enum is selected from the ELF type (ET_CORE vs the generic
        GNU set), which already gives the right mapping for "CORE" owners in
        core dumps and "GNU" owners in ordinary objects. The remaining
        cross-namespace cases are re-resolved by owner name: a "GNU" note
        inside an ET_CORE (e.g. a build-id, whose type 3 collides with
        NT_PRPSINFO), an "Android" ident note (type 1 collides with
        NT_GNU_ABI_TAG), and a "CORE" owner encountered in a core file.
        Unknown words pass through as the original integer.
    """
    if owner == 'GNU':
        return _GNU_NOTE_TYPE_NAMES.get(raw_type, raw_type)
    if owner == 'Android':
        return _ANDROID_NOTE_TYPE_NAMES.get(raw_type, raw_type)
    if owner == 'CORE' and _elffile_is_core(elffile):
        return _CORE_NOTE_TYPE_NAMES.get(raw_type, raw_type)
    return mapped_type

# Stable machine-readable reasons attached to NoteParseError.reason.
REASON_HEADER_TRUNCATED = 'header-truncated'
REASON_FRAME_TRUNCATED = 'frame-truncated'
REASON_NAME_INVALID = 'name-invalid'
REASON_INNER_STRUCTURE = 'inner-structure'
REASON_ALIGNMENT = 'alignment'


class NoteParseError(ELFError):
    """ A single note in a note stream could not be parsed.

        The rest of the stream is unaffected: the note walker records this
        error, discards only the damaged note and resynchronizes at the next
        recognizable note header.

        Attributes:
            n_offset: absolute stream offset of the damaged note's Nhdr.
                This is the position of the bad note in the byte stream and is
                the canonical "first error position" for the record.
            error_offset: the most precise absolute offset at which the
                failure was detected (defaults to n_offset). For a damaged
                descriptor this is the descriptor start; for an alignment
                failure it is the expected next-note boundary.
            fault_offset: alias kept for the fine-grained detection point.
            reason: one of the REASON_* constants.
            n_namesz / n_descsz / n_type: header fields captured before the
                failure when the header was readable. n_type is the same
                enum-mapped value a successfully parsed note would carry
                (a symbolic name for known types, the raw integer for
                unknown types); n_type_raw always holds the numeric word.
            cause: the underlying exception, if any.
    """
    def __init__(self, message, n_offset,
                 error_offset=None,
                 reason='note-parse-error',
                 n_namesz=None,
                 n_descsz=None,
                 n_type=None,
                 n_type_raw=None,
                 cause=None):
        super(NoteParseError, self).__init__(message)
        self.n_offset = n_offset
        self.error_offset = (n_offset if error_offset is None
                              else error_offset)
        self.fault_offset = self.error_offset
        self.offset = self.n_offset
        self.reason = reason
        self.n_namesz = n_namesz
        self.n_descsz = n_descsz
        self.n_type = n_type
        self.n_type_raw = n_type_raw
        self.cause = cause


# One iteration of iter_note_events yields exactly one NoteEvent: either a
# successfully parsed note (event.note) or a recorded failure (event.error).
NoteEvent = namedtuple('NoteEvent', ('note', 'error'))


class _Attempt(namedtuple('_Attempt', ('note', 'error', 'next_cursor'))):
    """ Result of trying to parse one note at a fixed cursor. """
    __slots__ = ()


def iter_notes(elffile, offset, size, errors=None):
    """ Yield all the *valid* notes in a section or segment.

        Each result is the same dictionary-like Container produced by the
        historical parser, with the same fields ("n_name", "n_type",
        "n_desc", "n_namesz", "n_descsz", "n_offset", "n_size", ...).
        Known note types carry their symbolic name; unknown types keep the
        original numeric value.

        Recovery semantics: a damaged note (truncated name/descriptor, bad
        alignment frame or malformed inner structure) never aborts the
        iteration. The damaged note is skipped and a NoteParseError is
        recorded. When ``errors`` is a list, every error is appended to it
        in stream order; the first element is the first error position.
        Passing ``errors=None`` keeps the historical three-argument call
        shape; use iter_note_events() to observe errors inline.
    """
    for event in iter_note_events(elffile, offset, size):
        if event.note is not None:
            yield event.note
        elif errors is not None:
            errors.append(event.error)


def iter_note_events(elffile, offset, size):
    """ Yield NoteEvent objects for every note record in [offset, offset+size).

        Unlike iter_notes(), this generator exposes both outcomes: a good
        note arrives as NoteEvent(note=..., error=None), a rejected note as
        NoteEvent(note=None, error=NoteParseError). The generator itself
        never raises for a corrupt note and always walks to the end of the
        declared region, resynchronizing after each failure so that notes
        following the damage are still delivered.

        No per-note parser state is kept on elffile or shared between
        records: every note is decoded from its own bounded byte slice (and
        structured descriptors from an in-memory buffer), so a failure in
        one note cannot leak cursor or decoder state into the next one.
    """
    stream = elffile.stream
    end = offset + size
    header_size = elffile.structs.Elf_Nhdr.sizeof()
    endian = '<' if getattr(elffile, 'little_endian', True) else '>'

    cursor = offset
    while cursor < end:
        attempt = _parse_note_at(
            elffile, cursor, end, header_size, endian)

        if attempt.note is not None:
            next_cursor = attempt.next_cursor
            # Validate the frame boundary before publishing the note. A
            # correctly framed note lands exactly on the next Nhdr (or on
            # the region end). When the boundary is not a plausible header,
            # resync to the earliest recognizable anchor after this note's
            # header. Only treat the current note as alignment-damaged when
            # that anchor lies BEFORE the declared boundary: then this
            # note's padded frame overshot the real next record (lost /
            # wrong alignment padding). If the anchor is at/after the
            # boundary (or there is none), the current note is intact and
            # the damage belongs to the record at the boundary - yield the
            # current note and let the next iteration report that failure.
            if (next_cursor < end and
                    not _header_anchor_at(
                        stream, next_cursor, end, header_size, endian)):
                anchor = _find_next_anchor(
                    stream, cursor + header_size, end,
                    header_size, endian)
                if anchor is not None and anchor < next_cursor:
                    error = NoteParseError(
                        'note at absolute offset 0x%x has a bad alignment '
                        'frame: the next header was expected at 0x%x but '
                        'the stream resynchronizes at 0x%x'
                        % (cursor, next_cursor, anchor),
                        n_offset=cursor,
                        error_offset=next_cursor,
                        reason=REASON_ALIGNMENT,
                        n_namesz=attempt.note['n_namesz'],
                        n_descsz=attempt.note['n_descsz'],
                        n_type=attempt.note['n_type'],
                        n_type_raw=attempt.note.get('n_type_raw'))
                    yield NoteEvent(None, error)
                    cursor = anchor
                    continue
            yield NoteEvent(attempt.note, None)
            cursor = next_cursor
            continue

        yield NoteEvent(None, attempt.error)
        anchor = _find_next_anchor(
            stream, cursor + header_size, end, header_size, endian)
        if anchor is None:
            break
        cursor = anchor


def _parse_note_at(elffile, cursor, end, header_size, endian):
    """ Parse the note whose Nhdr starts at absolute ``cursor``.

        Returns an _Attempt. On failure the note is isolated into a
        NoteParseError; no exception escapes.
    """
    stream = elffile.stream

    if cursor + header_size > end:
        return _Attempt(None, NoteParseError(
            'note header at absolute offset 0x%x is truncated: %d of %d '
            'header bytes available before region end 0x%x'
            % (cursor, max(0, end - cursor), header_size, end),
            n_offset=cursor,
            error_offset=cursor,
            reason=REASON_HEADER_TRUNCATED),
            cursor)

    raw_header = _read_header_fields(
        stream, cursor, end, header_size, endian)
    namesz_raw, descsz_raw, ntype_raw = raw_header

    try:
        # Parsing through ELFStructs preserves the historical enum mapping:
        # known n_type values become symbolic names, unknown values pass
        # through as the original integer (_default_=Pass).
        note = struct_parse(
            elffile.structs.Elf_Nhdr, stream, stream_pos=cursor)
    except Exception as e:  # defensive: 12 bounded bytes should always parse
        return _Attempt(None, NoteParseError(
            'failed to parse note header at 0x%x: %s' % (cursor, e),
            n_offset=cursor, error_offset=cursor,
            reason=REASON_HEADER_TRUNCATED,
            n_namesz=namesz_raw, n_descsz=descsz_raw,
            n_type_raw=ntype_raw, cause=e),
            cursor)

    note['n_offset'] = cursor
    note['n_type_raw'] = ntype_raw
    namesz = note['n_namesz']
    descsz = note['n_descsz']
    name_disk = roundup(namesz, 2)
    desc_disk = roundup(descsz, 2)
    name_start = cursor + header_size
    desc_start = name_start + name_disk
    frame_end = desc_start + desc_disk

    if frame_end > end:
        # The declared name/descriptor frames (including 4-byte padding) do
        # not fit in the region. Locate the first overrun frame so the error
        # position points at the damaged part rather than only the header.
        if name_start + name_disk > end:
            error_offset = name_start
            reason = REASON_FRAME_TRUNCATED
            what = 'name'
        else:
            error_offset = desc_start
            reason = REASON_FRAME_TRUNCATED
            what = 'descriptor'
        return _Attempt(None, NoteParseError(
            'note at absolute offset 0x%x declares a %s frame ending at '
            '0x%x, beyond the note region end 0x%x (n_namesz=%d, '
            'n_descsz=%d)'
            % (cursor, what, frame_end, end, namesz, descsz),
            n_offset=cursor,
            error_offset=error_offset,
            reason=reason,
            n_namesz=namesz, n_descsz=descsz,
            n_type=note['n_type'], n_type_raw=ntype_raw),
            frame_end)

    # Name frame. The on-disk frame is 4-byte padded; only the first
    # n_namesz bytes are the name itself. A missing NUL terminator is
    # tolerated (readelf does the same) and the bytes are preserved.
    stream.seek(name_start)
    name_frame = stream.read(name_disk)
    try:
        note['n_name'] = _decode_name(name_frame, namesz)
    except Exception as e:
        return _Attempt(None, NoteParseError(
            'invalid note name at absolute offset 0x%x: %s'
            % (name_start, e),
            n_offset=cursor, error_offset=name_start,
            reason=REASON_NAME_INVALID,
            n_namesz=namesz, n_descsz=descsz,
            n_type=note['n_type'], n_type_raw=ntype_raw, cause=e),
            frame_end)

    # Resolve the type word in the owner's namespace. This keeps the
    # historical symbolic names for the common CORE/GNU notes while fixing
    # cross-namespace collisions (Android ident, GNU notes in core files)
    # and preserving the raw integer for genuinely unknown types.
    note['n_type'] = _resolve_owner_type(
        elffile, note['n_name'], ntype_raw, note['n_type'])

    # Descriptor frame, sliced to the exact declared descriptor length so
    # that a structured decoder can never read past this note's desc into
    # padding or the following note.
    stream.seek(desc_start)
    desc_frame = stream.read(desc_disk)
    desc_bytes = desc_frame[:descsz]
    note['n_descdata'] = desc_bytes
    desc_text = bytes2str(desc_bytes)

    try:
        note['n_desc'] = _decode_desc(note, desc_bytes, desc_text, elffile)
    except Exception as e:
        return _Attempt(None, NoteParseError(
            'malformed %s descriptor of note at absolute offset 0x%x: %s'
            % (note['n_type'], cursor, e),
            n_offset=cursor,
            error_offset=desc_start,
            reason=REASON_INNER_STRUCTURE,
            n_namesz=namesz, n_descsz=descsz,
            n_type=note['n_type'], n_type_raw=ntype_raw, cause=e),
            frame_end)

    note['n_size'] = frame_end - cursor
    return _Attempt(note, None, frame_end)


def _decode_name(name_frame, namesz):
    """ Decode a note name from its padded on-disk frame.

        Mirrors the historical CString parsing for well-formed names (bytes
        up to the first NUL, latin-1 decoded) while tolerating a name whose
        n_namesz bytes contain no terminator.
    """
    raw_name = name_frame[:namesz]
    nul = raw_name.find(b'\x00')
    if nul >= 0:
        raw_name = raw_name[:nul]
    return bytes2str(raw_name)


def _decode_desc(note, desc_bytes, desc_text, elffile):
    """ Decode the descriptor of a note according to its historical type
        dispatch. Structured decoders run on a bounded BytesIO view of the
        descriptor only, so malformed inner structures raise inside this
        note instead of moving the shared stream cursor.
    """
    n_type = note['n_type']
    if n_type == 'NT_GNU_ABI_TAG':
        return struct_parse(elffile.structs.Elf_abi,
                            BytesIO(desc_bytes))
    elif n_type == 'NT_GNU_BUILD_ID':
        # Keep the exact historical rendering (lowercase two hex digits per
        # byte, no separator).
        return ''.join('%.2x' % ord(b) for b in desc_text)
    elif n_type == 'NT_PRPSINFO':
        return struct_parse(elffile.structs.Elf_Prpsinfo,
                            BytesIO(desc_bytes))
    elif n_type == 'NT_FILE':
        return struct_parse(elffile.structs.Elf_Nt_File,
                            BytesIO(desc_bytes))
    else:
        # Unknown types (and known types without a structured decoder) keep
        # the raw descriptor as a latin-1 string, exactly as before.
        return desc_text


def _read_header_fields(stream, cursor, end, header_size, endian):
    """ Read and unpack a Nhdr at ``cursor`` without moving the caller's
        stream position expectations. Returns None when fewer than
        header_size bytes remain.
    """
    if cursor + header_size > end:
        return None
    stream.seek(cursor)
    header = stream.read(header_size)
    if len(header) != header_size:
        return None
    return struct.unpack(endian + 'III', header)


def _header_anchor_at(stream, cursor, end, header_size, endian):
    """ Predicate: does a plausible note header start at ``cursor``?

        A plausible header has its complete frame (header + padded name and
        descriptor) inside the region and, for a non-empty name, a
        NUL-terminated printable owner string. This is a boundary check,
        not a full parse: the main attempt still validates the inner
        structure.
    """
    fields = _read_header_fields(stream, cursor, end, header_size, endian)
    if fields is None:
        return False
    namesz, descsz, _ = fields
    frame_end = (cursor + header_size
                 + roundup(namesz, 2) + roundup(descsz, 2))
    if frame_end > end:
        return False
    if namesz == 0:
        return True
    stream.seek(cursor + header_size)
    name_bytes = stream.read(namesz)
    if len(name_bytes) != namesz:
        return False
    nul = name_bytes.find(b'\x00')
    if nul <= 0:
        return False
    prefix = name_bytes[:nul]
    return all(0x20 <= b <= 0x7e for b in prefix)


def _find_next_anchor(stream, start, end, header_size, endian):
    """ Scan the region from ``start`` forward for the earliest offset that
        looks like the start of a note record.

        The scan works on a single in-memory read of the remaining region
        and checks every byte offset: valid notes live on 4-byte boundaries,
        but corruption that drops alignment padding can leave the following
        complete note off the grid, so scanning only aligned offsets would
        miss it. Returns the absolute offset, or None if no anchor exists.
    """
    if start >= end:
        return None
    stream.seek(start)
    tail = stream.read(end - start)
    tail_len = len(tail)
    last = tail_len - header_size
    for rel in range(last + 1):
        namesz, descsz, _ = struct.unpack_from(endian + 'III', tail, rel)
        frame_size = (header_size
                      + roundup(namesz, 2) + roundup(descsz, 2))
        if rel + frame_size > tail_len:
            continue
        if namesz:
            name_start = rel + header_size
            name_bytes = tail[name_start:name_start + namesz]
            nul = name_bytes.find(b'\x00')
            if nul <= 0:
                continue
            prefix = name_bytes[:nul]
            if not prefix or any(b < 0x20 or b > 0x7e for b in prefix):
                continue
        return start + rel
    return None
