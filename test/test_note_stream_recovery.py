#-------------------------------------------------------------------------------
# elftools tests
#
# Recovery of ELF note streams when individual notes are damaged.
#
# The fixed sample is synthesized from an explicit, independent byte table
# (BYTE_TABLE / LAYOUT): one complete unknown-type note, a note with a
# truncated / inflated descriptor length, a note with broken alignment
# padding, and a final complete structured (NT_PRPSINFO) note. Every good
# note value and every first-error offset is asserted against the table
# constants rather than against values re-derived from the parser.
#
# This code is in the public domain
#-------------------------------------------------------------------------------
import io
import os
import struct
import sys
import unittest
from types import SimpleNamespace

# Allow direct execution (python3 test/test_note_stream_recovery.py) as well
# as `python3 -m unittest test.test_note_stream_recovery` from the repo root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from elftools.elf.elffile import ELFFile
from elftools.elf.segments import NoteSegment
from elftools.elf.sections import NoteSection
from elftools.elf.structs import ELFStructs
from elftools.common.exceptions import ELFError
from elftools.construct.lib.container import Container
from elftools.elf.notes import (
    iter_notes,
    iter_note_events,
    NoteParseError,
    REASON_HEADER_TRUNCATED,
    REASON_FRAME_TRUNCATED,
    REASON_INNER_STRUCTURE,
    REASON_ALIGNMENT,
)


# Absolute file offset at which the synthesized note stream is placed inside
# the minimal ET_CORE ELF wrapper (ELF header + one Phdr occupy 120 bytes).
NOTE_ABS = 0x200


def pack_nhdr(namesz, descsz, ntype):
    return struct.pack('<III', namesz, descsz, ntype)


def pack_prpsinfo(state, sname, zomb, nice, flag, uid, gid, pid, ppid,
                  pgrp, sid, fname, psargs):
    """ Pack a 64-bit little-endian Elf_Prpsinfo (136 bytes), matching the
        layout in elftools/elf/structs.py.
    """
    data = bytearray(136)
    data[0] = state
    data[1] = sname[0]
    data[2] = zomb
    data[3] = nice
    struct.pack_into('<Q', data, 8, flag)
    for offset, value in ((16, uid), (20, gid), (24, pid), (28, ppid),
                          (32, pgrp), (36, sid)):
        struct.pack_into('<I', data, offset, value)
    data[40:56] = fname[:16].ljust(16, b'\x00')
    data[56:136] = psargs[:80].ljust(80, b'\x00')
    return bytes(data)


# Independent descriptor bytes for the complete prefix note.
PREFIX_DESC = bytes(bytearray(range(0x10, 0x20)))

# Independent NT_PRPSINFO values for the complete suffix note.
SUFFIX_FNAME = b'recovery_ok' + b'\x00' * (16 - len(b'recovery_ok'))
SUFFIX_PSARGS = (b'./recovery --note-stream'
                 + b'\x00' * (80 - len(b'./recovery --note-stream')))
SUFFIX_DESC = pack_prpsinfo(
    state=1, sname=b'R', zomb=0, nice=0, flag=0x400600,
    uid=1000, gid=1000, pid=4242, ppid=4241, pgrp=4242, sid=4240,
    fname=SUFFIX_FNAME, psargs=SUFFIX_PSARGS)
assert len(SUFFIX_DESC) == 136


# The byte table. Offsets are absolute file offsets in the wrapped ELF;
# relative offsets inside the note stream are shown for reference.
BYTE_TABLE = {
    'note_base': NOTE_ABS,
    'blob_len': 0x17d,
    'first_error_off': NOTE_ABS + 0x20,

    # 0: complete prefix note, unknown type (raw integer must survive).
    'prefix': {
        'rel_off': 0x00, 'abs_off': NOTE_ABS + 0x00,
        'namesz': 4, 'descsz': 16, 'ntype': 0x58414442,
        'name': b'TST\x00', 'desc': PREFIX_DESC, 'n_size': 0x20,
    },

    # 1: damaged note - n_descsz is inflated to 4096 so the declared frame
    #    runs past the region; only 24 physical descriptor marker bytes
    #    exist before the next record. First error at the descriptor start.
    'trunc_desc': {
        'rel_off': 0x20, 'abs_off': NOTE_ABS + 0x20,
        'namesz': 4, 'descsz': 0x1000, 'ntype': 0xDEAD0001,
        'name': b'CR1\x00', 'physical_desc': b'\xa1' * 24,
        'error_off': NOTE_ABS + 0x30,
        'reason': REASON_FRAME_TRUNCATED,
    },

    # 2: damaged alignment - the 5-byte name "ALGN\0" would need 3 padding
    #    bytes to reach the 4-byte boundary, but the fixture writes none, so
    #    the declared frame boundary (abs 0x2e4) lands 3 bytes inside the
    #    next note whose true start is abs 0x2e1.
    'bad_align': {
        'rel_off': 0x48, 'abs_off': NOTE_ABS + 0x48,
        'namesz': 5, 'descsz': 136, 'ntype': 3,
        'name': b'ALGN\x00', 'body': b'\xc2' * 136,
        'boundary_off': NOTE_ABS + 0xe4,
        'resync_off': NOTE_ABS + 0xe1,
        'reason': REASON_ALIGNMENT,
    },

    # 3: complete suffix note, a valid 64-bit NT_PRPSINFO (CORE namespace).
    'suffix': {
        'rel_off': 0xe1, 'abs_off': NOTE_ABS + 0xe1,
        'namesz': 5, 'descsz': 136, 'ntype': 3,
        'name': b'CORE\x00', 'name_pad': b'\x00' * 3,
        'desc': SUFFIX_DESC, 'n_size': 12 + 8 + 136,
        'pr': dict(pr_state=1, pr_sname=b'R', pr_zomb=0, pr_nice=0,
                   pr_flag=0x400600, pr_uid=1000, pr_gid=1000,
                   pr_pid=4242, pr_ppid=4241, pr_pgrp=4242, pr_sid=4240,
                   pr_fname=SUFFIX_FNAME, pr_psargs=SUFFIX_PSARGS),
    },
}


def build_fixed_sample_blob():
    """ Assemble the four-record note stream exactly per BYTE_TABLE. """
    t0 = BYTE_TABLE['prefix']
    t1 = BYTE_TABLE['trunc_desc']
    t2 = BYTE_TABLE['bad_align']
    t3 = BYTE_TABLE['suffix']

    blob = bytearray()

    blob += pack_nhdr(t0['namesz'], t0['descsz'], t0['ntype'])
    blob += t0['name'] + t0['desc']
    assert len(blob) == t1['rel_off']

    blob += pack_nhdr(t1['namesz'], t1['descsz'], t1['ntype'])
    blob += t1['name'] + t1['physical_desc']
    assert len(blob) == t2['rel_off']

    # Deliberately omit the 3 alignment padding bytes after the name.
    blob += pack_nhdr(t2['namesz'], t2['descsz'], t2['ntype'])
    blob += t2['name'] + t2['body']
    assert len(blob) == t3['rel_off']

    blob += pack_nhdr(t3['namesz'], t3['descsz'], t3['ntype'])
    blob += t3['name'] + t3['name_pad'] + t3['desc']

    assert len(blob) == BYTE_TABLE['blob_len'], hex(len(blob))
    return bytes(blob)


def build_core_elf(note_blob, note_abs=NOTE_ABS):
    """ Wrap a note blob in a minimal little-endian ELF64 ET_CORE file with
        one PT_NOTE program header pointing at note_abs.
    """
    ident = b'\x7fELF' + bytes([2, 1, 1, 1]) + b'\x00' * 8
    ehdr = ident + struct.pack(
        '<HHIQQQIHHHHHH',
        4,      # e_type = ET_CORE
        62,     # e_machine = EM_X86_64
        1,      # e_version
        0,      # e_entry
        64,     # e_phoff
        0,      # e_shoff (no section table)
        0,      # e_flags
        64,     # e_ehsize
        56,     # e_phentsize
        1,      # e_phnum
        64,     # e_shentsize
        0,      # e_shnum
        0)      # e_shstrndx
    phdr = struct.pack(
        '<IIQQQQQQ',
        4,                  # p_type = PT_NOTE
        0,                  # p_flags
        note_abs,           # p_offset
        0,                  # p_vaddr
        0,                  # p_paddr
        len(note_blob),     # p_filesz
        len(note_blob),     # p_memsz
        4)                  # p_align
    elf = bytearray(note_abs + len(note_blob))
    elf[0:64] = ehdr
    elf[64:120] = phdr
    elf[note_abs:note_abs + len(note_blob)] = note_blob
    return bytes(elf)


def make_direct_reader(blob, e_type='ET_CORE'):
    """ Build a lightweight elffile-like object for module-level
        iter_notes()/iter_note_events() tests, mirroring the upstream
        SimpleNamespace + ELFStructs test style.
    """
    structs = ELFStructs(elfclass=64, little_endian=True)
    structs.create_basic_structs()
    structs.create_advanced_structs(e_type)
    return SimpleNamespace(
        stream=io.BytesIO(bytes(blob)),
        structs=structs,
        little_endian=True)


def build_note_bytes(name, desc, ntype, name_pad=None, desc_pad=None):
    """ Build one well-formed note with 4-byte alignment padding. Padding
        bytes can be overridden to simulate corrupted alignment fill.
    """
    if isinstance(name, str):
        name = name.encode('latin-1')
    if isinstance(desc, str):
        desc = desc.encode('latin-1')
    name_disk = (len(name) + 3) & ~3
    desc_disk = (len(desc) + 3) & ~3
    if name_pad is None:
        name_pad = b'\x00' * (name_disk - len(name))
    if desc_pad is None:
        desc_pad = b'\x00' * (desc_disk - len(desc))
    return (pack_nhdr(len(name), len(desc), ntype)
            + name + name_pad + desc + desc_pad)


class TestFixedSampleByteTable(unittest.TestCase):
    """ The fixture itself must match the independent byte table. """

    @classmethod
    def setUpClass(cls):
        cls.blob = build_fixed_sample_blob()

    def test_layout_offsets_and_header_words(self):
        t = BYTE_TABLE
        b = self.blob
        p, d1, d2, s = (t['prefix'], t['trunc_desc'],
                        t['bad_align'], t['suffix'])

        self.assertEqual(
            struct.unpack_from('<III', b, p['rel_off']),
            (p['namesz'], p['descsz'], p['ntype']))
        self.assertEqual(
            b[p['rel_off'] + 12:p['rel_off'] + 12 + len(p['name'])],
            p['name'])
        self.assertEqual(
            b[p['rel_off'] + 12 + len(p['name']):
              p['rel_off'] + 12 + len(p['name']) + len(p['desc'])],
            p['desc'])

        self.assertEqual(
            struct.unpack_from('<III', b, d1['rel_off']),
            (d1['namesz'], d1['descsz'], d1['ntype']))
        self.assertEqual(
            b[d1['rel_off'] + 12:d1['rel_off'] + 12 + len(d1['name'])],
            d1['name'])
        self.assertEqual(
            b[d1['rel_off'] + 12 + len(d1['name']):
              d1['rel_off'] + 12 + len(d1['name']) + len(d1['physical_desc'])],
            d1['physical_desc'])

        self.assertEqual(
            struct.unpack_from('<III', b, d2['rel_off']),
            (d2['namesz'], d2['descsz'], d2['ntype']))
        self.assertEqual(
            b[d2['rel_off'] + 12:d2['rel_off'] + 12 + len(d2['name'])],
            d2['name'])
        # The corruption is real: no alignment padding follows the name and
        # the suffix header starts exactly where the N2 body ends.
        self.assertEqual(len(d2['name']), d2['namesz'])
        self.assertEqual(d2['rel_off'] + 12 + d2['namesz']
                         + len(d2['body']), s['rel_off'])

        self.assertEqual(
            struct.unpack_from('<III', b, s['rel_off']),
            (s['namesz'], s['descsz'], s['ntype']))
        self.assertEqual(
            b[s['rel_off'] + 12:s['rel_off'] + 12 + len(s['name'])],
            s['name'])
        desc_at = s['rel_off'] + 12 + len(s['name']) + len(s['name_pad'])
        self.assertEqual(b[desc_at:desc_at + len(s['desc'])], s['desc'])


class TestFixedSampleRecovery(unittest.TestCase):
    """ Core acceptance gates on the fixed four-record sample. """

    @classmethod
    def setUpClass(cls):
        cls.blob = build_fixed_sample_blob()
        cls.elf_bytes = build_core_elf(cls.blob)

    def setUp(self):
        self.elf = ELFFile(io.BytesIO(self.elf_bytes))
        self.segment = next(
            seg for seg in self.elf.iter_segments()
            if isinstance(seg, NoteSegment))
        self.assertEqual(self.segment['p_offset'], NOTE_ABS)
        self.assertEqual(self.segment['p_filesz'], len(self.blob))

    def _events(self):
        return list(self.segment.iter_note_events())

    def test_event_order_is_good_bad_bad_good(self):
        events = self._events()
        self.assertEqual(len(events), 4)
        self.assertIsNotNone(events[0].note)
        self.assertIsNone(events[0].error)
        self.assertIsNone(events[1].note)
        self.assertIsInstance(events[1].error, NoteParseError)
        self.assertIsNone(events[2].note)
        self.assertIsInstance(events[2].error, NoteParseError)
        self.assertIsNotNone(events[3].note)
        self.assertIsNone(events[3].error)

    def test_prefix_note_matches_byte_table(self):
        note = self._events()[0].note
        t = BYTE_TABLE['prefix']
        self.assertEqual(note['n_offset'], t['abs_off'])
        self.assertEqual(note['n_namesz'], t['namesz'])
        self.assertEqual(note['n_descsz'], t['descsz'])
        # Unknown type keeps the original numeric value, not a name.
        self.assertEqual(note['n_type'], t['ntype'])
        self.assertIsInstance(note['n_type'], int)
        self.assertEqual(note['n_type_raw'], t['ntype'])
        self.assertEqual(note['n_name'], 'TST')
        self.assertEqual(note['n_size'], t['n_size'])
        self.assertEqual(note['n_descdata'], t['desc'])
        self.assertEqual(note['n_desc'].encode('latin-1'), t['desc'])

    def test_first_bad_note_error_position_and_identity(self):
        error = self._events()[1].error
        t = BYTE_TABLE['trunc_desc']
        self.assertIsInstance(error, ELFError)
        self.assertEqual(error.n_offset, t['abs_off'])
        self.assertEqual(error.offset, t['abs_off'])
        self.assertEqual(error.error_offset, t['error_off'])
        self.assertEqual(error.fault_offset, t['error_off'])
        self.assertEqual(error.reason, t['reason'])
        # Header identity is preserved on the error record.
        self.assertEqual(error.n_namesz, t['namesz'])
        self.assertEqual(error.n_descsz, t['descsz'])
        self.assertEqual(error.n_type_raw, t['ntype'])
        self.assertEqual(error.n_type, t['ntype'])

    def test_alignment_bad_note_error_position_and_identity(self):
        error = self._events()[2].error
        t = BYTE_TABLE['bad_align']
        self.assertEqual(error.n_offset, t['abs_off'])
        self.assertEqual(error.error_offset, t['boundary_off'])
        self.assertEqual(error.reason, REASON_ALIGNMENT)
        self.assertEqual(error.n_namesz, t['namesz'])
        self.assertEqual(error.n_descsz, t['descsz'])
        self.assertEqual(error.n_type_raw, t['ntype'])
        # The e_type=ET_CORE enum maps type 3 to NT_PRPSINFO.
        self.assertEqual(error.n_type, 'NT_PRPSINFO')

    def test_suffix_structured_note_matches_byte_table(self):
        note = self._events()[3].note
        t = BYTE_TABLE['suffix']
        expected = t['pr']
        self.assertEqual(note['n_offset'], t['abs_off'])
        self.assertEqual(note['n_namesz'], t['namesz'])
        self.assertEqual(note['n_descsz'], t['descsz'])
        self.assertEqual(note['n_type'], 'NT_PRPSINFO')
        self.assertEqual(note['n_type_raw'], t['ntype'])
        self.assertEqual(note['n_name'], 'CORE')
        self.assertEqual(note['n_size'], t['n_size'])
        self.assertEqual(note['n_descdata'], t['desc'])

        desc = note['n_desc']
        self.assertEqual(desc['pr_state'], expected['pr_state'])
        self.assertEqual(desc['pr_sname'], expected['pr_sname'])
        self.assertEqual(desc['pr_zomb'], expected['pr_zomb'])
        self.assertEqual(desc['pr_nice'], expected['pr_nice'])
        self.assertEqual(desc['pr_flag'], expected['pr_flag'])
        self.assertEqual(desc['pr_uid'], expected['pr_uid'])
        self.assertEqual(desc['pr_gid'], expected['pr_gid'])
        self.assertEqual(desc['pr_pid'], expected['pr_pid'])
        self.assertEqual(desc['pr_ppid'], expected['pr_ppid'])
        self.assertEqual(desc['pr_pgrp'], expected['pr_pgrp'])
        self.assertEqual(desc['pr_sid'], expected['pr_sid'])
        self.assertEqual(desc['pr_fname'], expected['pr_fname'])
        self.assertEqual(desc['pr_psargs'], expected['pr_psargs'])

    def test_iter_notes_collector_gate(self):
        errors = []
        notes = list(self.segment.iter_notes(errors))
        self.assertEqual([n['n_offset'] for n in notes],
                         [BYTE_TABLE['prefix']['abs_off'],
                          BYTE_TABLE['suffix']['abs_off']])
        self.assertEqual([n['n_name'] for n in notes], ['TST', 'CORE'])
        self.assertEqual(len(errors), 2)
        # The first error position is the first damaged note's header.
        self.assertEqual(errors[0].n_offset, BYTE_TABLE['first_error_off'])
        self.assertEqual([e.reason for e in errors],
                         [REASON_FRAME_TRUNCATED, REASON_ALIGNMENT])
        self.assertEqual([e.n_offset for e in errors],
                         [BYTE_TABLE['trunc_desc']['abs_off'],
                          BYTE_TABLE['bad_align']['abs_off']])

    def test_module_level_iter_notes_with_collector(self):
        errors = []
        notes = list(iter_notes(
            self.elf, self.segment['p_offset'],
            self.segment['p_filesz'], errors=errors))
        self.assertEqual([n['n_offset'] for n in notes],
                         [0x200, BYTE_TABLE['suffix']['abs_off']])
        self.assertEqual(len(errors), 2)
        self.assertEqual(errors[0].error_offset,
                         BYTE_TABLE['trunc_desc']['error_off'])

    def test_default_iter_notes_does_not_raise(self):
        # Historical three-argument call shape: corrupt notes are skipped.
        notes = list(iter_notes(self.elf, NOTE_ABS, len(self.blob)))
        self.assertEqual(len(notes), 2)
        self.assertEqual(notes[0]['n_descdata'], PREFIX_DESC)
        self.assertEqual(notes[1]['n_desc']['pr_pid'], 4242)

    def test_repeated_reads_are_stable(self):
        first = [(e.note['n_offset'] if e.note else e.error.n_offset,
                  'note' if e.note else e.error.reason)
                 for e in self._events()]
        second = [(e.note['n_offset'] if e.note else e.error.n_offset,
                   'note' if e.note else e.error.reason)
                  for e in self._events()]
        self.assertEqual(first, second)

        errors_a = []
        notes_a = list(self.segment.iter_notes(errors_a))
        errors_b = []
        notes_b = list(self.segment.iter_notes(errors_b))
        self.assertEqual(
            [n['n_offset'] for n in notes_a],
            [n['n_offset'] for n in notes_b])
        self.assertEqual(
            [(e.n_offset, e.error_offset, e.reason) for e in errors_a],
            [(e.n_offset, e.error_offset, e.reason) for e in errors_b])

    def test_interleaved_generators_do_not_leak_state(self):
        # Pause one event generator after the good prefix, run a complete
        # independent traversal over the same ELFFile/stream, then drain
        # the paused generator. Its remaining sequence must be intact.
        gen = self.segment.iter_note_events()
        first_event = next(gen)
        self.assertEqual(first_event.note['n_offset'], 0x200)

        other_events = list(self.segment.iter_note_events())
        self.assertEqual(len(other_events), 4)

        rest = list(gen)
        self.assertEqual(len(rest), 3)
        self.assertIsInstance(rest[0].error, NoteParseError)
        self.assertEqual(rest[0].error.n_offset,
                         BYTE_TABLE['trunc_desc']['abs_off'])
        self.assertIsInstance(rest[1].error, NoteParseError)
        self.assertEqual(rest[1].error.n_offset,
                         BYTE_TABLE['bad_align']['abs_off'])
        self.assertEqual(rest[2].note['n_offset'],
                         BYTE_TABLE['suffix']['abs_off'])

    def test_suffix_value_not_contaminated_by_bad_note_bytes(self):
        note = self._events()[3].note
        # The alignment-damaged N2 body is 0xc2 fill; the suffix decoder
        # must see only its own bounded descriptor.
        self.assertEqual(note['n_desc']['pr_fname'], SUFFIX_FNAME)
        self.assertNotIn(b'\xc2', note['n_descdata'])
        self.assertEqual(note['n_descdata'], SUFFIX_DESC)

    def test_note_section_api_matches_segment_api(self):
        section_header = Container(
            sh_name=0, sh_type=7, sh_flags=0, sh_addr=0,
            sh_offset=self.segment['p_offset'],
            sh_size=self.segment['p_filesz'],
            sh_link=0, sh_info=0, sh_addralign=4, sh_entsize=0)
        section = NoteSection(section_header, '.note.recovery', self.elf)

        events = list(section.iter_note_events())
        self.assertEqual([e.note['n_offset'] if e.note else e.error.n_offset
                          for e in events],
                         [0x200,
                          BYTE_TABLE['trunc_desc']['abs_off'],
                          BYTE_TABLE['bad_align']['abs_off'],
                          BYTE_TABLE['suffix']['abs_off']])
        errors = []
        notes = list(section.iter_notes(errors))
        self.assertEqual([n['n_offset'] for n in notes],
                         [0x200, BYTE_TABLE['suffix']['abs_off']])
        self.assertEqual(len(errors), 2)


class TestEmptyAndUnknownNotes(unittest.TestCase):
    """ Compatibility: empty notes and unknown type values. """

    def test_empty_note_is_preserved(self):
        blob = pack_nhdr(0, 0, 0)
        reader = make_direct_reader(blob)
        events = list(iter_note_events(reader, 0, len(blob)))
        self.assertEqual(len(events), 1)
        note = events[0].note
        self.assertIsNotNone(note)
        self.assertEqual(note['n_name'], '')
        self.assertEqual(note['n_type'], 0)
        self.assertIsInstance(note['n_type'], int)
        self.assertEqual(note['n_descsz'], 0)
        self.assertEqual(note['n_desc'], '')
        self.assertEqual(note['n_descdata'], b'')
        self.assertEqual(note['n_offset'], 0)
        self.assertEqual(note['n_size'], 12)

    def test_empty_note_then_good_note_continues(self):
        empty = pack_nhdr(0, 0, 0)
        good = build_note_bytes(b'OK\x00', b'data', 0x1234)
        blob = empty + good
        reader = make_direct_reader(blob)
        errors = []
        notes = list(iter_notes(reader, 0, len(blob), errors))
        self.assertEqual(errors, [])
        self.assertEqual([n['n_offset'] for n in notes], [0, 12])
        self.assertEqual(notes[0]['n_name'], '')
        self.assertEqual(notes[1]['n_name'], 'OK')
        self.assertEqual(notes[1]['n_type'], 0x1234)
        self.assertEqual(notes[1]['n_descdata'], b'data')

    def test_unknown_type_and_odd_desc_alignment(self):
        desc = b'hello'  # 5 bytes -> 3 padding bytes on disk
        blob = build_note_bytes(b'UNK\x00', desc, 0xCAFEBABE)
        reader = make_direct_reader(blob)
        events = list(iter_note_events(reader, 0, len(blob)))
        self.assertEqual(len(events), 1)
        self.assertIsNone(events[0].error)
        note = events[0].note
        self.assertEqual(note['n_name'], 'UNK')
        self.assertEqual(note['n_type'], 0xCAFEBABE)
        self.assertIsInstance(note['n_type'], int)
        self.assertEqual(note['n_type_raw'], 0xCAFEBABE)
        self.assertEqual(note['n_descsz'], 5)
        self.assertEqual(note['n_descdata'], desc)
        self.assertEqual(note['n_desc'].encode('latin-1'), desc)
        self.assertEqual(note['n_size'], 12 + 4 + 8)

    def test_garbage_alignment_padding_content_is_ignored(self):
        # Odd name (3 bytes -> 1 pad) and odd descriptor (5 bytes -> 3 pad);
        # fill the alignment padding with non-zero garbage instead of zeros.
        # Framing is driven by the declared sizes, so the note parses cleanly.
        desc = b'hello'
        blob = build_note_bytes(
            b'AB\x00', desc, 0x42,
            name_pad=b'\xdd', desc_pad=b'\xee\xee\xee')
        reader = make_direct_reader(blob)
        events = list(iter_note_events(reader, 0, len(blob)))
        self.assertEqual(len(events), 1)
        self.assertIsNone(events[0].error)
        note = events[0].note
        self.assertEqual(note['n_name'], 'AB')
        self.assertEqual(note['n_type'], 0x42)
        self.assertEqual(note['n_descdata'], desc)


class TestLegacyStructuredDescriptions(unittest.TestCase):
    """ Existing structured decoders keep working from bounded descriptors. """

    def test_gnu_abi_tag(self):
        desc = struct.pack('<IIII', 0, 2, 6, 32)  # Linux 2.6.32
        blob = build_note_bytes(b'GNU\x00', desc, 1)  # NT_GNU_ABI_TAG
        reader = make_direct_reader(blob, e_type='ET_EXEC')
        events = list(iter_note_events(reader, 0, len(blob)))
        self.assertIsNone(events[0].error)
        note = events[0].note
        self.assertEqual(note['n_type'], 'NT_GNU_ABI_TAG')
        abi = note['n_desc']
        # Elf_abi's first field is enum-mapped exactly as in the historical
        # parser; the remaining integer fields are unchanged.
        self.assertEqual(abi['abi_os'], 'ELF_NOTE_OS_LINUX')
        self.assertEqual(abi['abi_major'], 2)
        self.assertEqual(abi['abi_minor'], 6)
        self.assertEqual(abi['abi_tiny'], 32)

    def test_gnu_build_id_hex_rendering(self):
        desc = bytes(bytearray(range(16)))
        blob = build_note_bytes(b'GNU\x00', desc, 3)  # NT_GNU_BUILD_ID
        reader = make_direct_reader(blob, e_type='ET_EXEC')
        note = list(iter_notes(reader, 0, len(blob)))[0]
        self.assertEqual(note['n_type'], 'NT_GNU_BUILD_ID')
        self.assertEqual(note['n_desc'], desc.hex())

    def test_nt_file_with_one_mapping(self):
        filename = b'/bin/recovery\x00'
        desc = struct.pack('<QQ', 1, 4096)
        desc += struct.pack('<QQQ', 0x00400000, 0x00401000, 0)
        desc += filename
        # 16 + 24 + 14 = 54 -> 2 alignment pad bytes
        blob = build_note_bytes(b'CORE\x00', desc, 0x46494c45)  # NT_FILE
        reader = make_direct_reader(blob, e_type='ET_CORE')
        events = list(iter_note_events(reader, 0, len(blob)))
        self.assertIsNone(events[0].error, events[0].error)
        note = events[0].note
        self.assertEqual(note['n_type'], 'NT_FILE')
        nt_file = note['n_desc']
        self.assertEqual(nt_file['num_map_entries'], 1)
        self.assertEqual(nt_file['page_size'], 4096)
        entry = nt_file['Elf_Nt_File_Entry'][0]
        self.assertEqual(entry['vm_start'], 0x00400000)
        self.assertEqual(entry['vm_end'], 0x00401000)
        self.assertEqual(entry['page_offset'], 0)
        self.assertEqual(nt_file['filename'][0], b'/bin/recovery')

    def test_unterminated_name_is_preserved(self):
        name = b'GNUGNUXX'  # 8 bytes, no NUL terminator
        desc = b'\x01\x02\x03\x04'
        blob = pack_nhdr(len(name), len(desc), 0x1234) + name + desc
        reader = make_direct_reader(blob)
        note = list(iter_notes(reader, 0, len(blob)))[0]
        self.assertEqual(note['n_name'], 'GNUGNUXX')
        self.assertEqual(note['n_descdata'], desc)


class TestDamageKindsAndResync(unittest.TestCase):
    """ Each corruption class terminates only its own note and the walker
        reaches the following complete note.
    """

    def test_truncated_header_reports_position_and_keeps_prefix(self):
        good = build_note_bytes(b'PRE\x00', b'prefix', 0x77)
        blob = good + b'\x00' * 7  # fewer than 12 header bytes remain
        reader = make_direct_reader(blob)
        events = list(iter_note_events(reader, 0, len(blob)))
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0].note['n_name'], 'PRE')
        error = events[1].error
        self.assertEqual(error.reason, REASON_HEADER_TRUNCATED)
        self.assertEqual(error.n_offset, len(good))
        self.assertEqual(error.error_offset, len(good))

    def test_malformed_inner_structure_isolated_then_suffix_reached(self):
        prefix = build_note_bytes(b'PRE\x00', b'prefix-bytes', 0x77)

        # A CORE NT_PRPSINFO note whose descriptor declares only 16 bytes
        # although the fixed structure needs 136: bounded decode fails.
        bad_off = len(prefix)
        bad_name = b'CORE\x00' + b'\x00' * 3  # namesz=5 -> disk 8
        bad_desc = b'\x5a' * 16
        bad = pack_nhdr(5, 16, 3) + bad_name + bad_desc
        bad_frame_len = 12 + 8 + 16
        self.assertEqual(len(bad), bad_frame_len)

        # Following complete note: a GNU build-id inside the ET_CORE stream
        # (type 3 collides with NT_PRPSINFO in the CORE enum, but owner
        # resolution restores NT_GNU_BUILD_ID).
        suffix_desc = bytes(bytearray(range(16)))
        suffix = build_note_bytes(b'GNU\x00', suffix_desc, 3)

        blob = prefix + bad + suffix
        reader = make_direct_reader(blob, e_type='ET_CORE')
        errors = []
        notes = list(iter_notes(reader, 0, len(blob), errors))

        self.assertEqual([n['n_offset'] for n in notes],
                         [0, bad_off + bad_frame_len])
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0].reason, REASON_INNER_STRUCTURE)
        self.assertEqual(errors[0].n_offset, bad_off)
        self.assertEqual(errors[0].error_offset, bad_off + 12 + 8)
        self.assertIsNotNone(errors[0].cause)
        self.assertEqual(notes[1]['n_type'], 'NT_GNU_BUILD_ID')
        self.assertEqual(notes[1]['n_desc'], suffix_desc.hex())

        events = list(iter_note_events(reader, 0, len(blob)))
        self.assertEqual(
            [e.note['n_offset'] if e.note else e.error.n_offset
             for e in events],
            [0, bad_off, bad_off + bad_frame_len])

    def test_frame_overrun_with_no_later_anchor_ends_cleanly(self):
        # Header claims a huge descriptor; no further record exists.
        blob = build_note_bytes(b'BAD\x00', b'x', 1)
        # Rebuild with an inflated descsz while keeping a small body.
        blob = pack_nhdr(4, 0x1000, 1) + b'BAD\x00' + b'x'
        reader = make_direct_reader(blob)
        events = list(iter_note_events(reader, 0, len(blob)))
        self.assertEqual(len(events), 1)
        self.assertIsNone(events[0].note)
        self.assertEqual(events[0].error.reason, REASON_FRAME_TRUNCATED)
        self.assertEqual(events[0].error.n_offset, 0)


@unittest.skipUnless(
    os.path.exists(os.path.join('test', 'testfiles_for_unittests',
                                'core_linux64.elf')),
    'core_linux64.elf fixture is unavailable')
class TestRepositoryCoreFixture(unittest.TestCase):
    """ The shipped core dump keeps parsing through the recovery walker with
        no false errors, including the process/thread and NT_FILE data.
    """

    def setUp(self):
        self._file = open(os.path.join(
            'test', 'testfiles_for_unittests', 'core_linux64.elf'), 'rb')
        self.elf = ELFFile(self._file)

    def tearDown(self):
        self._file.close()

    def test_core_notes_have_no_recovery_errors(self):
        total_notes = 0
        all_errors = []
        for segment in self.elf.iter_segments():
            if not isinstance(segment, NoteSegment):
                continue
            events = list(segment.iter_note_events())
            total_notes += sum(1 for e in events if e.note is not None)
            all_errors.extend(e.error for e in events if e.error is not None)
        self.assertEqual(all_errors, [])
        self.assertEqual(total_notes, 7)

    def test_core_thread_and_file_data_still_present(self):
        prpsinfo = None
        nt_file = None
        for segment in self.elf.iter_segments():
            if not isinstance(segment, NoteSegment):
                continue
            for note in segment.iter_notes():
                if note['n_type'] == 'NT_PRPSINFO':
                    prpsinfo = note['n_desc']
                elif note['n_type'] == 'NT_FILE':
                    nt_file = note['n_desc']
        self.assertIsNotNone(prpsinfo)
        self.assertEqual(prpsinfo['pr_pid'], 23395)
        self.assertEqual(prpsinfo['pr_ppid'], 23187)
        self.assertEqual(prpsinfo['pr_fname'],
                         b'coredump_self\x00\x00\x00')
        self.assertIsNotNone(nt_file)
        self.assertEqual(nt_file['num_map_entries'], 10)
        self.assertEqual(len(nt_file['filename']), 10)
        self.assertEqual(nt_file['filename'][0],
                         b'/home/max42/pyelftools/test/coredump_self')


@unittest.skipUnless(
    os.path.exists(os.path.join('test', 'testfiles_for_unittests',
                                'android_dyntags.elf')),
    'android_dyntags.elf fixture is unavailable')
class TestRepositoryAndroidFixture(unittest.TestCase):
    """ The Android ident note (type 1 in the Android owner namespace) is a
        complete 4-byte raw note and must not be mis-dispatched as an
        NT_GNU_ABI_TAG structure or reported as a recovery error.
    """

    def setUp(self):
        self._file = open(os.path.join(
            'test', 'testfiles_for_unittests', 'android_dyntags.elf'), 'rb')
        self.elf = ELFFile(self._file)

    def tearDown(self):
        self._file.close()

    def test_android_ident_note(self):
        sections = [s for s in self.elf.iter_sections()
                    if isinstance(s, NoteSection)]
        self.assertTrue(sections)
        for section in sections:
            events = list(section.iter_note_events())
            self.assertEqual([e.error for e in events if e.error], [])

        ident = next(s for s in sections if s.name == '.note.android.ident')
        events = list(ident.iter_note_events())
        self.assertEqual(len(events), 1)
        note = events[0].note
        self.assertEqual(note['n_name'], 'Android')
        self.assertEqual(note['n_type'], 'NT_VERSION')
        self.assertEqual(note['n_descsz'], 4)
        self.assertEqual(note['n_descdata'], b'\x17\x00\x00\x00')


if __name__ == '__main__':
    unittest.main(verbosity=2)
