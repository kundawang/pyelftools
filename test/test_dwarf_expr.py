#-------------------------------------------------------------------------------
# elftools tests
#
# Eli Bendersky (eliben@gmail.com)
# This code is in the public domain
#-------------------------------------------------------------------------------
import unittest

from elftools.common.exceptions import DWARFExprParseError
from elftools.dwarf.descriptions import ExprDumper, set_global_machine_arch
from elftools.dwarf.dwarf_expr import (
    GenericExprVisitor, StackCheckingExprVisitor, DW_OP_name2opcode)
from elftools.dwarf.structs import DWARFStructs


class TestExprDumper(unittest.TestCase):
    structs32 = DWARFStructs(
            little_endian=True,
            dwarf_format=32,
            address_size=4)

    def setUp(self):
        self.visitor = ExprDumper(self.structs32)
        set_global_machine_arch('x64')

    def test_basic_single(self):
        self.visitor.process_expr([0x1b])
        self.assertEqual(self.visitor.get_str(),
            'DW_OP_div')

        self.setUp()
        self.visitor.process_expr([0x74, 0x82, 0x01])
        self.assertEqual(self.visitor.get_str(),
            'DW_OP_breg4 (rsi): 130')

        self.setUp()
        self.visitor.process_expr([0x91, 0x82, 0x01])
        self.assertEqual(self.visitor.get_str(),
            'DW_OP_fbreg: 130')

        self.setUp()
        self.visitor.process_expr([0x51])
        self.assertEqual(self.visitor.get_str(),
            'DW_OP_reg1 (rdx)')

        self.setUp()
        self.visitor.process_expr([0x90, 16])
        self.assertEqual(self.visitor.get_str(),
            'DW_OP_regx: 16 (rip)')

        self.setUp()
        self.visitor.process_expr([0x9d, 0x8f, 0x0A, 0x90, 0x01])
        self.assertEqual(self.visitor.get_str(),
            'DW_OP_bit_piece: 1295 144')

    def test_basic_sequence(self):
        self.visitor.process_expr([0x03, 0x01, 0x02, 0, 0, 0x06, 0x06])
        self.assertEqual(self.visitor.get_str(),
            'DW_OP_addr: 201; DW_OP_deref; DW_OP_deref')

        self.setUp()
        self.visitor.process_expr([0x15, 0xFF, 0x0b, 0xf1, 0xff])
        self.assertEqual(self.visitor.get_str(),
            'DW_OP_pick: 255; DW_OP_const2s: -15')

        self.setUp()
        self.visitor.process_expr([0x1d, 0x1e, 0x1d, 0x1e, 0x1d, 0x1e])
        self.assertEqual(self.visitor.get_str(),
            'DW_OP_mod; DW_OP_mul; DW_OP_mod; DW_OP_mul; DW_OP_mod; DW_OP_mul')


class _RecordingVisitor(StackCheckingExprVisitor):
    """ Records successfully committed instructions and the stack depth
        after each of them, for checking against an independent stack table.
    """
    def __init__(self, structs):
        super(_RecordingVisitor, self).__init__(structs)
        self.ops = []
        self.depth_trace = []

    def _after_visit(self, opcode, opcode_name, args):
        return (opcode, opcode_name, list(args))

    def _commit_visit(self, result):
        self.ops.append(result)

    def _update_stack(self, opcode):
        super(_RecordingVisitor, self)._update_stack(opcode)
        # Record the depth while decoding; the buffer is discarded on
        # failure, so a failed expression leaves no trace behind.
        self.depth_trace.append(self.stack_depth)

    def _discard_expression_state(self):
        self.depth_trace = []

    def process_expr(self, expr):
        self.depth_trace = []
        super(_RecordingVisitor, self).process_expr(expr)


class TestBoundedExprDecoding(unittest.TestCase):
    structs32 = DWARFStructs(
            little_endian=True,
            dwarf_format=32,
            address_size=4)
    structs64be = DWARFStructs(
            little_endian=False,
            dwarf_format=64,
            address_size=8)

    def setUp(self):
        set_global_machine_arch('x64')

    #-- truncated operands ------------------------------------------------

    def test_truncated_operands_point_at_instruction_offset(self):
        # expression, structs, offset of the incomplete instruction
        cases = [
            ([0x10, 0x80], self.structs32, 0),              # constu, uleb
            ([0x30, 0x0c, 1, 2], self.structs32, 1),        # lit0; const4u
            ([0x03, 1, 2], self.structs32, 0),              # addr (4 bytes)
            ([0x70, 0x80], self.structs32, 0),              # breg0, sleb
            ([0x9d, 0x8f, 0x0A], self.structs32, 0),        # bit_piece
            ([0x92, 0x01], self.structs32, 0),              # bregx
            ([0x0a, 0x91], self.structs32, 0),              # const2u: 1 of 2 bytes
            ([0x96, 0x08], self.structs32, 1),              # nop; const1u: 0 bytes
            ([0x03, 0, 0, 0], self.structs64be, 0),         # addr (8 bytes)
        ]
        for expr, structs, offset in cases:
            for visitor in (ExprDumper(structs),
                            _RecordingVisitor(structs)):
                with self.assertRaises(DWARFExprParseError) as cm:
                    visitor.process_expr(expr)
                self.assertEqual(
                    cm.exception.error_offset, offset,
                    'expr %r: expected offset %d, got %d' % (
                        expr, offset, cm.exception.error_offset))

    def test_truncated_error_does_not_reach_following_bytes(self):
        # The bytes after the truncated operand are valid opcodes, but the
        # failure must stop at the first incomplete instruction.
        visitor = _RecordingVisitor(self.structs32)
        with self.assertRaises(DWARFExprParseError) as cm:
            # lit0 ok; const4u has only 2 of its 4 operand bytes, followed
            # by otherwise-valid bytes that must never be reached.
            visitor.process_expr([0x30, 0x0c, 1, 2, 0x30])
        self.assertEqual(cm.exception.error_offset, 1)
        self.assertEqual(visitor.ops, [])
        self.assertEqual(visitor.depth_trace, [])

    #-- unknown opcodes ---------------------------------------------------

    def test_unknown_opcode_points_at_its_first_byte(self):
        cases = [
            ([0xfe], 0),
            ([0xe0], 0),                                    # DW_OP_lo_user
            ([0x30, 0xa0, 0x30], 1),                        # implicit_pointer
            ([0x96, 0xff], 1),                              # nop; hi_user
            ([0x30, 0x31, 0xa3, 0x02], 2),                  # entry_value
        ]
        for expr, offset in cases:
            visitor = _RecordingVisitor(self.structs32)
            with self.assertRaises(DWARFExprParseError) as cm:
                visitor.process_expr(expr)
            self.assertEqual(cm.exception.error_offset, offset, expr)
            self.assertEqual(visitor.ops, [])

    #-- stack underflow ---------------------------------------------------

    def test_stack_underflow_offset_is_faulting_opcode(self):
        cases = [
            ([0x1b], 0),                    # div needs 2
            ([0x19], 0),                    # abs needs 1
            ([0x14], 0),                    # over needs 2
            ([0x17], 0),                    # rot needs 3
            ([0x15, 0x00], 0),              # pick needs an entry
            ([0x30, 0x1a], 1),              # and needs 2, one available
            ([0x93, 0x01], 0),              # piece needs a value
            ([0x9d, 0x01, 0x02], 0),        # bit_piece needs a value
            ([0x30, 0x1b, 0x1b], 1),        # first div already underflows
        ]
        for expr, offset in cases:
            visitor = _RecordingVisitor(self.structs32)
            with self.assertRaises(DWARFExprParseError) as cm:
                visitor.process_expr(expr)
            self.assertEqual(cm.exception.error_offset, offset, expr)
            # nothing from the failed expression is published
            self.assertEqual(visitor.ops, [])
            self.assertEqual(visitor.stack_depth, 0)

    def test_underflow_does_not_stop_at_later_valid_byte(self):
        # lit0, then a binary op underflows at offset 1, even though more
        # valid bytes follow.
        visitor = _RecordingVisitor(self.structs32)
        with self.assertRaises(DWARFExprParseError) as cm:
            visitor.process_expr([0x30, 0x22, 0x30, 0x31])
        self.assertEqual(cm.exception.error_offset, 1)

    #-- independent stack table -------------------------------------------

    def test_valid_steps_match_independent_stack_table(self):
        # lit3 lit4 plus dup mul lit0 swap drop piece
        expr = [0x33, 0x34, 0x22, 0x12, 0x1e, 0x30, 0x16, 0x13, 0x93, 0x01]
        expected_names = [
            'DW_OP_lit3', 'DW_OP_lit4', 'DW_OP_plus', 'DW_OP_dup',
            'DW_OP_mul', 'DW_OP_lit0', 'DW_OP_swap', 'DW_OP_drop',
            'DW_OP_piece']
        expected_depth = [1, 2, 1, 2, 1, 2, 2, 1, 0]
        visitor = _RecordingVisitor(self.structs32)
        visitor.process_expr(expr)
        self.assertEqual([op[1] for op in visitor.ops], expected_names)
        self.assertEqual(visitor.depth_trace, expected_depth)
        self.assertEqual(visitor.stack_depth, 0)

    def test_arithmetic_stack_sequences(self):
        # each producer/consumer pair leaves the stack balanced
        visitor = _RecordingVisitor(self.structs32)
        # lit0 lit1 plus -> 1; push lit2; mul -> 1; neg -> 1; drop -> 0
        visitor.process_expr([0x30, 0x31, 0x22, 0x32, 0x1e, 0x1f, 0x13])
        self.assertEqual(visitor.depth_trace,
                         [1, 2, 1, 2, 1, 1, 0])

    def test_register_and_location_forms(self):
        visitor = _RecordingVisitor(self.structs32)
        # reg1 pushes a register location; piece consumes it
        visitor.process_expr([0x51, 0x93, 0x04])
        self.assertEqual(visitor.depth_trace, [1, 0])

        visitor = _RecordingVisitor(self.structs32)
        # fbreg; piece
        visitor.process_expr([0x91, 0x82, 0x01, 0x93, 0x02])
        self.assertEqual(visitor.depth_trace, [1, 0])

        visitor = _RecordingVisitor(self.structs32)
        # regx; bit_piece; call_frame_cfa; piece
        visitor.process_expr(
            [0x90, 16, 0x9d, 0x01, 0x02, 0x9c, 0x93, 0x08])
        self.assertEqual(visitor.depth_trace, [1, 0, 1, 0])

    def test_pick_and_rot_stack_effects(self):
        visitor = _RecordingVisitor(self.structs32)
        # two entries; pick copies one (depth unchanged)
        visitor.process_expr([0x30, 0x31, 0x15, 0x01])
        self.assertEqual(visitor.depth_trace, [1, 2, 2])

        visitor = _RecordingVisitor(self.structs32)
        # three entries; rot reorders them (depth unchanged)
        visitor.process_expr([0x30, 0x31, 0x32, 0x17])
        self.assertEqual(visitor.depth_trace, [1, 2, 3, 3])

    #-- state lifecycle ---------------------------------------------------

    def test_no_half_description_published_on_failure(self):
        dumper = ExprDumper(self.structs32)
        dumper.process_expr([0x30])
        self.assertEqual(dumper.get_str(), 'DW_OP_lit0')
        with self.assertRaises(DWARFExprParseError):
            dumper.process_expr([0x0c, 1, 2])
        # the failed expression must not append any partial string
        self.assertEqual(dumper.get_str(), 'DW_OP_lit0')

    def test_each_expression_starts_with_empty_stack(self):
        visitor = _RecordingVisitor(self.structs32)
        # a failed expression leaves no stack values
        with self.assertRaises(DWARFExprParseError):
            visitor.process_expr([0x30, 0x31, 0x16, 0x13, 0x13, 0x13])
        self.assertEqual(visitor.stack_depth, 0)
        # the next, independent expression is evaluated from an empty stack
        visitor.process_expr([0x30, 0x31, 0x22])
        self.assertEqual(visitor.stack_depth, 1)
        self.assertEqual(len(visitor.ops), 3)
        # a further failure again resets the stack for the next call
        with self.assertRaises(DWARFExprParseError):
            visitor.process_expr([0x1b])
        self.assertEqual(visitor.stack_depth, 0)
        visitor.process_expr([0x33])
        self.assertEqual(visitor.stack_depth, 1)

    def test_repeated_decode_same_error_offset(self):
        offsets = []
        for _ in range(5):
            visitor = _RecordingVisitor(self.structs32)
            with self.assertRaises(DWARFExprParseError) as cm:
                visitor.process_expr([0x30, 0x0c, 1, 2])
            offsets.append(cm.exception.error_offset)
        self.assertEqual(offsets, [1, 1, 1, 1, 1])

    def test_valid_expression_unaffected_by_prior_failure(self):
        visitor = _RecordingVisitor(self.structs32)
        for _ in range(3):
            with self.assertRaises(DWARFExprParseError):
                visitor.process_expr([0x1b])
        visitor.process_expr([0x30, 0x31, 0x22])
        self.assertEqual(
            [op[1] for op in visitor.ops],
            ['DW_OP_lit0', 'DW_OP_lit1', 'DW_OP_plus'])
        self.assertEqual(visitor.stack_depth, 1)

    #-- compatibility -----------------------------------------------------

    def test_generic_visitor_keeps_legacy_format_behavior(self):
        # The base visitor stays format-only: standalone arithmetic opcodes
        # remain decodable; only unknown opcodes/truncation are rejected.
        dumper = ExprDumper(self.structs32)
        dumper.process_expr([0x1d, 0x1e])
        self.assertEqual(dumper.get_str(), 'DW_OP_mod; DW_OP_mul')

    def test_error_is_a_dwarf_error(self):
        from elftools.common.exceptions import DWARFError
        with self.assertRaises(DWARFError):
            _RecordingVisitor(self.structs32).process_expr([0xfe])


if __name__ == '__main__':
    unittest.main()
