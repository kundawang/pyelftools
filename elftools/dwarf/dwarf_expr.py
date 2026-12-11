#-------------------------------------------------------------------------------
# elftools: dwarf/dwarf_expr.py
#
# Decoding DWARF expressions
#
# Eli Bendersky (eliben@gmail.com)
# This code is in the public domain
#-------------------------------------------------------------------------------
from ..common.py3compat import BytesIO, iteritems
from ..common.utils import struct_parse, bytelist2string
from ..common.exceptions import DWARFExprParseError, ELFParseError


# DWARF expression opcodes. name -> opcode mapping
DW_OP_name2opcode = dict(
    DW_OP_addr=0x03,
    DW_OP_deref=0x06,
    DW_OP_const1u=0x08,
    DW_OP_const1s=0x09,
    DW_OP_const2u=0x0a,
    DW_OP_const2s=0x0b,
    DW_OP_const4u=0x0c,
    DW_OP_const4s=0x0d,
    DW_OP_const8u=0x0e,
    DW_OP_const8s=0x0f,
    DW_OP_constu=0x10,
    DW_OP_consts=0x11,
    DW_OP_dup=0x12,
    DW_OP_drop=0x13,
    DW_OP_over=0x14,
    DW_OP_pick=0x15,
    DW_OP_swap=0x16,
    DW_OP_rot=0x17,
    DW_OP_xderef=0x18,
    DW_OP_abs=0x19,
    DW_OP_and=0x1a,
    DW_OP_div=0x1b,
    DW_OP_minus=0x1c,
    DW_OP_mod=0x1d,
    DW_OP_mul=0x1e,
    DW_OP_neg=0x1f,
    DW_OP_not=0x20,
    DW_OP_or=0x21,
    DW_OP_plus=0x22,
    DW_OP_plus_uconst=0x23,
    DW_OP_shl=0x24,
    DW_OP_shr=0x25,
    DW_OP_shra=0x26,
    DW_OP_xor=0x27,
    DW_OP_bra=0x28,
    DW_OP_eq=0x29,
    DW_OP_ge=0x2a,
    DW_OP_gt=0x2b,
    DW_OP_le=0x2c,
    DW_OP_lt=0x2d,
    DW_OP_ne=0x2e,
    DW_OP_skip=0x2f,
    DW_OP_regx=0x90,
    DW_OP_fbreg=0x91,
    DW_OP_bregx=0x92,
    DW_OP_piece=0x93,
    DW_OP_deref_size=0x94,
    DW_OP_xderef_size=0x95,
    DW_OP_nop=0x96,
    DW_OP_push_object_address=0x97,
    DW_OP_call2=0x98,
    DW_OP_call4=0x99,
    DW_OP_call_ref=0x9a,
    DW_OP_form_tls_address=0x9b,
    DW_OP_call_frame_cfa=0x9c,
    DW_OP_bit_piece=0x9d,
    DW_OP_implicit_value=0x9e,
    DW_OP_stack_value=0x9f,
    DW_OP_implicit_pointer=0xa0,
    DW_OP_addrx=0xa1,
    DW_OP_constx=0xa2,
    DW_OP_entry_value=0xa3,
    DW_OP_const_type=0xa4,
    DW_OP_regval_type=0xa5,
    DW_OP_deref_type=0xa6,
    DW_OP_xderef_type=0xa7,
    DW_OP_convert=0xa8,
    DW_OP_reinterpret=0xa9,
    DW_OP_lo_user=0xe0,
    DW_OP_hi_user=0xff,
)

def _generate_dynamic_values(map, prefix, index_start, index_end, value_start):
    """ Generate values in a map (dict) dynamically. Each key starts with
        a (string) prefix, followed by an index in the inclusive range
        [index_start, index_end]. The values start at value_start.
    """
    for index in range(index_start, index_end + 1):
        name = '%s%s' % (prefix, index)
        value = value_start + index - index_start
        map[name] = value

_generate_dynamic_values(DW_OP_name2opcode, 'DW_OP_lit', 0, 31, 0x30)
_generate_dynamic_values(DW_OP_name2opcode, 'DW_OP_reg', 0, 31, 0x50)
_generate_dynamic_values(DW_OP_name2opcode, 'DW_OP_breg', 0, 31, 0x70)

# opcode -> name mapping
DW_OP_opcode2name = dict((v, k) for k, v in iteritems(DW_OP_name2opcode))


def _build_stack_effects():
    """ Static evaluation-stack effect of each decodable opcode, as
        (values popped, values pushed) per the DWARF spec. Opcodes whose
        effect depends on an argument (DW_OP_pick, DW_OP_rot) are handled
        specially by the visitors and intentionally omitted here.
    """
    effects = {}

    def effect(opname, pops, pushes):
        effects[DW_OP_name2opcode[opname]] = (pops, pushes)

    # Literal / address producers: push one value
    for opname in ['DW_OP_addr', 'DW_OP_const1u', 'DW_OP_const1s',
                   'DW_OP_const2u', 'DW_OP_const2s', 'DW_OP_const4u',
                   'DW_OP_const4s', 'DW_OP_const8u', 'DW_OP_const8s',
                   'DW_OP_constu', 'DW_OP_consts', 'DW_OP_regx',
                   'DW_OP_fbreg', 'DW_OP_push_object_address',
                   'DW_OP_call_frame_cfa']:
        effect(opname, 0, 1)
    for n in range(0, 32):
        effect('DW_OP_lit%s' % n, 0, 1)
        effect('DW_OP_reg%s' % n, 0, 1)
        effect('DW_OP_breg%s' % n, 0, 1)
    effect('DW_OP_bregx', 0, 1)

    # Unary arithmetic / logical operations
    for opname in ['DW_OP_deref', 'DW_OP_abs', 'DW_OP_neg', 'DW_OP_not',
                   'DW_OP_plus_uconst', 'DW_OP_deref_size',
                   'DW_OP_xderef_size', 'DW_OP_form_tls_address']:
        effect(opname, 1, 1)

    # Binary arithmetic / logical operations
    for opname in ['DW_OP_xderef', 'DW_OP_and', 'DW_OP_div',
                   'DW_OP_minus', 'DW_OP_mod', 'DW_OP_mul', 'DW_OP_or',
                   'DW_OP_plus', 'DW_OP_shl', 'DW_OP_shr', 'DW_OP_shra',
                   'DW_OP_xor', 'DW_OP_eq', 'DW_OP_ge', 'DW_OP_gt',
                   'DW_OP_le', 'DW_OP_lt', 'DW_OP_ne']:
        effect(opname, 2, 1)

    # Stack manipulation
    effect('DW_OP_dup', 1, 2)
    effect('DW_OP_drop', 1, 0)
    effect('DW_OP_over', 2, 3)
    effect('DW_OP_swap', 2, 2)

    # Branching: consume the condition
    effect('DW_OP_bra', 1, 0)
    effect('DW_OP_skip', 0, 0)

    # Piece / value composition: consume the located value
    effect('DW_OP_piece', 1, 0)
    effect('DW_OP_bit_piece', 1, 0)
    effect('DW_OP_stack_value', 1, 1)

    # Calls: statically stack-neutral (the callee's effect is unknown)
    effect('DW_OP_call2', 0, 0)
    effect('DW_OP_call4', 0, 0)
    effect('DW_OP_call_ref', 0, 0)

    # No stack effect
    effect('DW_OP_nop', 0, 0)

    return effects


# Static stack-effect table, shared by all visitors
DW_OP_stack_effects = _build_stack_effects()


class GenericExprVisitor(object):
    """ A DWARF expression is a sequence of instructions encoded in a block
        of bytes. This class decodes the sequence into discrete instructions
        with their arguments and allows generic "visiting" to process them.

        Usage: subclass this class, and override the needed methods. The
        easiest way would be to just override _after_visit, which gets passed
        each decoded instruction (with its arguments) in order. Clients of
        the visitor then just execute process_expr. The subclass can keep
        its own internal information updated in _after_visit and provide
        methods to extract it. For a good example of this usage, see the
        ExprDumper class in the descriptions module.

        A more complex usage could be to override visiting methods for
        specific instructions, by placing them into the dispatch table.

        Bounded decoding: every call to process_expr is confined to the bytes
        of the expression passed to it. An unknown opcode or a truncated
        operand raises DWARFExprParseError, whose error_offset points at the
        first byte of the incomplete instruction or illegal opcode. All
        per-expression state is local to the call, so no partial description
        is published on failure and nothing leaks into the next expression.
        Subclasses may enable evaluation-stack checking (see
        StackCheckingExprVisitor) to also reject stack underflow.
    """
    def __init__(self, structs):
        self.structs = structs
        self._init_dispatch_table()
        self.stream = None
        self._cur_opcode = None
        self._cur_opcode_name = None
        self._cur_args = []

    def process_expr(self, expr):
        """ Process (visit) a DWARF expression. expr should be a list of
            (integer) byte values.

            Each expression is decoded independently. On a decoding error
            (unknown opcode or truncated operand), raises
            DWARFExprParseError whose error_offset points at the first
            incomplete instruction or illegal opcode; no partial output is
            published and no state leaks into subsequent calls.
        """
        # All per-expression state is local, so a failure can never leak
        # partial output into the next process_expr call.
        self.stream = BytesIO(bytelist2string(expr))
        pending = []

        while True:
            # Get the next opcode from the stream. If nothing is left in the
            # stream, we're done.
            stream_pos = self.stream.tell()
            byte = self.stream.read(1)
            if len(byte) == 0:
                break

            # Decode the opcode and its name
            self._cur_opcode = ord(byte)
            self._cur_opcode_name = DW_OP_opcode2name.get(
                self._cur_opcode, 'OP:0x%x' % self._cur_opcode)
            # Will be filled in by visitors
            self._cur_args = []

            # Bounded decode: an opcode that has no visitor is not a valid
            # DWARF expression instruction - stop at its first byte instead
            # of silently treating following bytes as more operations.
            if self._cur_opcode not in self._dispatch_table:
                raise DWARFExprParseError(
                    stream_pos,
                    'Unknown DWARF expression opcode 0x%02x at offset %d' % (
                        self._cur_opcode, stream_pos))

            # Hook for subclasses: validate the instruction against the
            # simulated stack before any operand bytes are consumed, so an
            # error is reported at the offending opcode rather than at some
            # later, otherwise-valid byte.
            self._check_stack(self._cur_opcode, stream_pos)

            # Dispatch to a visitor function. A truncated operand makes the
            # underlying struct parser fail; re-raise with the offset of the
            # instruction whose operand is incomplete.
            try:
                visitor = self._dispatch_table[self._cur_opcode]
                visitor(self._cur_opcode, self._cur_opcode_name)
            except ELFParseError as e:
                raise DWARFExprParseError(
                    stream_pos,
                    'Truncated operand for opcode %s at offset %d: %s' % (
                        self._cur_opcode_name, stream_pos, e))

            # Hook for subclasses to update their simulated stack only after
            # the instruction was decoded successfully.
            self._update_stack(self._cur_opcode)

            # Keep the visit output in a local buffer until the whole
            # expression is validated, so a failure later on never publishes
            # a half-description.
            pending.append(
                self._after_visit(
                    self._cur_opcode, self._cur_opcode_name, self._cur_args))

        # Entire expression decoded cleanly - publish the results now.
        for result in pending:
            self._commit_visit(result)

    def _after_visit(self, opcode, opcode_name, args):
        """ Hook invoked (in order) for each successfully decoded
            instruction. Its return value is handed to _commit_visit once
            the whole expression has been validated.
        """
        return None

    def _commit_visit(self, result):
        """ Publish the result of one decoded instruction, after the whole
            expression has been decoded without errors.
        """
        pass

    def _check_stack(self, opcode, offset):
        """ Hook for subclasses: raise DWARFExprParseError if executing this
            opcode would underflow the simulated evaluation stack.
        """
        pass

    def _update_stack(self, opcode):
        """ Hook for subclasses: update the simulated stack after an
            instruction was decoded successfully.
        """
        pass

    def _default_visitor(self, opcode, opcode_name):
        pass

    def _visit_OP_with_no_args(self, opcode, opcode_name):
        self._cur_args = []

    def _visit_OP_addr(self, opcode, opcode_name):
        self._cur_args = [
                struct_parse(self.structs.Dwarf_target_addr(''), self.stream)]

    def _make_visitor_arg_struct(self, struct_arg):
        """ Create a visitor method for an opcode that that accepts a single
            argument, specified by a struct.
        """
        def visitor(opcode, opcode_name):
            self._cur_args = [struct_parse(struct_arg, self.stream)]
        return visitor

    def _make_visitor_arg_struct2(self, struct_arg1, struct_arg2):
        """ Create a visitor method for an opcode that that accepts two
            arguments, specified by structs.
        """
        def visitor(opcode, opcode_name):
            self._cur_args = [
                struct_parse(struct_arg1, self.stream),
                struct_parse(struct_arg2, self.stream)]
        return visitor

    def _init_dispatch_table(self):
        self._dispatch_table = {}
        def add(opcode_name, func):
            self._dispatch_table[DW_OP_name2opcode[opcode_name]] = func

        add('DW_OP_addr', self._visit_OP_addr)
        add('DW_OP_const1u',
            self._make_visitor_arg_struct(self.structs.Dwarf_uint8('')))
        add('DW_OP_const1s',
            self._make_visitor_arg_struct(self.structs.Dwarf_int8('')))
        add('DW_OP_const2u',
            self._make_visitor_arg_struct(self.structs.Dwarf_uint16('')))
        add('DW_OP_const2s',
            self._make_visitor_arg_struct(self.structs.Dwarf_int16('')))
        add('DW_OP_const4u',
            self._make_visitor_arg_struct(self.structs.Dwarf_uint32('')))
        add('DW_OP_const4s',
            self._make_visitor_arg_struct(self.structs.Dwarf_int32('')))
        add('DW_OP_const8u',
            self._make_visitor_arg_struct2(
                self.structs.Dwarf_uint32(''),
                self.structs.Dwarf_uint32('')))
        add('DW_OP_const8s',
            self._make_visitor_arg_struct2(
                self.structs.Dwarf_int32(''),
                self.structs.Dwarf_int32('')))
        add('DW_OP_constu',
            self._make_visitor_arg_struct(self.structs.Dwarf_uleb128('')))
        add('DW_OP_consts',
            self._make_visitor_arg_struct(self.structs.Dwarf_sleb128('')))
        add('DW_OP_pick',
            self._make_visitor_arg_struct(self.structs.Dwarf_uint8('')))
        add('DW_OP_plus_uconst',
            self._make_visitor_arg_struct(self.structs.Dwarf_uleb128('')))
        add('DW_OP_bra',
            self._make_visitor_arg_struct(self.structs.Dwarf_int16('')))
        add('DW_OP_skip',
            self._make_visitor_arg_struct(self.structs.Dwarf_int16('')))

        for opname in [ 'DW_OP_deref', 'DW_OP_dup', 'DW_OP_drop', 'DW_OP_over',
                        'DW_OP_swap', 'DW_OP_swap', 'DW_OP_rot', 'DW_OP_xderef',
                        'DW_OP_abs', 'DW_OP_and', 'DW_OP_div', 'DW_OP_minus',
                        'DW_OP_mod', 'DW_OP_mul', 'DW_OP_neg', 'DW_OP_not',
                        'DW_OP_or', 'DW_OP_plus', 'DW_OP_shl', 'DW_OP_shr',
                        'DW_OP_shra', 'DW_OP_xor', 'DW_OP_eq', 'DW_OP_ge',
                        'DW_OP_gt', 'DW_OP_le', 'DW_OP_lt', 'DW_OP_ne',
                        'DW_OP_nop',
                        'DW_OP_push_object_address', 'DW_OP_form_tls_address',
                        'DW_OP_call_frame_cfa']:
            add(opname, self._visit_OP_with_no_args)

        for n in range(0, 32):
            add('DW_OP_lit%s' % n, self._visit_OP_with_no_args)
            add('DW_OP_reg%s' % n, self._visit_OP_with_no_args)
            add('DW_OP_breg%s' % n,
                self._make_visitor_arg_struct(self.structs.Dwarf_sleb128('')))

        add('DW_OP_fbreg',
            self._make_visitor_arg_struct(self.structs.Dwarf_sleb128('')))
        add('DW_OP_regx',
            self._make_visitor_arg_struct(self.structs.Dwarf_uleb128('')))
        add('DW_OP_bregx',
            self._make_visitor_arg_struct2(
                self.structs.Dwarf_uleb128(''),
                self.structs.Dwarf_sleb128('')))
        add('DW_OP_piece',
            self._make_visitor_arg_struct(self.structs.Dwarf_uleb128('')))
        add('DW_OP_bit_piece',
            self._make_visitor_arg_struct2(
                self.structs.Dwarf_uleb128(''),
                self.structs.Dwarf_uleb128('')))
        add('DW_OP_deref_size',
            self._make_visitor_arg_struct(self.structs.Dwarf_int8('')))
        add('DW_OP_xderef_size',
            self._make_visitor_arg_struct(self.structs.Dwarf_int8('')))
        add('DW_OP_call2',
            self._make_visitor_arg_struct(self.structs.Dwarf_uint16('')))
        add('DW_OP_call4',
            self._make_visitor_arg_struct(self.structs.Dwarf_uint32('')))
        add('DW_OP_call_ref',
            self._make_visitor_arg_struct(self.structs.Dwarf_offset('')))


class StackCheckingExprVisitor(GenericExprVisitor):
    """ A GenericExprVisitor that additionally simulates the DWARF
        evaluation stack and rejects expressions which underflow it.

        The simulated stack is private to each process_expr call and always
        starts empty. If an instruction requires more values than are on the
        stack, DWARFExprParseError is raised - before that instruction's
        operands are consumed - with error_offset pointing at the opcode's
        first byte. A failure publishes no partial results and leaves no
        stack values behind, so the next process_expr call again starts from
        an empty stack.
    """
    def __init__(self, structs):
        super(StackCheckingExprVisitor, self).__init__(structs)
        # Depth of the simulated stack for the expression currently being
        # decoded; 0 before every call and after any failure.
        self._stack_depth = 0

    def _instruction_pops(self, opcode):
        """ Number of evaluation-stack values consumed by this opcode.
        """
        # DW_OP_pick indexes the stack without removing entries, but
        # requires at least one value to exist.
        if opcode == DW_OP_name2opcode['DW_OP_pick']:
            return 1
        # DW_OP_rot rotates the top three entries.
        if opcode == DW_OP_name2opcode['DW_OP_rot']:
            return 3
        return DW_OP_stack_effects[opcode][0]

    def _instruction_pushes(self, opcode):
        """ Number of evaluation-stack values produced by this opcode.
        """
        if opcode == DW_OP_name2opcode['DW_OP_pick']:
            return 1
        if opcode == DW_OP_name2opcode['DW_OP_rot']:
            return 3
        return DW_OP_stack_effects[opcode][1]

    def _check_stack(self, opcode, offset):
        pops = self._instruction_pops(opcode)
        if self._stack_depth < pops:
            raise DWARFExprParseError(
                offset,
                'DWARF expression stack underflow at opcode %s '
                '(offset %d)' % (
                    DW_OP_opcode2name.get(opcode, 'OP:0x%x' % opcode),
                    offset))

    def _update_stack(self, opcode):
        self._stack_depth += (
            self._instruction_pushes(opcode) - self._instruction_pops(opcode))

    def process_expr(self, expr):
        # The simulated stack is fully local to this call: it starts empty
        # for every expression and, since a failure raises out of this method
        # before any assignment can escape, leaves no stack values behind for
        # the next expression.
        self._stack_depth = 0
        try:
            super(StackCheckingExprVisitor, self).process_expr(expr)
        except DWARFExprParseError:
            # A failed expression leaves no stack state behind, and subclasses
            # get a hook to discard any per-expression traces they gathered.
            self._stack_depth = 0
            self._discard_expression_state()
            raise

    def _discard_expression_state(self):
        """ Hook invoked when an expression fails before completion, so
            subclasses can drop any state collected for that expression.
        """
        pass

    @property
    def stack_depth(self):
        """ Depth of the simulated evaluation stack: 0 before each call and
            after any failure, otherwise the depth at the end of the most
            recent successfully decoded expression.
        """
        return self._stack_depth
