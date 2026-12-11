#-------------------------------------------------------------------------------
# elftools: common/exceptions.py
#
# Exception classes for elftools
#
# Eli Bendersky (eliben@gmail.com)
# This code is in the public domain
#-------------------------------------------------------------------------------
class ELFError(Exception): 
    pass

class ELFRelocationError(ELFError):
    pass
        
class ELFParseError(ELFError):
    pass

class ELFCompressionError(ELFError):
    pass

class DWARFError(Exception):
    pass


class DWARFExprParseError(DWARFError):
    """ A malformed DWARF expression was encountered while decoding.

        error_offset is the byte offset (within the expression's byte
        sequence) of the first incomplete instruction or illegal opcode.
    """
    def __init__(self, error_offset, message):
        self.error_offset = error_offset
        DWARFError.__init__(self, message)
