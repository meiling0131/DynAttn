"""
SwitchableAttnProcessor: wraps a DiT's attention layers with runtime mode switching.

Usage:
    processor = SwitchableAttnProcessor()
    attn_layer.set_processor(processor)

    processor.set_mode('flash')   # or 'linear'
    output = attn_layer(hidden_states)
"""

from .attention import LinearAttnProcessor, FlashAttnProcessor


class SwitchableAttnProcessor:
    """
    Single processor instance shared across one attention layer.
    Delegates to LinearAttnProcessor or FlashAttnProcessor based on current mode.
    """

    MODES = ('linear', 'flash')

    def __init__(self, default_mode: str = 'flash'):
        assert default_mode in self.MODES, f"mode must be one of {self.MODES}"
        self.mode = default_mode
        self._linear = LinearAttnProcessor()
        self._flash = FlashAttnProcessor()

    def set_mode(self, mode: str):
        assert mode in self.MODES, f"mode must be one of {self.MODES}"
        self.mode = mode

    def __call__(self, attn, hidden_states, **kwargs):
        if self.mode == 'linear':
            return self._linear(attn, hidden_states, **kwargs)
        else:
            return self._flash(attn, hidden_states, **kwargs)
