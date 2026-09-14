"""Typed interface to the research-only OHLC batch simulator."""
import ctypes
from pathlib import Path
import numpy as np

GRID = np.array([.25,.5,.75,1.,1.25,1.5,2.,2.5,3.,4.,5.])
MODES = {'time':0, 'stop_only':1, 'sl_tp':2, 'trailing':3}
_dll = None


def simulate(prices, entries, planned, signs, atr, mode, notional=5000., cost=.85, parameters=None):
    global _dll
    if _dll is None:
        _dll = ctypes.CDLL(str(Path(__file__).resolve().parents[1]/'x64/Release/exit_grid.dll'))
        pointer = ctypes.c_void_p
        _dll.exit_grid.argtypes = [pointer]*8+[ctypes.c_int64,pointer,pointer,ctypes.c_int,ctypes.c_int,
                                             ctypes.c_double,ctypes.c_double,pointer,pointer,pointer]
        _dll.exit_grid.restype = None
    if parameters is not None:
        sl, aux = (np.ascontiguousarray(x,dtype=np.float64) for x in zip(*parameters))
        if len(sl)==0 or np.any(sl<=0) or not np.isfinite(sl).all() or not np.isfinite(aux).all():
            raise ValueError('Exit parameters must be finite with positive stop distances')
    elif mode == 'time':
        sl, aux = np.array([1.]), np.array([0.])
    elif mode == 'stop_only':
        sl, aux = GRID.copy(), np.zeros(len(GRID))
    else:
        sl, aux = np.repeat(GRID,len(GRID)), np.tile(GRID,len(GRID))
    inputs = [np.ascontiguousarray(x,dtype=np.float64) for x in prices]
    inputs += [np.ascontiguousarray(entries,dtype=np.int64),np.ascontiguousarray(planned,dtype=np.int64),
               np.ascontiguousarray(signs,dtype=np.int8),np.ascontiguousarray(atr,dtype=np.float64)]
    shape=(len(sl),len(entries))
    pnls=np.empty(shape,np.float64); exits=np.empty(shape,np.int64); ambiguous=np.empty(shape,np.uint8)
    _dll.exit_grid(*[x.ctypes.data for x in inputs],len(entries),sl.ctypes.data,aux.ctypes.data,
                   len(sl),MODES[mode],notional,cost,pnls.ctypes.data,exits.ctypes.data,ambiguous.ctypes.data)
    return sl,aux,pnls,exits,ambiguous
