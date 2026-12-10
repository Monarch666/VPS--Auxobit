"""Minimal ArduPilot DataFlash binary (.bin) writer for SITL verification."""

from __future__ import annotations

from pathlib import Path
import struct
from typing import Dict, List, Sequence, Tuple

_HEAD1 = 0xA3
_HEAD2 = 0x95
_FMT_MSG_ID = 0x80


def _pack_fixed_str(text: str, length: int) -> bytes:
    raw = text.encode("ascii", errors="replace")[:length]
    return raw + b"\x00" * (length - len(raw))


class DataFlashBinWriter:
    """Writes valid ArduPilot binary DataFlash (.bin) logs readable by pymavlink DFReader."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = open(self.path, "wb")
        self._formats: Dict[str, Tuple[int, str]] = {}
        self._next_id = 1

        # Message type 0x80 defines FMT itself (89 bytes total)
        self._write_fmt_record(_FMT_MSG_ID, 89, "FMT", "BBnNZ", "Type,Length,Name,Format,Columns")

    def close(self) -> None:
        if self._fp is not None:
            self._fp.close()
            self._fp = None  # type: ignore[assignment]

    def __enter__(self) -> "DataFlashBinWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _write_fmt_record(self, msg_id: int, msg_len: int, name: str, fmt: str, columns: str) -> None:
        payload = struct.pack(
            "<BB4s16s64s",
            int(msg_id),
            int(msg_len),
            _pack_fixed_str(name, 4),
            _pack_fixed_str(fmt, 16),
            _pack_fixed_str(columns, 64),
        )
        self._fp.write(bytes([_HEAD1, _HEAD2, _FMT_MSG_ID]) + payload)

    @staticmethod
    def _struct_fmt(df_fmt: str) -> str:
        mapping = {
            "b": "b", "B": "B", "h": "h", "H": "H", "i": "i", "I": "I",
            "f": "f", "d": "d", "q": "q", "Q": "Q", "n": "4s", "N": "16s",
            "Z": "64s", "c": "h", "C": "H", "e": "i", "E": "I", "L": "i", "M": "b",
        }
        return "<" + "".join(mapping[c] for c in df_fmt)

    def register_format(self, name: str, df_fmt: str, columns: str) -> None:
        if name in self._formats:
            return
        msg_id = self._next_id
        self._next_id += 1
        if msg_id == _FMT_MSG_ID:
            msg_id = self._next_id
            self._next_id += 1
        sfmt = self._struct_fmt(df_fmt)
        msg_len = 3 + struct.calcsize(sfmt)
        self._formats[name] = (msg_id, df_fmt)
        self._write_fmt_record(msg_id, msg_len, name, df_fmt, columns)

    def write(self, name: str, *values: object) -> None:
        msg_id, df_fmt = self._formats[name]
        encoded: List[object] = []
        for ch, val in zip(df_fmt, values):
            if ch == "n":
                encoded.append(_pack_fixed_str(str(val), 4))
            elif ch == "N":
                encoded.append(_pack_fixed_str(str(val), 16))
            elif ch == "Z":
                encoded.append(_pack_fixed_str(str(val), 64))
            elif ch in ("c", "e"):
                encoded.append(int(round(float(val) * 100.0)))  # type: ignore[arg-type]
            elif ch in ("C", "E"):
                encoded.append(int(round(float(val) * 100.0)))  # type: ignore[arg-type]
            elif ch == "L":
                encoded.append(int(round(float(val) * 1e7)))  # type: ignore[arg-type]
            elif ch in ("q", "Q", "i", "I", "h", "H", "b", "B", "M"):
                encoded.append(int(val))  # type: ignore[arg-type]
            else:
                encoded.append(float(val))  # type: ignore[arg-type]
        payload = struct.pack(self._struct_fmt(df_fmt), *encoded)
        self._fp.write(bytes([_HEAD1, _HEAD2, msg_id]) + payload)

    def register_standard_ardupilot_formats(self) -> None:
        """Register exact MicroAir 405v2 ArduPilot 4.5.7 FMT schemas."""
        self.register_format("PARM", "QNff", "TimeUS,Name,Value,Default")
        self.register_format("GPS", "QBBIHBcLLeffffB", "TimeUS,I,Status,GMS,GWk,NSats,HDop,Lat,Lng,Alt,Spd,GCrs,VZ,Yaw,U")
        self.register_format("BARO", "QBffcfIffB", "TimeUS,I,Alt,Press,Temp,CRt,SMS,Offset,GndTemp,Health")
        self.register_format("IMU", "QBffffffIIfBBHH", "TimeUS,I,GyrX,GyrY,GyrZ,AccX,AccY,AccZ,EG,EA,T,GH,AH,GHz,AHz")
        self.register_format("ATT", "QccccCCCCB", "TimeUS,DesRoll,Roll,DesPitch,Pitch,DesYaw,Yaw,ErrRP,ErrYaw,AEKF")
        self.register_format("RCIN", "QHHHHHHHHHHHHHH", "TimeUS,C1,C2,C3,C4,C5,C6,C7,C8,C9,C10,C11,C12,C13,C14")
        self.register_format("XKF1", "QBccCfffffffccce", "TimeUS,C,Roll,Pitch,Yaw,VN,VE,VD,dPD,PN,PE,PD,GX,GY,GZ,OH")
        self.register_format("XKF3", "QBcccccchhhccff", "TimeUS,C,IVN,IVE,IVD,IPN,IPE,IPD,IMX,IMY,IMZ,IYAW,IVT,RErr,ErSc")
        self.register_format("XKF4", "QBcccccfffHBIHb", "TimeUS,C,SV,SP,SH,SM,SVT,errRP,OFN,OFE,FS,TS,SS,GPS,PI")
        self.register_format("XKFS", "QBBBBBB", "TimeUS,C,MI,BI,GI,AI,SS")
        self.register_format("VISO", "QfffffffB", "TimeUS,dt,AngDX,AngDY,AngDZ,PosDX,PosDY,PosDZ,Q")
        self.register_format("NVF", "QNf", "TimeUS,Name,Value")
        self.register_format("MSG", "QZ", "TimeUS,Message")

