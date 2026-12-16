"""Pick a camera by name instead of OpenCV's index.

OpenCV's AVFoundation backend numbers cameras by taking
AVCaptureDevice.devicesWithMediaType for video plus muxed devices and sorting
them by uniqueID (orderedVideoCaptureDevices in cap_avfoundation_mac.mm). We
build the same list to map names to indices. The system order is different, so
don't rely on it. Default: the built-in camera, never an iPhone (Continuity Camera).
"""

import AVFoundation as AV

BUILT_IN = "AVCaptureDeviceTypeBuiltInWideAngleCamera"


def list_cameras() -> list[tuple[int, str, str]]:
    devs = list(AV.AVCaptureDevice.devicesWithMediaType_(AV.AVMediaTypeVideo))
    devs += list(AV.AVCaptureDevice.devicesWithMediaType_(AV.AVMediaTypeMuxed))
    devs.sort(key=lambda d: str(d.uniqueID()))
    return [(i, str(d.localizedName()), str(d.deviceType())) for i, d in enumerate(devs)]


def resolve(spec: str | None) -> tuple[int, str]:
    """spec: None (built-in), an index, or part of a camera name."""
    cams = list_cameras()
    if not cams:
        raise SystemExit("No cameras found.")
    if spec is None:
        for i, name, kind in cams:
            if kind == BUILT_IN:
                return i, name
        raise SystemExit("No built-in camera found. Use --camera with one of:\n" + fmt(cams))
    if spec.isdigit():
        i = int(spec)
        match = [c for c in cams if c[0] == i]
    else:
        match = [c for c in cams if spec.lower() in c[1].lower()]
    if not match:
        raise SystemExit(f"No camera matches {spec!r}. Available:\n" + fmt(cams))
    return match[0][0], match[0][1]


def fmt(cams) -> str:
    return "\n".join(f"  {i}: {name}  ({kind.removeprefix('AVCaptureDeviceType')})" for i, name, kind in cams)
