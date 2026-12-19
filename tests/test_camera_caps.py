"""Năng lực camera khai trong hello (17/12, OV3660) và khung âm thanh khẩn 0x05."""

from live import camera_caps, protocol
from live.ws_adapter import LiveSocket


def test_legacy_hello_is_ov2640_uxga():
    caps = camera_caps.parse({"t": "hello", "device": "g"})
    assert caps == camera_caps.DEFAULT
    assert caps.max_size == "uxga" and not caps.urgent_audio and not caps.declared
    assert caps.fit("qxga") == "uxga"
    assert caps.fit("vga") == "vga"


def test_ov3660_hello():
    caps = camera_caps.parse({"camera": {"sensor": "OV3660", "max": "qxga"}, "urgent_audio": True})
    assert caps.sensor == "ov3660" and caps.max_size == "qxga" and caps.urgent_audio and caps.declared
    assert caps.fit("qxga") == "qxga"
    assert caps.fit("uxga") == "uxga"
    assert caps.fit("khong-co") == "qxga"
    assert caps.largest("uxga") == "uxga"
    assert camera_caps.width("qxga") == 2048


def test_xiao_ov2640_svga_hello():
    """Kính XIAO 16/12: OV2640 nén JPEG bằng phần mềm, frame buffer chỉ tới SVGA -> không bao giờ xin lớn hơn 800 px."""
    caps = camera_caps.parse({"camera": {"sensor": "ov2640", "max": "svga"}, "urgent_audio": True})
    assert caps.sensor == "ov2640" and caps.max_size == "svga" and caps.urgent_audio and caps.declared
    for size in ("qxga", "uxga", "sxga", "hd", "xga", "svga", "khong-co"):
        assert caps.fit(size) == "svga"
    assert caps.fit("vga") == "vga" and caps.fit("qvga") == "qvga"
    assert camera_caps.width(caps.fit("qxga")) == 800


def test_bad_values_fall_back():
    caps = camera_caps.parse({"camera": {"max": "8k"}, "urgent_audio": "yes"})
    assert caps.max_size == "uxga" and not caps.urgent_audio
    assert camera_caps.parse({"camera": "ov3660"}).max_size == "uxga"


def test_live_socket_carries_caps():
    async def send(_):
        return None

    caps = camera_caps.parse({"camera": {"sensor": "ov3660", "max": "qxga"}})
    assert camera_caps.of(LiveSocket(send, send, camera=caps)) is caps
    assert camera_caps.of(object()) is camera_caps.DEFAULT


def test_urgent_audio_frame():
    assert protocol.urgent_audio(b"\x01\x02") == b"\x05\x01\x02"
