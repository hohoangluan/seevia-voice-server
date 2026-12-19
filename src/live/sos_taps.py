"""Bấm nút kính 3 lần ngắn liên tiếp = gọi người thân khẩn cấp.

Kính không đếm số lần bấm: mỗi lần bấm là một lượt `turn_start`/`turn_end`, server đếm ở đây theo đồng hồ kính
(`t_press_ms`/`t_release_ms`) nên mạng trễ không làm sai nhịp. Kính không gửi hai mốc này thì không kích hoạt.

Sau khi đã kích hoạt, phiên (`live/device_session.py`) quyết định: bấm dồn dập tiếp khi chưa nghe tới "Bấm nút để huỷ" thì vẫn
là khẩn cấp (`repeat`); bấm rời, hoặc bấm sau khi đã nghe câu đó, thì huỷ.
"""

import config


class SosTaps:
    def __init__(self) -> None:
        self._taps: list[int] = []  # lúc bấm của các lần bấm ngắn gần đây
        self._last_release: int | None = None
        self._muted = False  # vừa huỷ: bấm dồn để huỷ cho chắc không được gọi lại

    def cancelled(self) -> None:
        """Đã nghe "Bấm nút để huỷ" rồi bấm huỷ. Không đếm lại tới khi người dùng ngừng bấm."""
        self._taps.clear()
        self._last_release = None
        self._muted = True

    def released(self, press: object, release: object, repeat: bool) -> str | None:
        """`now`: khẩn cấp ngay. `silent`: khẩn cấp nếu lượt này không có lời. None: lượt thường."""
        last, self._last_release = self._last_release, None
        if type(press) is not int or type(release) is not int or release < press:
            self._taps.clear()
            return None
        self._last_release = release
        short = release - press <= config.BUTTON_SOS_TAP_MAX_MS
        if repeat:
            self._taps.clear()
            self._muted = False
            return "now" if short else "silent"
        if not config.BUTTON_SOS:
            return None
        if self._muted:
            if last is None or press - last <= config.BUTTON_SOS_WINDOW_MS:
                return None
            self._muted = False
        # Giữ lâu là nói; đồng hồ kính đứng hoặc lùi thì không đo được nhịp bấm.
        if not short or (last is not None and press <= last):
            self._taps.clear()
            return None
        self._taps = [t for t in self._taps if release - t <= config.BUTTON_SOS_WINDOW_MS] + [press]
        if len(self._taps) < 3:
            return None
        self._taps.clear()
        return "now"
