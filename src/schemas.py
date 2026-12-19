class Intent:
    OCR = "ocr"
    FIND = "find"
    MONEY = "money"
    SPACE = "space"
    ASK = "ask"  # hỏi một điều cụ thể về thứ camera đang thấy
    HAZARD = "hazard"
    CHAT = "chat"  # không khớp luật nào -> trò chuyện tự do với Gemini
    UNKNOWN = "unknown"  # không nghe ra chữ nào -> hỏi lại thay vì đoán

    # Dịch vụ Vị trí & Điều hướng
    NAV_START = "nav_start"
    NAV_STOP = "nav_stop"

    # Dịch vụ Gọi điện & Khẩn cấp
    CONTACT_CALL = "contact_call"
    EMERGENCY_CALL = "emergency_call"

    # Dịch vụ Âm nhạc & Âm lượng
    MUSIC_PLAY = "music_play"
    MUSIC_STOP = "music_stop"
    MUSIC_VOLUME = "music_volume"

