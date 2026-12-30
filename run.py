"""Entrypoint for Pakka Audio Studio: prints terminal QR code and starts FastAPI server."""

from __future__ import annotations

import qrcode
import uvicorn

from app.config import HOST, PORT
from app.server import get_mobile_url


def print_terminal_qr(url: str) -> None:
    qr = qrcode.QRCode(border=1)
    qr.add_data(url)
    qr.make(fit=True)
    print("\n" + "=" * 54)
    print("  PAKKA AUDIO STUDIO — SCAN QR ON YOUR MOBILE")
    print("=" * 54)
    qr.print_ascii(invert=True)
    print(f"  Mobile URL : {url}")
    print(f"  Local PC   : http://127.0.0.1:{PORT}/")
    print("=" * 54 + "\n")


if __name__ == "__main__":
    mobile_url = get_mobile_url()
    if HOST == "0.0.0.0":
        print_terminal_qr(mobile_url)
    uvicorn.run("app.server:app", host=HOST, port=PORT, reload=False)
