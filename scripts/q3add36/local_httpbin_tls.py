"""Serve the pinned upstream httpbin over private loopback HTTP and TLS for official scoring."""
import os
from pathlib import Path
import ssl
import sys
import threading
from httpbin import app
from werkzeug.serving import make_server
fixture=Path(sys.argv[2])
ctx=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER);ctx.load_cert_chain(fixture/'leaf.crt',fixture/'leaf.key')
https=make_server('127.77.0.2',443,app,threaded=True,ssl_context=ctx)
http=make_server('127.77.0.2',80,app,threaded=True)
threading.Thread(target=https.serve_forever,daemon=True).start()
Path(sys.argv[1]).write_text(str(os.getpid()))
http.serve_forever()
