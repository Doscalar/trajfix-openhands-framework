"""Run the named, unmodified upstream httpbin release only in the official test's private loopback network."""
import os,sys
from pathlib import Path
from httpbin import app
from werkzeug.serving import make_server
server=make_server("127.77.0.2",80,app,threaded=True)
Path(sys.argv[1]).write_text(str(os.getpid()))
server.serve_forever()
