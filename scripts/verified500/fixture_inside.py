"""Per-grader loopback endpoints for a finite set of public documentation fixtures."""
import json, os, select, socket, threading, time
from pathlib import Path
def transfer(client,token):
    try:
        with client,socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as upstream:
            upstream.connect("/run/verified_web_sockets/"+token)
            while True:
                rr,_,_=select.select([client,upstream],[],[],48)
                if not rr:return
                for source in rr:
                    b=source.recv(65536)
                    if not b:return
                    (upstream if source is client else client).sendall(b)
    except OSError:pass
def serve():
    config=json.loads(Path("/run/verified_web_config.json").read_text())
    sockets=[]
    for e in config["endpoints"]:
        s=socket.socket();s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1);s.bind((e["loopback"],e["port"]));s.listen(32);sockets.append((s,e["token"]))
    Path(os.environ["FIXTURE_READY_FILE"]).write_text("ready")
    while True:
        selected,_,_=select.select([s for s,_ in sockets],[],[],10)
        for s,code in sockets:
            if s in selected:
                client,_=s.accept();threading.Thread(target=transfer,args=(client,code),daemon=True).start()
serve()
