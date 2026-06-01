"""Minimal chat UI — FastAPI + websocket over ProteusApp.

The only user-facing surface. A single page with a chat box; messages go over a websocket to
``ProteusApp.handle`` and the response (plus solution_type + harness_version) streams back.

Run:  uv run python -m proteus.ui.server   (then open http://localhost:8765)
"""

from __future__ import annotations

import json

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

from proteus.app import ProteusApp

app = FastAPI(title="Proteus")
_proteus = ProteusApp()

_PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>Proteus</title>
<style>
 body{font-family:system-ui,sans-serif;max-width:720px;margin:2rem auto;padding:0 1rem}
 #log{border:1px solid #ccc;border-radius:8px;padding:1rem;height:60vh;overflow:auto;background:#fafafa}
 .u{color:#0a58ca}.a{color:#198754}.m{color:#888;font-size:.8em}
 .row{margin:.4rem 0;white-space:pre-wrap}
 #f{display:flex;gap:.5rem;margin-top:1rem}#t{flex:1;padding:.6rem}button{padding:.6rem 1rem}
</style></head><body>
<h2>Proteus</h2>
<div id="log"></div>
<form id="f"><input id="t" autocomplete="off" placeholder="Send a message…" autofocus>
<button>Send</button></form>
<script>
 const log=document.getElementById('log'),t=document.getElementById('t'),f=document.getElementById('f');
 const ws=new WebSocket(`ws://${location.host}/ws`);
 function add(cls,txt){const d=document.createElement('div');d.className='row '+cls;d.textContent=txt;
   log.appendChild(d);log.scrollTop=log.scrollHeight;}
 ws.onmessage=e=>{const m=JSON.parse(e.data);
   add('a','Proteus: '+m.text);
   add('m',`  [${m.solution_type} · ${m.harness_version} · task ${m.task_id}]`);};
 f.onsubmit=ev=>{ev.preventDefault();const v=t.value.trim();if(!v)return;
   add('u','You: '+v);ws.send(v);t.value='';};
</script></body></html>"""


@app.get("/")
async def index() -> HTMLResponse:
    return HTMLResponse(_PAGE)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.websocket("/ws")
async def ws(socket: WebSocket) -> None:
    await socket.accept()
    session_id = f"ws-{id(socket)}"
    try:
        while True:
            text = await socket.receive_text()
            result = _proteus.handle(text, session_id=session_id)
            await socket.send_text(
                json.dumps(
                    {
                        "text": result.text,
                        "solution_type": result.solution_type,
                        "task_id": result.task_id,
                        "harness_version": result.harness_version,
                    }
                )
            )
    except WebSocketDisconnect:
        return


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="info")


if __name__ == "__main__":
    main()
