"""Minimal chat UI — FastAPI + websocket over ProteusApp.

The only user-facing surface. A single page with a chat box; messages go over a websocket to
``ProteusApp.handle_stream`` and the client receives status, token, and final events.

Run:  uv run python -m proteus.ui.server   (then open http://localhost:8765)
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

from proteus.app import ProteusApp, TurnStatus, TurnToken

app = FastAPI(title="Proteus")
_proteus = ProteusApp()

_PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>Proteus</title>
<style>
 body{font-family:system-ui,sans-serif;max-width:720px;margin:2rem auto;padding:0 1rem}
 #log{border:1px solid #ccc;border-radius:8px;padding:1rem;height:60vh;overflow:auto;background:#fafafa}
 .u{color:#0a58ca}.a{color:#198754}.m,.s{color:#888;font-size:.8em}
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
 let statusRow=null,assistantRow=null,assistantText='',assistantTask=null;
 function add(cls,txt){const d=document.createElement('div');d.className='row '+cls;d.textContent=txt;
   log.appendChild(d);log.scrollTop=log.scrollHeight;}
 function status(m){if(!statusRow){statusRow=document.createElement('div');statusRow.className='row s';
   log.appendChild(statusRow);}statusRow.textContent=`Proteus: ${m.stage} (${m.elapsed_s.toFixed(1)}s)`;
   log.scrollTop=log.scrollHeight;}
 function clearStatus(){if(statusRow){statusRow.remove();statusRow=null;}}
 function token(m){if(!assistantRow||assistantTask!==m.task_id){assistantRow=document.createElement('div');
   assistantRow.className='row a';assistantText='';assistantTask=m.task_id;log.appendChild(assistantRow);}
   assistantText+=m.text;assistantRow.textContent='Proteus: '+assistantText;log.scrollTop=log.scrollHeight;}
 function final(m){clearStatus();if(!assistantRow||assistantTask!==m.task_id){add('a','Proteus: '+m.text);}
   else{assistantRow.textContent='Proteus: '+m.text;}
   add('m',`  [${m.solution_type} · ${m.lane||'agent'} · ${m.harness_version} · task ${m.task_id}]`);
   assistantRow=null;assistantText='';assistantTask=null;}
 ws.onmessage=e=>{const m=JSON.parse(e.data);
   if(m.type==='status'){status(m);return;}
   if(m.type==='token'){token(m);return;}
   if(m.type==='final'){final(m);return;}};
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
            queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
            loop = asyncio.get_running_loop()

            def enqueue(payload: dict[str, Any] | None) -> None:
                loop.call_soon_threadsafe(queue.put_nowait, payload)

            def on_status(status: TurnStatus) -> None:
                enqueue(
                    {
                        "type": "status",
                        "stage": status.stage,
                        "task_id": status.task_id,
                        "elapsed_s": status.elapsed_s,
                    }
                )

            def on_token(token: TurnToken) -> None:
                enqueue(
                    {
                        "type": "token",
                        "text": token.text,
                        "task_id": token.task_id,
                        "elapsed_s": token.elapsed_s,
                    }
                )

            def run_turn() -> None:
                try:
                    result = _proteus.handle_stream(
                        text,
                        session_id=session_id,
                        on_status=on_status,
                        on_token=on_token,
                    )
                    enqueue(
                        {
                            "type": "final",
                            "text": result.text,
                            "solution_type": result.solution_type,
                            "lane": result.lane,
                            "task_id": result.task_id,
                            "harness_version": result.harness_version,
                        }
                    )
                finally:
                    enqueue(None)

            worker = asyncio.create_task(asyncio.to_thread(run_turn))
            while True:
                payload = await queue.get()
                if payload is None:
                    break
                await socket.send_text(json.dumps(payload))
            await worker
    except WebSocketDisconnect:
        return


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="info")


if __name__ == "__main__":
    main()
