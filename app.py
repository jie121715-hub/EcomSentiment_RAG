# FastAPI + WebSocket 电商智能客服Web服务
# 提供: 流式问答 / 会话管理 / 静态页面 / 健康探针

from fastapi import FastAPI, WebSocket, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.websockets import WebSocketDisconnect
from pydantic import BaseModel
import os, json, uuid, time, re, asyncio
from typing import Optional
from new_main import IntegratedQASystem

# ── 应用初始化 ──────────────────────────────────────────
app = FastAPI(title="EcomSentiment RAG", description="电商智能客服问答系统")

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])

os.makedirs("static", exist_ok=True)
qa_system = IntegratedQASystem()

# ── 电商问候语 ──────────────────────────────────────────
GREETING_PATTERNS = [
    {"pattern": r"^(你好|您好|hi|hello|嗨|在吗)", "response": "您好！欢迎光临本店，我是您的专属智能客服小E 🛍️。商品咨询、订单查询、售后服务…统统可以问我～"},
    {"pattern": r"^(你是谁|你叫什么|你的名字)", "response": "我是小E，本店的AI智能客服助手！24小时在线，随时为您解答购物中的任何疑问～"},
    {"pattern": r"^(谢谢|感谢|多谢|thanks|thank you|3q)", "response": "不客气～很高兴能帮到您！如有其他问题随时找我哦 😊"},
    {"pattern": r"^(再见|拜拜|bye|88|下次聊)", "response": "感谢您的光临，祝您购物愉快！再见～ 🛒"},
]

# ── 数据模型 ────────────────────────────────────────────
class QueryRequest(BaseModel):
    query: str
    source_filter: Optional[str] = None
    session_id: Optional[str] = None

# ── 静态页面 ────────────────────────────────────────────
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
async def root():
    return FileResponse("static/index.html")


# ── REST API ────────────────────────────────────────────
@app.post("/api/create_session")
async def create_session():
    return {"session_id": str(uuid.uuid4())}

@app.get("/api/history/{session_id}")
async def get_history(session_id: str):
    try:
        history = qa_system.get_session_history(session_id)
        return {"session_id": session_id, "history": history}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/api/history/{session_id}")
async def clear_history(session_id: str):
    success = qa_system.clear_session_history(session_id)
    if success:
        return {"status": "success", "message": "历史记录已清除"}
    raise HTTPException(status_code=500, detail="清除失败")

@app.get("/api/sources")
async def get_sources():
    return {"sources": qa_system.config.VALID_SOURCES}

@app.get("/health")
async def health():
    return {"status": "healthy"}


# ── 问候检测 ────────────────────────────────────────────
def check_greeting(query: str) -> Optional[str]:
    for p in GREETING_PATTERNS:
        if re.match(p["pattern"], query.strip(), re.IGNORECASE):
            return p["response"]
    return None


# ── WebSocket 流式问答 ──────────────────────────────────
@app.websocket("/api/stream")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_text()
            req = json.loads(data)
            query = req.get("query", "")
            source_filter = req.get("source_filter")
            session_id = req.get("session_id", str(uuid.uuid4()))
            t0 = time.time()

            # 开始信号
            await websocket.send_json({"type": "start", "session_id": session_id})

            # 问候语
            greeting = check_greeting(query)
            if greeting:
                await websocket.send_json({"type": "token", "token": greeting, "session_id": session_id})
                await websocket.send_json({"type": "end", "session_id": session_id,
                                           "is_complete": True, "processing_time": round(time.time() - t0, 2)})
                continue

            # 流式问答
            collected = ""
            for token, is_complete in qa_system.query(query, source_filter=source_filter, session_id=session_id):
                if token:
                    collected += token
                    await websocket.send_json({"type": "token", "token": token, "session_id": session_id})
                if is_complete:
                    await websocket.send_json({"type": "end", "session_id": session_id,
                                               "is_complete": True, "processing_time": round(time.time() - t0, 2)})
                    break
                await asyncio.sleep(0.015)

    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await websocket.send_json({"type": "error", "error": str(e)})
        except:
            pass
    finally:
        try:
            await websocket.close()
        except:
            pass


# ── 启动入口 ────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8080, reload=False)
