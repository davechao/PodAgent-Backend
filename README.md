# PodAgent

> AI 幫你「聽 Podcast → 整理摘要與重點」，使用者不需要真的聽完整集。

---

## ✨ 功能
- 📡 輸入 RSS URL，自動列出 Episode 列表資訊
- ⬇️ 下載 MP3 音訊，並透過 FFmpeg 切段
- 🎙️ OpenAI 語音轉文字（STT），多段並行處理
- 🗂️ 向量化後存入 Pinecone VectorStore
- 🤖 做 RAG Pipeline，再由 LLM 生成摘要與重點

---

## 🏗️ 系統架構

```
RSS Feed URL
     │
     ▼
┌─────────────────────┐
│   RSS Parser        │  取得 Episode 列表資訊
└─────────────────────┘
     │
     ▼
┌─────────────────────┐
│   Audio Downloader  │  下載 MP3
└─────────────────────┘
     │
     ▼
┌─────────────────────┐
│   FFmpeg Chunker    │  切成 2 分鐘 Chunk，以便並行轉文字     
└─────────────────────┘
     │
     ▼
┌─────────────────────┐
│   STT（並行 15 路）  │  gpt-4o-mini-transcribe — 語音轉文字  
└─────────────────────┘
     │
     ▼
┌─────────────────────┐
│   Embedding         │  OpenAI text-embedding-3-small
└─────────────────────┘
     │
     ▼
┌─────────────────────┐
│   Pinecone          │  將向量存入 VectorStore
└─────────────────────┘
     │
     ├─── 摘要流程
     │                                                           
     ▼                                                           
┌─────────────────────┐                             
│  RAG Pipeline       │                             
│  LLM 生成摘要重點     │                             
└─────────────────────┘                             
     │                                               
     ▼
  摘要 + 重點列表                                         
```

---
## 🛠️ 技術棧
| 用途 | 套件                            |
|------|-------------------------------|
| API Server | FastAPI                       |
| 音訊切段 | FFmpeg                        |
| 語音轉文字 | OpenAI gpt-4o-mini-transcribe |
| Embedding | OpenAI text-embedding-3-small |
| Vector Store | Pinecone                      |
| LLM / Agent | LangChain + OpenAI gpt-4o-mini |

---
## 🚀 執行方式

### 1. 前置需求
- Python >= 3.11
- [uv](https://docs.astral.sh/uv/)
- FFmpeg（macOS：`brew install ffmpeg`）
- Pinecone Index（Dimension 設為 `1536`，對應 `text-embedding-3-small`）

### 2. 設定環境變數
在專案根目錄建立 `.env`：
```
OPENAI_API_KEY=sk-...
PINECONE_API_KEY=pcsk_...
INDEX_NAME=你的pinecone-index名稱
```

### 3. 安裝依賴
```bash
uv sync
```

### 4. 啟動 Server
```bash
uv run uvicorn api:app --port 8000
```
開發時可加 `--reload`，修改程式碼後會自動重啟：
```bash
uv run uvicorn api:app --reload --port 8000
```

### 5. 關閉 Server
- 在執行 Server 的終端機按 `Ctrl + C`
- 若在背景執行，可用：
```bash
kill $(lsof -ti :8000)
```

### 6. 使用 API
- 互動式文件：http://localhost:8000/docs
- `GET /podcast?rss_url=<RSS網址>`：取得 Episode 列表
- `POST /analyze?mp3_url=<mp3網址>`：分析單集，回傳摘要與重點

> ⚠️ `/analyze` 開始時會清空 `INDEX_NAME` 指定的 Pinecone Index，請使用專用的 Index。

---
## ⚡ 效能

`POST /analyze` 分析約 30 分鐘的集數，本機約 15 秒，雲端（Render）約 18 秒。

| 步驟 | 優化前 | 優化後 |
|------|--------|--------|
| 語音轉文字 | 約 34 秒（1 分鐘一段、依序處理） | 約 4 秒 |
| 總計 | 約 44 到 58 秒 | 約 15 秒 |

優化做法（設定在 `core.py` 最上方）：
- `CHUNK_SECONDS = 120`：音訊切成 2 分鐘一段
- `WHISPER_WORKERS = 15`：同時送出 15 個轉文字請求，結果依原順序合併
- 轉文字模型改用 `gpt-4o-mini-transcribe`，摘要模型改用 `gpt-4o-mini`
- MP3 以串流方式寫檔，並在每次分析前清除舊的 chunk 檔

`api.py` 會在 log 輸出各步驟耗時（搜尋 `[timing]`），方便找出瓶頸。

> 若遇到 OpenAI `429` 速率限制錯誤，請調低 `WHISPER_WORKERS`。集數越長，時間大致成正比增加。

---
## ☁️ 雲端部署（Render）

專案內附 `Dockerfile`（含 FFmpeg），可直接部署到 Render：
1. 在 Render 建立 Web Service，連結 GitHub repo，Language 選 `Docker`
2. 設定環境變數 `OPENAI_API_KEY`、`PINECONE_API_KEY`、`INDEX_NAME`
3. 部署完成後，以 `https://<服務名稱>.onrender.com/docs` 操作

免費方案閒置後會休眠，第一次請求需等約 1 分鐘，Demo 前請先開啟 `/docs` 暖機。
