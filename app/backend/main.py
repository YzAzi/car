from __future__ import annotations

from pathlib import Path
from typing import List, Dict, Any

from fastapi import FastAPI, UploadFile, File, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .config import settings
from .models.inference import Predictor


app = FastAPI(title="Car Model Recognition API", version="1.0.0")

# 允许本地前端跨域访问
app.add_middleware(
	CORSMiddleware,
	allow_origins=["*"],
	allow_credentials=True,
	allow_methods=["*"],
	allow_headers=["*"],
)


@app.on_event("startup")
def on_startup() -> None:
	# 确保权重目录存在（即使为空）
	Path(settings.weights_path).parent.mkdir(parents=True, exist_ok=True)
	app.state.predictor = Predictor(
		weights_path=settings.weights_path,
		labels_path=settings.labels_path,
		variant=settings.model_variant,
		image_size=settings.image_size,
		device=settings.device,
	)


@app.get("/health")
def health() -> Dict[str, Any]:
	return {"status": "ok"}


@app.get("/labels")
def get_labels() -> Dict[str, Any]:
	predictor: Predictor = app.state.predictor
	return {"num_classes": len(predictor.labels), "labels": predictor.labels}


@app.post("/predict")
async def predict(
	file: UploadFile = File(...),
	top_k: int = Query(5, ge=1, le=20),
) -> JSONResponse:
	predictor: Predictor = app.state.predictor
	content = await file.read()
	results = predictor.predict(content, top_k=top_k)
	return JSONResponse({"results": results})


# 便于本地直接运行： python -m uvicorn app.backend.main:app --reload


