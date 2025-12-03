import io
from typing import Any, Dict, List

import requests
import streamlit as st
from PIL import Image


st.set_page_config(page_title="车型号识别 - MobileNetV3", page_icon="🚗", layout="centered")
st.title("🚗 车型号识别（MobileNetV3 + FastAPI + Streamlit）")

with st.sidebar:
	st.header("服务配置")
	default_api = "http://127.0.0.1:8000"
	api_url = st.text_input("后端API地址", value=default_api, help="例如 http://127.0.0.1:8000")
	top_k = st.slider("Top-K", min_value=1, max_value=10, value=5, step=1)

tab1, tab2 = st.tabs(["预测", "标签信息"])

with tab2:
	st.subheader("标签信息")
	try:
		resp = requests.get(f"{api_url}/labels", timeout=5)
		if resp.ok:
			data = resp.json()
			st.write(f"类别数：{data.get('num_classes', '-')}")
			st.write(data.get("labels", []))
		else:
			st.warning(f"无法获取标签：HTTP {resp.status_code}")
	except Exception as e:
		st.warning(f"请求失败：{e}")

with tab1:
	st.subheader("上传待识别图像")
	file = st.file_uploader("选择图片文件（jpg/png/jpeg）", type=["jpg", "jpeg", "png"])

	if file is not None:
		try:
			image = Image.open(file).convert("RGB")
			st.image(image, caption="待识别图片", use_column_width=True)
		except Exception:
			st.error("无法读取图片，请换一张文件。")
			image = None

		if image is not None and st.button("开始识别", use_container_width=True):
			with st.spinner("推理中..."):
				try:
					# 将图片重新编码为JPEG/PNG字节便于上传
					buffer = io.BytesIO()
					image.save(buffer, format="JPEG")
					buffer.seek(0)
					files = {"file": ("image.jpg", buffer, "image/jpeg")}
					params = {"top_k": int(top_k)}
					resp = requests.post(f"{api_url}/predict", files=files, params=params, timeout=20)
					if resp.ok:
						data: Dict[str, Any] = resp.json()
						results: List[Dict[str, Any]] = data.get("results", [])
						if results:
							st.success("识别完成")
							# 显示结果表格
							st.table(
								{
									"label": [r.get("label") for r in results],
									"probability": [round(float(r.get("probability", 0.0)), 4) for r in results],
								}
							)
						else:
							st.warning("未返回任何结果")
					else:
						st.error(f"后端响应错误：HTTP {resp.status_code} - {resp.text}")
				except Exception as e:
					st.error(f"请求失败：{e}")


