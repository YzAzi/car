## 车型号识别（三层架构：MobileNetV3 模型 + FastAPI 后端 + Streamlit 前端）

本项目实现基于 CNN（MobileNetV3）的车型号识别，采用三层架构：
- 模型层：PyTorch + MobileNetV3（可训练/推理）
- 后端层：FastAPI 提供 REST API
- 前端层：Streamlit 提供可视化交互页面

目录结构（关键部分）：
```
app/
  backend/
    main.py                # FastAPI 入口
    config.py              # 后端配置
    models/
      model.py             # MobileNetV3 构建
      inference.py         # 推理封装
    utils/
      transforms.py        # 预处理/增强
      labels.json          # 标签（训练后会自动生成到 checkpoints/labels.json）
  frontend/
    streamlit_app.py       # Streamlit 前端
scripts/
  train.py                 # 训练脚本（ImageFolder）
requirements.txt
.gitignore
```

### 1. 环境准备
建议使用虚拟环境（Windows PowerShell）：
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
注：若安装 PyTorch 出现问题，请根据显卡/CUDA 选择合适命令安装，参考官方说明。

### 2. 数据准备（ImageFolder）
将数据整理为 ImageFolder 结构（每个子文件夹是一个类别）：
```
your_dataset/
  class_A/
    img1.jpg
    img2.jpg
  class_B/
    img3.jpg
    ...
```

### 3. 训练模型

方式A：已分好 train/val 两个目录（推荐）  
例如：`D:\ai-learn\study\CNN\mobnet\train` 与 `D:\ai-learn\study\CNN\mobnet\val`：
```powershell
python scripts/train.py --train_dir D:\ai-learn\study\CNN\mobnet\train ^
  --val_dir D:\ai-learn\study\CNN\mobnet\val --output_dir checkpoints --epochs 15 --batch_size 32
```

方式B：只有一个目录，内部随机划分 val
```powershell
python scripts/train.py --data_dir your_dataset --output_dir checkpoints --epochs 15 --batch_size 32
```
训练完成会在 `checkpoints/` 下生成：
- `best_mobilenetv3.pth`：最佳权重
- `labels.json`：标签列表（索引 -> 类名）

如你的50个分类在 `companies.csv` 中（列名包含 `name`），有两种使用方式：
1) 直接从 CSV 生成标签文件（不参与训练，仅用于推理显示标签）  
```powershell
python scripts/generate_labels_from_csv.py --csv_path companies.csv --output checkpoints/labels.json
```
然后启动后端时设置：
```powershell
set LABELS_PATH=checkpoints/labels.json
```

2) 训练时使用 CSV 对齐标签（验证数据集类别名与 CSV 的 `name` 列对应，大小写可用 `--labels_csv_lowercase` 对齐）  
```powershell
python scripts/train.py --data_dir your_dataset --output_dir checkpoints --labels_csv companies.csv --labels_csv_name_column name --labels_csv_lowercase
```
该方式会在保存 `labels.json` 时优先用 CSV 中的名称映射到数据集的类别索引顺序，保证推理展示与 CSV 名称一致。

### 4. 启动后端（FastAPI）
```powershell
set MODEL_WEIGHTS=checkpoints/best_mobilenetv3.pth
set LABELS_PATH=checkpoints/labels.json
uvicorn app.backend.main:app --host 0.0.0.0 --port 8000 --reload
```
接口：
- `GET /health`：健康检查
- `GET /labels`：返回标签信息
- `POST /predict`：上传图片（multipart form-data, 字段名 `file`），参数 `top_k` 可选

### 5. 启动前端（Streamlit）
另开一个终端（保持后端运行）：
```powershell
streamlit run app/frontend/streamlit_app.py
```
进入页面后，在侧栏设置后端地址（默认 `http://127.0.0.1:8000`），上传图片进行识别。

### 6. 注意事项
- 若未提供权重文件，默认将使用 ImageNet 预训练特征并用占位标签进行推理，仅用于演示流程。
- 实际车型号识别需使用包含车型类别的数据集进行训练，训练完成后将 `MODEL_WEIGHTS` 与 `LABELS_PATH` 指向你的成果。
- 如需在 CPU 上强制运行：设置环境变量 `DEVICE=cpu`。

### 7. 常见问题
1) PyTorch 安装失败  
请参考官方 `https://pytorch.org/get-started/locally/` 选择与你的 CUDA/显卡匹配的安装命令。

2) FastAPI 启动找不到模块  
请在仓库根目录运行 uvicorn 命令：  
`uvicorn app.backend.main:app --reload`

3) 识别类别与训练不一致  
确认后端环境变量 `LABELS_PATH` 指向训练时输出的 `labels.json`。


