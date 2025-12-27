# 大學作業 2：PyTorch 深度學習專案

## 專案資訊
- **學號**: NE6141050
- **姓名**: Zhengmo_G
- **版本**: V1

## 專案結構

```
Hw2_NE6141050_Zhengmo_G_V1/
├── Hw2_1/                      # 任務 1: Faster R-CNN 物件偵測
│   ├── model/
│   │   └── fasterrcnn_voc.pth # 訓練好的模型權重
│   ├── data/                  # VOC 2007 資料集（自動下載）
│   ├── loss.jpg               # 訓練損失曲線圖
│   ├── dataset.py             # VOC 資料集包裝器
│   ├── train.py               # 訓練腳本
│   └── main.py                # PyQt5 GUI 應用程式
├── Hw2_2/                      # 任務 2: ResNet18 CIFAR-10 分類
│   ├── model/
│   │   └── weight.pth         # 訓練好的模型權重
│   ├── data/                  # CIFAR-10 資料集（自動下載）
│   ├── Loss&Acc.jpg           # 損失與準確率曲線圖
│   ├── train.py               # 訓練腳本
│   └── main.py                # PyQt5 GUI 應用程式
├── start.bat                  # 🚀 主啟動器（互動式選單）
├── quick_start_task1.bat      # 快速啟動任務 1 GUI
├── quick_start_task2.bat      # 快速啟動任務 2 GUI
├── pyproject.toml             # UV 專案配置檔
├── .gitignore                 # Git 忽略檔案
└── README.md                  # 本檔案
```

## 硬體需求
- **GPU**: NVIDIA GeForce RTX 5080 (16GB VRAM) 或同等級顯卡
- **RAM**: 建議 64GB
- **作業系統**: Windows 11 並支援 CUDA

## 安裝說明

### 1. 安裝 UV（如果尚未安裝）
```powershell
# 安裝 UV 套件管理器
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 2. 建立虛擬環境並安裝依賴套件
```powershell
# 切換到專案目錄
cd Hw2_NE6141050_Zhengmo_G_V1

# 使用 Python 3.10 建立虛擬環境
uv venv --python 3.10

# 啟動虛擬環境
.venv\Scripts\activate

# 安裝支援 CUDA 12.8 的 PyTorch (RTX 5080 需要 nightly 版本)
pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128

# 安裝其他依賴套件（注意：numpy 必須 < 2.0 以確保與 PyTorch 相容）
pip install pyqt5 matplotlib opencv-contrib-python "numpy<2.0" pillow torchsummary lxml tqdm
```

### 替代方案：從 pyproject.toml 安裝
```powershell
uv sync
```

> **重要說明（RTX 5080 用戶）**：
> 
> RTX 5080 需要 CUDA 12.8 支援，請使用以下方式安裝：
> ```powershell
> # 推薦方法：使用 pip 安裝 nightly 版本
> pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128
> pip install pyqt5 matplotlib opencv-contrib-python "numpy<2.0" pillow torchsummary lxml tqdm
> ```
> 
> 如果網路下載超時，可以增加超時時間：
> ```powershell
> set UV_HTTP_TIMEOUT=300
> pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128
> ```

## 🚀 Quick Start (推薦)

### 使用啟動器 (最簡單)

直接雙擊執行 **`start.bat`**，會顯示互動式選單：

```
[1] Task 1 - 訓練 Faster R-CNN
[2] Task 1 - 啟動 Faster R-CNN GUI
[3] Task 2 - 訓練 ResNet18
[4] Task 2 - 啟動 ResNet18 GUI
[5] 安裝依賴套件 (pip)
[6] 安裝依賴套件 (uv)
```

### 快速啟動 GUI

- **Task 1**: 雙擊 `quick_start_task1.bat`
- **Task 2**: 雙擊 `quick_start_task2.bat`

---

## 使用方法

### 任務 1: Faster R-CNN 物件偵測（Pascal VOC 2007）

#### 訓練模型
```powershell
cd Hw2_1
python train.py
```
**訓練細節：**
- 資料集：Pascal VOC 2007（自動下載到 `./data`）
- 訓練週期：20 epochs
- 批次大小：8（針對 16GB VRAM 優化）
- 模型：Faster R-CNN with ResNet50-FPN 骨幹網路
- 輸出：`model/fasterrcnn_voc.pth` 和 `loss.jpg`

#### GUI 應用程式
```powershell
python main.py
```

**GUI 功能：**
1. **Load Image（載入圖片）**: 選擇並顯示圖片
2. **1.1 Show Architecture（顯示架構）**: 在終端機列印 Faster R-CNN 模型結構
3. **1.2 Show Training Loss（顯示訓練損失）**: 顯示訓練/驗證損失曲線圖
4. **1.3 Inference（推論）**: 執行物件偵測並顯示邊界框與標籤

---

### 任務 2: ResNet18 CIFAR-10 分類

#### 訓練模型
```powershell
cd Hw2_2
python train.py
```
**訓練細節：**
- 資料集：CIFAR-10（自動下載到 `./data`）
- 訓練週期：50 epochs
- 批次大小：128（針對 16GB VRAM 優化）
- 模型：修改版 ResNet18（適用於 32×32 圖片）
- 訓練/驗證分割：80/20
- 輸出：`model/weight.pth` 和 `Loss&Acc.jpg`

#### GUI 應用程式
```powershell
python main.py
```

**GUI 功能：**
1. **2.1 Load and Show Image（載入並顯示圖片）**: 載入圖片並調整至 32×32
2. **2.2 Show Model Structure（顯示模型結構）**: 在終端機列印修改版 ResNet18 結構
3. **2.3 Show Acc and Loss（顯示準確率與損失）**: 顯示訓練指標曲線圖
4. **2.4 Inference（推論）**: 
   - 使用信心分數分類圖片
   - 顯示所有 10 個類別的機率直方圖
   - 如果最大信心度 < 70% 則顯示「Others（其他）」

---

## 模型修改說明

### Faster R-CNN（任務 1）
- 預訓練骨幹網路：ResNet50-FPN（COCO 權重）
- 修改後的邊界框預測器：21 類（20 個 VOC 類別 + 背景）
- 自訂 collate 函式處理變動長度的物件列表

### ResNet18（任務 2）
**針對 32×32 CIFAR-10 圖片的關鍵修改：**
1. **conv1**: `kernel_size=3, stride=1, padding=1`（原為 7×7, stride 2）
2. **maxpool**: 以 `nn.Identity()` 取代（移除池化層）
3. **fc**: `nn.Linear(512, 10)` 輸出 10 個 CIFAR-10 類別

---

## 主要特色

### CUDA 優化
- 所有訓練腳本使用 `torch.device('cuda')`
- `pin_memory=True` 加速資料傳輸至 GPU
- `num_workers=4` 平行資料載入
- 針對 RTX 5080 16GB VRAM 優化批次大小

### 資料增強
- **VOC**: 隨機水平翻轉、色彩抖動（在資料集中）
- **CIFAR-10**: 隨機裁切（32×32, padding=4）、隨機水平翻轉

### 視覺化
- 使用 matplotlib 繪製訓練損失曲線
- 使用 tqdm 顯示即時進度條
- PyQt5 GUI 顯示圖片與偵測視覺化
- 分類機率直方圖

---

## 疑難排解

### CUDA 記憶體不足
```powershell
# 在 train.py 中減少批次大小
batch_size = 4  # 用於 Hw2_1
batch_size = 64  # 用於 Hw2_2
```

### NumPy 版本衝突 / 權限錯誤
```powershell
# 如果遇到 "存取被拒" 錯誤，請先關閉所有 Python 進程
# 方法 1: 停用虛擬環境後重新安裝
deactivate
.venv\Scripts\activate
pip install "numpy<2.0" --force-reinstall

# 方法 2: 如果還是失敗，重建虛擬環境
deactivate
rmdir /s /q .venv
uv venv --python 3.10
.venv\Scripts\activate
# 然後重新安裝所有套件（使用 start.bat 選項 [5]）
```

### PyQt5 匯入錯誤
```powershell
pip install --force-reinstall pyqt5
```

### 資料集遺失
- 資料集會在首次執行時自動下載
- 確保網路連線穩定
- VOC 2007: 約 450MB
- CIFAR-10: 約 170MB

---

## 效能預期

### 任務 1（Faster R-CNN）
- **訓練時間**: 約 2-3 小時（20 epochs, RTX 5080）
- **預期 mAP**: 60-70% on VOC 2007
- **推論速度**: 約 50-100ms 每張圖片

### 任務 2（ResNet18 CIFAR-10）
- **訓練時間**: 約 30-45 分鐘（50 epochs, RTX 5080）
- **預期準確率**: 85-92% 驗證準確率
- **推論速度**: <10ms 每張圖片

---

## 依賴套件

| 套件名稱 | 版本 | 用途 |
|---------|---------|---------|
| torch | 2.5.1+ | 深度學習框架 |
| torchvision | 0.20.1+ | 視覺模型與資料集 |
| PyQt5 | 5.15.11 | GUI 框架 |
| matplotlib | 3.8.0 | 繪圖與視覺化 |
| opencv-contrib-python | latest | 影像處理 |
| numpy | 1.24.0+ | 數值計算 |
| Pillow | 10.0.0+ | 圖片 I/O |
| torchsummary | 1.5.1+ | 模型摘要 |
| lxml | 4.9.0+ | VOC XML 解析 |
| tqdm | 4.65.0+ | 進度條 |

---

## 引用文獻

### Pascal VOC Dataset
```
@misc{pascal-voc-2007,
    author = "Everingham, M. and Van Gool, L. and Williams, C. K. I. and Winn, J. and Zisserman, A.",
    title = "The {PASCAL} {V}isual {O}bject {C}lasses {C}hallenge 2007 {(VOC2007)} {R}esults",
    howpublished = "http://www.pascal-network.org/challenges/VOC/voc2007/workshop/index.html"
}
```

### CIFAR-10 Dataset
```
@techreport{Krizhevsky2009,
    author = "Alex Krizhevsky",
    title = "Learning Multiple Layers of Features from Tiny Images",
    institution = "University of Toronto",
    year = "2009"
}
```

---

## 授權條款
本專案僅供教育用途使用。

## 聯絡資訊
- 學號：NE6141050
- Email：ne6141050@example.edu
