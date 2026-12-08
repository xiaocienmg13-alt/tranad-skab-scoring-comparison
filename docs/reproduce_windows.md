# 在 Windows 重跑

## 已有先前的虛擬環境

把本專案資料夾放在原本專案內，與原本 `.venv` 並列；終端機維持在原本專案根目錄：

```powershell
.\.venv\Scripts\python.exe .\tranad-skab-scoring-comparison\run_fixed_scores.py
```

如果資料夾名稱不同，只修改指令中的資料夾名稱。該資料夾內應直接看到 `run_fixed_scores.py`、`data`、`vendor`。

## 乾淨環境

下載 repository 的 ZIP 並解壓，或 clone 後，讓終端機位於本 repository 根目錄。

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe .\run_fixed_scores.py
```

參考驗證使用 Python 3.12、PyTorch 2.15.0+cpu；使用者在 Windows Python 3.14.6、PyTorch 2.15.0+cpu 也成功執行，回報的訓練 loss、18 組混淆矩陣與平均表一致。
套件版本可能影響數值；每次新執行的 `protocol.json` 會記錄主要版本。
`requirements.txt` 為必要依賴清單，不是完整鎖版環境。

## 只檢查已收錄結果，不重訓

```powershell
.\.venv\Scripts\python.exe .\scripts\verify_results.py
```

這會核對來源雜湊、切分、18 組混淆矩陣、驗證門檻與平均表；只需要 numpy、pandas。

## 輸出位置

新的輸出為 `fixed_scores_results`，重跑自動使用 `_rerun2` 等後綴。
既有 `results/reference` 保留，不會被覆寫。

| 檔案 | 內容 |
|---|---|
| `comparison_by_seed.csv` | 兩檔 × 三 seeds × 三種打分，共 18 列 |
| `comparison_mean.csv` | 各檔各方法的三種子平均，共 6 列 |
| `event_details.csv` | 逐事件命中、首次命中／新報警延遲、事件前報警旗標 |
| `protocol.json` | 固定設定、來源雜湊、版本與權重雜湊 |
| 各模型資料夾的 `training.csv` | 五輪訓練 loss、learning rate、兩階段權重 |
| `point_scores.csv` | 原始感測器、逐通道誤差、三種分數／門檻／測試決策 |
| `scores.png` | 原始訊號與三種打分折線圖 |
| `model.pt`、`scaler.npz` | 本機生成的模型與 MinMax 參數；不提交到 GitHub |

出現 `enable_nested_tensor` 的 PyTorch UserWarning，在目前這個自訂 Transformer layer 實作下不會阻止本次執行。
最後應看到 `PASS: 6 trained models, 18 scoring evaluations...`。
