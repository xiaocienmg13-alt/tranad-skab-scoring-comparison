# TranAD on SKAB：MSE、Gauss-S、Gauss-D 打分比較

固定 TranAD 模型與訓練設定，以 SKAB `other/6.csv`、`other/10.csv` 比較三種異常分數在**正常誤報、持續異常點召回與首次報警延遲**上的取捨。

這是研究初步對照實驗，尚未提出新模型。長期關心的問題是：**如何偵測小幅度、持續性或緩慢增加的異常偏移，同時控制漏報與誤報？**

> 範圍：本次只收錄 **batch=128、每檔 400/100/其餘切分** 的六個模型、18 組打分評估。先前 batch=32、跨檔正常訓練、CNN／對比學習實驗不納入此處比較。

## 主要結果

下表為 seeds 1、2、3 的算術平均。三次 seed 重跑仍是同一筆故障實驗，不是三個獨立事件。

| 資料 | 打分 | 正常點誤報率 ↓ | 異常點召回率 ↑ | Point F1 | 首次命中延遲 ↓ |
|---|---|---:|---:|---:|---:|
| `other_6` | MSE | 40.82% | 100.00% | 0.890 | 0.00 秒 |
| `other_6` | Gauss-S | 38.64% | 100.00% | 0.895 | 0.00 秒 |
| `other_6` | Gauss-D | 0.54% | 6.63% | 0.124 | 1.00 秒 |
| `other_10` | MSE | 71.23% | 92.72% | 0.835 | 8.00 秒 |
| `other_10` | Gauss-S | 72.20% | 93.74% | 0.839 | 2.33 秒 |
| `other_10` | Gauss-D | 0.41% | 4.15% | 0.080 | 14.00 秒 |

- **Gauss-D 明顯降低本次兩檔的正常點誤報率**，但只有少數持續異常點超過門檻。
- `other/6` 的 Gauss-D 三次都在異常起點後 **1 秒**命中；若目標是起始提醒一次，不能只因逐點 recall 低就判成事件漏報。
- `other/10` 的 Gauss-D 首次命中為 **2、20、20 秒**；MSE 為 **2、20、2 秒**；Gauss-S 為 **2、5、0 秒**。
- 所有 18 組評估都至少命中事件一次，且事件前一筆未在報警；事件 recall 因此皆為 1。這不等於完整覆蓋持續異常，也不保證起始偵測足夠早。
- 相同驗證 q99 **不保證相同測試誤報率**，因此較短延遲不代表在同一誤報負擔下較好。

原始結果：[逐 seed 表](results/reference/comparison_by_seed.csv) · [三 seed 平均](results/reference/comparison_mean.csv) · [逐事件記錄](results/reference/event_details.csv)。

## 固定設定

| 項目 | 設定 |
|---|---|
| 模型 | TranAD，八個感測器共同輸入 |
| 結構 | 1 層 Encoder、兩個各 1 層的 Decoder；保留兩階段重建與 sigmoid |
| 視窗 / d_model / heads / feed-forward / dropout | 10 列 / 16 / 8 / 16 / 0.1 |
| batch size / epochs | **128 / 5** |
| optimizer / learning rate / weight decay | AdamW / **0.001** / **0.00001** |
| scheduler | StepLR(5, 0.9)；五輪實際更新都使用 lr=0.001 |
| seeds / device / dtype | 1、2、3 / CPU / float64 |
| 每檔資料切分 | 前 400 列正常訓練、接續 100 列正常驗證，其餘測試 |
| 正規化 | 各檔訓練資料建立 MinMax；不裁切測試輸入 |
| 打分 | 同一模型的第二階段逐通道平方重建誤差 → MSE／Gauss-S／Gauss-D |
| Gauss-D 視窗 | 最近 100 列誤差，包含當前列，因果 rolling history |
| 門檻 | 各模型、各打分自己的正常驗證分數第 99 百分位數 |
| 評估 | 測試區逐點／事件評估；無 point adjustment、無測試標籤調參 |

**作者沒有 SKAB 專用 learning rate 預設；0.001 是本實驗明訂設定。**
保留作者模型結構與 MSE 分數，但 SKAB 資料切分、視窗對齊及正常驗證 q99 門檻為本專案適配；未使用作者 POT 評估或完整 MAML 流程，不能稱為完整重現原論文全部設定。

完整方法：[實驗設定與適配差異](docs/experiment_protocol.md)。

## 結果圖

### other/6，seed 1

![other/6 seed 1：原始訊號及三種打分](results/reference/other_6_seed_1/scores.png)

### other/10，seed 3

![other/10 seed 3：原始訊號及三種打分](results/reference/other_10_seed_3/scores.png)

紅底為標籤異常，灰色虛線為 train／validation／test 邊界，橘線為各方法門檻。分數軸以 symlog 顯示，評估使用未轉換分數。
最上方只展示一個原始感測器，模型實際使用八個感測器。

## 目前的機制觀察

`other/10`、seed 3 在第 2 秒：MSE 已超過其門檻，Gauss-D 約 27.16，仍低於其門檻 29.11；Gauss-D 在第 20 秒才首次超過門檻。
同一模型輸出因打分與門檻不同而有不同報警時間，不能直接把延遲全部歸到模型結構。

同案例 Thermocouple 在第 60 → 120 秒，平方誤差約 **3.59 → 34.52**，但 rolling 誤差平均、標準差同步提高，該通道 Gauss-D 分數反而約 **13.19 → 3.29**。
這是在本案例觀察到的動態基準吸收效應；測試時模型權重未更新，不能描述成 TranAD 重新把異常學成正常。

逐點數字、指標定義與限制見 [結果分析](docs/results_analysis.md)。

## 重跑

在本 repository 根目錄建立環境並執行：

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe .\run_fixed_scores.py
```

已有虛擬環境者可直接使用既有 Python。兩個官方 CSV 已附上，來源及雜湊見 [data/README.md](data/README.md)。
輸出寫入 `fixed_scores_results`；重跑另建後綴資料夾，不覆寫 `results/reference`。

只核對收錄結果，不重新訓練：

```powershell
.\.venv\Scripts\python.exe .\scripts\verify_results.py
```

完整操作與輸出檔案：[Windows 重跑說明](docs/reproduce_windows.md)。

## 結果來源與驗證

使用者已在 Windows 本機成功執行並回報完整終端機結果，18 組 TP／FP／TN／FN、首次命中延遲與平均表均與本專案參照結果一致。
本 repo 的 `results/reference` CSV 與圖檔由同程式、同設定的配套驗證環境產生；**不是從使用者電腦取得的 checkpoint 或逐點檔案**。
參照環境版本見 [environment.json](results/reference/environment.json) 與 [protocol.json](results/reference/protocol.json)。

已完成的檢查包含：來源檔案雜湊、20 次權重更新／模型、同模型三種打分前後權重固定、驗證門檻與 18 組混淆矩陣重現、Gaussian 打分前綴不受未來誤差影響。
Seed 1 的兩個模型另與同 batch=128 的既有 baseline 訓練函式核對，權重與逐點 MSE 完全一致。檢查記錄見 [verification.json](results/reference/verification.json)。

## 限制

- 只有兩種故障情境、各三次 seed 重跑，不能外推到整個 SKAB 或所有小幅持續偏移。
- 一個事件後期表現好，可能掩蓋微弱起始階段漏報；不能只看整體 F1。
- 標籤起點不保證是物理故障最早可觀測時間。
- 各方法測試 FPR 不同；本次未做固定誤報負擔下的比較。
- 門檻由 100 個相關正常驗證點估計，對未來資料不保證某個固定 FPR。
- 模型／前處理與打分／門檻都可能影響結果；目前沒有據此挑選新的最佳模型或調參。

## 來源

- [TranAD 作者程式](https://github.com/imperial-qore/TranAD)，固定 commit `7ffb98d0c18189cc3d9ab732b4cb0278200a0af0`。
- [SKAB 官方資料](https://github.com/waico/SKAB)，固定 commit `b2c0d46c2971dcbfe71e26087b6d231998bb91c2`。
- Garg et al., [An Evaluation of Anomaly Detection and Diagnosis in Multivariate Time Series](https://arxiv.org/abs/2109.11428)：Gaussian 打分機制研究參考。

第三方聲明與授權文件見 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
