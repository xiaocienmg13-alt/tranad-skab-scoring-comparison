# 第三方來源與授權文件

## TranAD 模型核心

- 來源：[imperial-qore/TranAD](https://github.com/imperial-qore/TranAD)
- 固定 commit：`7ffb98d0c18189cc3d9ab732b4cb0278200a0af0`
- 本專案檔案：`vendor/tranad_core.py`
- 內容：整理作者公開模型及其依賴的 positional encoding、自訂 Transformer layers，保留本次模型結構；含新版 PyTorch 呼叫參數相容處理。
- 作者原始 BSD 3-Clause 聲明完整保留於 [licenses/TRANAD-BSD-3-Clause.txt](licenses/TRANAD-BSD-3-Clause.txt)。

## SKAB 資料

- 來源：[waico/SKAB](https://github.com/waico/SKAB)
- 固定 commit：`b2c0d46c2971dcbfe71e26087b6d231998bb91c2`
- 本專案 `data/6.csv`、`data/10.csv` 分別對應原庫 `data/other/6.csv`、`data/other/10.csv`；原始位元組保留。
- 作者原始 GPL-3.0 授權文件保留於 [licenses/SKAB-GPL-3.0.txt](licenses/SKAB-GPL-3.0.txt)。
- `results/reference/*/point_scores.csv` 包含上述資料欄位及衍生分數，保留此資料來源標示。

## Gaussian 打分研究參考

- Astha Garg et al., *An Evaluation of Anomaly Detection and Diagnosis in Multivariate Time Series*.
- 論文：[arXiv:2109.11428](https://arxiv.org/abs/2109.11428)
- 作者程式：[astha-chem/mvts-ano-eval](https://github.com/astha-chem/mvts-ano-eval)
- 本專案使用逐通道第二階段**平方重建誤差**實作 Gauss-S/D 比較，設定見實驗文件；不是該論文完整實驗流程的復現。

## 本專案實驗程式與文件

`run_fixed_scores.py`、SKAB 適配／評估工具、結果核對程式與中文文件為本次實驗整理內容。
以上來源不表示原作者背書本專案的實驗設定或結論。
